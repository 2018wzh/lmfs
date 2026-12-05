import json
import os
import platform
import subprocess
import time
from pathlib import Path

from .assets import atomic_json, environment

OPTIONAL_PROBES = ('gemm_low', 'graph_compute', 'graph_collective', 'ipc', 'cce',
                   'train_graph_compute', 'train_graph_optim', 'train_graph_full',
                   'ddp_rescreen', 'ddp_rescreen_xl')


def require_allocated_a100():
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    ids = [x.strip() for x in visible.split(',') if x.strip()]
    if len(ids) != 2 or len(set(ids)) != 2 or any(x == '-1' for x in ids):
        raise RuntimeError('Inherit CUDA_VISIBLE_DEVICES from the job allocation: exactly two distinct devices are required')
    if not (os.environ.get('SLURM_JOB_ID') or os.environ.get('PBS_JOBID') or os.environ.get('LSB_JOBID')
            or os.environ.get('A3_ALLOCATED_GPUS') == '1'):
        raise RuntimeError('GPU allocation is unconfirmed. Use the scheduler job or set A3_ALLOCATED_GPUS=1 only after two GPUs are assigned')
    import torch

    if torch.cuda.device_count() != 2:
        raise RuntimeError('Exactly two assigned logical devices must be visible to PyTorch')
    records = []
    for index in range(2):
        props = torch.cuda.get_device_properties(index)
        if (props.major, props.minor) != (8, 0) or 'A100-SXM4-80GB' not in props.name or props.total_memory < 79_000_000_000:
            raise RuntimeError(f'Logical device {index} is {props.name}, not the required A100-SXM4-80GB')
        uuid = getattr(props, 'uuid', None)
        records.append({'logical': index, 'name': props.name, 'bytes': props.total_memory,
                        'uuid': str(uuid) if uuid else None})
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id', '--format=csv,noheader'], text=True)
    hardware = [tuple(s.strip() for s in line.split(',')) for line in output.splitlines()]
    for visible_id, rec in zip(ids, records, strict=True):
        tokens = visible_id, rec['uuid'] or visible_id
        matched = [entry for entry in hardware if entry[0] in tokens or any(token.startswith('GPU-') and entry[1].startswith(token) for token in tokens)]
        if len(matched) == 1:
            _, rec['uuid'], rec['pci_bus_id'] = matched[0]
            sysfs = Path('/sys/bus/pci/devices') / rec['pci_bus_id'].lower().removeprefix('0000') / 'numa_node'
            rec['numa'] = int(sysfs.read_text()) if sysfs.is_file() else None
    return records


def gpu_preflight(run, probe='required', *, data=None):
    devices = require_allocated_a100()
    import torch
    import torch.distributed as dist

    from .parallel.attention_kernels import flash_backward, flash_forward
    from .parallel.ipc import IPC_CHUNK_ELEMENTS, ipc_row_sum
    from .parallel.kernels import CUDAOps
    from .parallel.precision import OZAKI_BITS, POLICIES, SLICING_TERMS
    from .parallel.workers import parallel_group

    rank, size = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    run = Path(run)
    report = {'rank': rank, 'probe': probe, 'devices': devices, 'environment': environment(), 'cuda': torch.version.cuda,
              'nccl': torch.cuda.nccl.version(), 'cpu_affinity': sorted(os.sched_getaffinity(0)), 'node': platform.node(),
              'required': {}, 'optional': {}}
    with parallel_group(rank, size, 'nccl') as device:
        directory_error = [None]
        if rank == 0:
            try:
                run.mkdir(parents=True, exist_ok=False)
            except OSError as exc:
                directory_error[0] = str(exc)
        dist.broadcast_object_list(directory_error, src=0)
        if directory_error[0] is not None:
            raise RuntimeError(f'Cannot create preflight directory: {directory_error[0]}')

        def check(name, fn, required=True):
            torch.cuda.synchronize(device)
            before = time.monotonic()
            error = None
            metrics = None
            try:
                metrics = fn()
                torch.cuda.synchronize(device)
                if metrics is not None and metrics.get('passed') is False:
                    error = 'Numerical gate failed; see metrics'
            except (ValueError, RuntimeError, AssertionError, FloatingPointError, OSError) as exc:
                error = f'{type(exc).__name__}: {exc}'
            statuses = [None] * size
            dist.all_gather_object(statuses, error)
            success = not any(statuses)
            report['required' if required else 'optional'][name] = {'passed': success, 'errors': statuses,
                                                                    'seconds': time.monotonic() - before}
            if metrics is not None:
                report['required' if required else 'optional'][name]['metrics'] = metrics

        def mm(policy):
            gen = torch.Generator(device=device).manual_seed(12)
            a = torch.randn((19, 33), generator=gen, device=device)
            b = torch.randn((27, 33), generator=gen, device=device).T
            # Test the integer product independently of quantization quality;
            # end-to-end search measures errors on unrounded model tensors.
            if policy in SLICING_TERMS or policy in OZAKI_BITS:
                a, b = a.sign(), b.sign()
            expected = (a.double() @ b.double()).float()
            result = CUDAOps(policy).mm(a, b, 'forward')
            atol, rtol = (0.007, 0.004) if policy == 'fp16_acc32' else (1e-4, 3e-5)
            torch.testing.assert_close(result, expected, atol=atol, rtol=rtol)

        def bf16():
            x = torch.full((16, 16), 2, dtype=torch.bfloat16, device=device)
            torch.testing.assert_close(x @ x, torch.full_like(x, 64))

        def flash():
            # With Q/K zero each query averages exactly the visible V prefixes.
            q = torch.zeros((1, 4, 33, 64), device=device, dtype=torch.bfloat16)
            k = torch.zeros((1, 2, 33, 64), device=device, dtype=torch.bfloat16)
            v = torch.ones_like(k)
            y, saved = flash_forward(q, k, v, causal=True)
            torch.testing.assert_close(y, torch.ones_like(y), atol=2e-3, rtol=2e-3)
            dq, dk, dv = flash_backward(torch.ones_like(y), saved)
            assert dq.count_nonzero().item() == dk.count_nonzero().item() == 0
            torch.testing.assert_close(dv.sum(dim=-2), torch.full_like(dv.sum(dim=-2), 66), atol=0.12, rtol=2e-3)

        signal = torch.full((19,), rank + 1, device=device)

        def reduce():
            a = signal.clone()
            dist.all_reduce(a)
            torch.testing.assert_close(a, torch.full_like(a, 3))

        def reduce_scatter():
            a = torch.cat((signal, 2 * signal))
            out = torch.empty_like(signal)
            dist.reduce_scatter_tensor(out, a)
            torch.testing.assert_close(out, torch.full_like(signal, 3 * (rank + 1)))

        def gather():
            out = signal.new_empty(signal.numel() * 2)
            dist.all_gather_into_tensor(out, signal)
            torch.testing.assert_close(out, torch.cat((torch.ones_like(signal), torch.full_like(signal, 2))))

        def p2p():
            dst = torch.empty_like(signal)
            pair = [dist.P2POp(dist.isend, signal, 1-rank), dist.P2POp(dist.irecv, dst, 1-rank)]
            if rank:
                pair.reverse()
            for job in dist.batch_isend_irecv(pair):
                job.wait()
            torch.testing.assert_close(dst, torch.full_like(dst, 2 - rank))

        def graph(communicate):
            entry = signal.clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = entry * 2
                if communicate:
                    dist.all_reduce(out)
            for delta in (0, 1, 7):
                entry.copy_(signal + delta)
                graph.replay()
                expected = 2 * (3 + 2 * delta if communicate else rank + 1 + delta)
                torch.testing.assert_close(out, torch.full_like(out, expected))

        def ipc():
            x = torch.full((2 * IPC_CHUNK_ELEMENTS + 13,), rank + 1.0, device=device)
            x[-13:].mul_(2)
            with ipc_row_sum(rank, device, 'ipc') as peer_sum:
                result = peer_sum(x)
                assert (result[:-13] == 3).all().item() and (result[-13:] == 6).all().item()

        def train_graph(mode):
            from dataclasses import replace

            from .presets import get_preset
            from .train.loop import TinyCorpus, Trainer

            p = replace(get_preset('d329', tiny=True), layers=2, overlap=False)
            data = TinyCorpus(p, 'train'), TinyCorpus(p, 'valid')
            options = dict(rank=rank, size=size, device=device, seed=336)
            eager = Trainer(p, *data, **options)
            captured = Trainer(replace(p, graph=mode), *data, **options)
            try:
                for rate in (.0002, .00007, .0004):
                    a, b = (t.update(lr=rate, accum=p.accum, progress=0.5) for t in (eager, captured))
                    assert abs(a['loss'] - b['loss']) < 2e-3
                    assert abs(a['grad_norm'] - b['grad_norm']) < 2e-2
                    for name, rec in eager.model.params.items():
                        torch.testing.assert_close(captured.model.params[name].tensor, rec.tensor,
                                                   atol=2e-4, rtol=1e-3, msg=name)
                assert eager.optim.step_count.item() == captured.optim.step_count.item() == 3
            finally:
                eager.close()
                captured.close()

        def cce():
            from .train.ops import linear_nll

            x = torch.randn((137, 33), device=device, requires_grad=True)
            w = torch.randn((4097, 33), device=device, requires_grad=True)
            target = torch.arange(137, device=device) * 19
            results = []
            peaks = {}
            for streaming in (False, True):
                torch.cuda.synchronize(device)
                baseline = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                nll = linear_nll(x, w, target, cap=30, cce=streaming, token_tile=47, vocab_tile=1024)
                results.append((nll, *torch.autograd.grad(nll.sum(), (x, w))))
                torch.cuda.synchronize(device)
                peaks['streaming' if streaming else 'materialized'] = torch.cuda.max_memory_allocated(device) - baseline
            for a, b in zip(*results, strict=True):
                torch.testing.assert_close(a, b, atol=0.024, rtol=0.015)
            return {'additional_peak_allocated_bytes': peaks}

        if probe == 'required':
            for name, fn in (('bf16', bf16), ('gemm_ieee', lambda: mm('ieee')), ('causal_flash_forward_backward', flash),
                             ('all_reduce', reduce), ('reduce_scatter', reduce_scatter), ('all_gather', gather), ('matched_p2p', p2p)):
                check(name, fn)
        elif probe == 'gemm_low':
            for policy in POLICIES:
                if policy != 'ieee':
                    check('gemm_' + policy, lambda policy=policy: mm(policy), required=False)
        elif probe == 'ddp_rescreen':
            from .train.rescreen_probes import ddp_rescreen

            check(probe, lambda: ddp_rescreen(device, rank, size), required=False)
        elif probe == 'ddp_rescreen_xl':
            from .train.rescreen_probes import ddp_rescreen_xl

            check(probe, lambda: ddp_rescreen_xl(device, rank, size, run, data), required=False)
        else:
            checks = {'graph_compute': lambda: graph(False), 'graph_collective': lambda: graph(True), 'ipc': ipc, 'cce': cce}
            for mode in ('compute', 'optim', 'full'):
                checks['train_graph_' + mode] = lambda mode=mode: train_graph(mode)
            check(probe, checks[probe], required=False)
        report['passed'] = all(entry['passed'] for group in ('required', 'optional')
                               for entry in report[group].values())
        atomic_json(run / f'rank-{rank}.json', report)
        dist.barrier()
    failed = [name for group in ('required', 'optional') for name, entry in report[group].items() if not entry['passed']]
    if failed:
        raise RuntimeError(f'Failed {probe} device checks: {failed}; see {run}')
    print(json.dumps({'rank': rank, 'report': str(run / f'rank-{rank}.json')}))
