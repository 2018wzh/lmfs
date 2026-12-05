"""Supervise serial DDP research on one allocated GPU pair."""

import argparse
import errno
import hashlib
import json
import math
import os
import re
import select
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from a3.assets import atomic_json, sha256
from a3.owt import SEQ, VALID_NUM, verify_manifest
from a3.presets import Preset, get_preset, get_recipe

TOTAL_SECONDS = 12 * 3600
TEARDOWN_SECONDS = 8
KILL_SECONDS = 3
RECOVERY_SECONDS = 23 * 60
STRICT_PROFILE = '8h-strict'
PROFILES = {'12h': (TOTAL_SECONDS, RECOVERY_SECONDS), STRICT_PROFILE: (8 * 3600, 20 * 60)}
MARKER = 'A3_DDP_SLOT_ID'
SCHEDULERS = ('SLURM_JOB_ID', 'PBS_JOBID', 'LSB_JOBID', 'A3_ALLOCATED_GPUS')
PEAK_LRS = (2e-4, 4e-4, 6e-4, 8e-4, 1e-3)
PROBES = ('ddp_rescreen', 'ddp_rescreen_xl')
GATES = ('cuda_acceptance', *PROBES)

# True selects an entirely CUDA file. Other files select these explicit tests
# plus any parameterized CUDA device variants, not their CPU twins.
CUDA_TESTS = {
    'test_sm80.py': True,
    'test_attention_numerics.py': True,
    'test_depth_memory.py': ('test_cuda_depth_streaming_matches_full_reference_vjp',
                             'test_cuda_depth_bfloat16_vjp_with_a_frozen_source'),
    'test_experts.py': ('test_grouped_expert_tail_and_rerouting_match_dense_forward_and_vjp',),
    'test_int8_gemm.py': ('test_sm80_signed_mma_and_slices_match_cpu',),
    'test_int8_training.py': (),
    'test_ipc.py': ('test_ipc_cuda_tail_mismatch_and_abort',),
    'test_optim_dp.py': ('test_nccl_large_fp32_gradients_keep_finite_norm_when_sharded',
                         'test_norm_capture_reduces_fresh_gradients_in_same_storage',
                         'test_fused_adam_graph_uses_fresh_device_scalars_and_moments'),
    'test_ozaki2.py': ('test_sm80_integer_grid_matches_cpu_exact_dot',),
    'test_parallel.py': (),
    'test_precision_policy.py': ('test_projection_graph_separates_left_and_same_storage_rhs_dtypes',),
    'test_recurrent.py': (),
    'test_train_op_edges.py': ('test_cuda_tiled_ce_tail_ignored_rows_and_vjp',
                              'test_cuda_tiled_ce_preserves_log_vocab_for_huge_equal_logits'),
    'test_training.py': ('test_graph_ddp_rejects_rank_local_nonfinite_before_commit',),
}
DDP_CUDA_TESTS = {name: CUDA_TESTS[name] for name in (
    'test_attention_numerics.py', 'test_depth_memory.py', 'test_experts.py',
    'test_int8_training.py', 'test_optim_dp.py', 'test_recurrent.py',
    'test_train_op_edges.py', 'test_training.py',
)}


@dataclass(frozen=True)
class Slot:
    key: str
    phase: str
    seconds: int
    preset: Preset | None = None
    every: int = 0
    seed: int = 336
    probe: str = ''
    steps: int = 0

    @property
    def trainer_budget(self):
        return self.seconds - TEARDOWN_SECONDS


@dataclass(frozen=True)
class Deadline:
    utc: float
    monotonic: float

    def remaining(self, wall=time.time, mono=time.monotonic):
        return min(self.utc - wall(), self.monotonic - mono())

    def earlier(self, other):
        return Deadline(min(self.utc, other.utc), min(self.monotonic, other.monotonic))


def _layout(p):
    return (p.microbatch, p.accum, p.recompute, p.recompute_every)


def _historical_xl():
    return replace(get_preset('xl'), local=1024, schedule='wsd_end')


def _calibration_slots():
    pre = [Slot(name, 'calibration', seconds, probe=name)
           for name, seconds in zip(GATES, (420, 240, 840), strict=True)]
    for mb, accum in ((1, 8), (2, 4)):
        for key, recompute, interval in (('all', True, 1), ('alternate', True, 2), ('off', False, 1)):
            p = replace(_historical_xl(), microbatch=mb, accum=accum, recompute=recompute, recompute_every=interval)
            pre.append(Slot(f'grid-mb{mb}-{key}', 'calibration', 200, p, steps=6))
    return pre


def _research_slots():
    ids = ('b0', 'ngpt', 'muon-01', 'muon-02', 'muon-04', 'polar3', 'polar4', 'polar5', 'mtp0', 'mtp005', 'mtp',
           'mtp020', 'cce', 'qk', 'rfast', 'rmatch', 'zero_residual', 'doc', 'v1_half', 'cautious_update', 'batch_warm',
           'tail_ema', 'tail_lawa', 'attnres_block', 'attnres_full', 'moe', 'looped_moe', 'wsd_end', 'wsd_early', 'cosine')
    slots = [Slot('b0-240', 'd329', 480, get_recipe('b0'), 240)]
    for key in ids:
        if key.startswith('muon-'):
            p = replace(get_recipe('muon'), muon_lr=int(key[-2:]) / 100)
        elif key in ('tail_ema', 'tail_lawa'):
            p = replace(get_recipe('b0'), average=key)
        else:
            p = get_recipe(key)
        slots.append(Slot(key, 'd329', 480, p, 60 if key in ('b0', 'tail_ema', 'tail_lawa', 'cosine') else 240))
    return [*slots, Slot('cosine-240', 'd329', 480, get_recipe('cosine'), 240)]


def _lr_slots(system):
    return [Slot(f'xl-lr-{lr:.0e}', 'xl_lr', 1440, replace(system, lr=lr), 480) for lr in PEAK_LRS]


def _combo_slots(base):
    a = replace(base, init='zero_residual', doc=True, v1=.5, cautious=True)
    return [Slot(f'xl-combo-{key}', 'xl_combinations', 1440, p, 480) for key, p in (
        ('a', a), ('b', replace(a, batch_schedule='warm')), ('c', replace(base, wsd_start=.50)),
        ('d', replace(base, average='tail_ema')))]


def _pair_slots(challenger):
    return [Slot(key, 'xl_pair', 5400, p, 600, 337) for key, p in (
        ('xl-final-baseline', _historical_xl()), ('xl-final-challenger', challenger))]


def _phase_slots(phase, profile, preset=None):
    strict = profile == STRICT_PROFILE
    if phase == 'calibration':
        return _calibration_slots()
    if phase == 'd329':
        slots = _research_slots()
        if not strict:
            return slots
        return [replace(s, key=s.key.removesuffix('-240') + '-150' if s.key.endswith('-240') else s.key,
                        seconds=300, every=45 if s.every == 60 else 150) for s in slots]
    builders = {'xl_lr': _lr_slots, 'xl_combinations': _combo_slots, 'xl_pair': _pair_slots}
    slots = builders[phase](preset or _historical_xl())
    if not strict:
        return slots
    return [replace(s, seconds=3600 if phase == 'xl_pair' else 900, every=300) for s in slots]


def preview(profile='12h'):
    total, reserve = PROFILES[profile]
    slots = lambda phase: _phase_slots(phase, profile)
    phases = [
        {'phase': 'calibration', 'slots': [asdict(s) for s in slots('calibration')],
         'selection': 'both-rank numerical pass, peak reserved <=95%; fastest five-step median; within 2% prefer less memory'},
        {'phase': 'd329', 'slots': [asdict(s) for s in slots('d329')],
         'selection': 'compare only at the same validation cadence; no D329 run promotes to XL'},
        {'phase': 'xl_lr', 'slots': [asdict(s) | {'preset': None, 'peak_lr': s.preset.lr}
                                     for s in slots('xl_lr')],
         'selection': 'selected layout, lowest complete terminal NLL; tie goes to lower LR; top grid edge is right-censored'},
        {'phase': 'xl_combinations', 'slots': [asdict(s) | {'preset': None, 'changes': c}
            for s, c in zip(slots('xl_combinations'), (
                ['zero_residual', 'doc', 'v1_half', 'cautious_update'],
                ['zero_residual', 'doc', 'v1_half', 'cautious_update', 'batch_warm'],
                ['wsd_start=.50'], ['tail_ema']), strict=True)],
         'selection': 'winner must beat the corresponding same-LR original; otherwise keep the original'},
        {'phase': 'xl_pair', 'slots': [dict(asdict(s), preset=None) if s.key.endswith('challenger') else asdict(s)
                                     for s in slots('xl_pair')],
         'selection': 'use a distinct eligible challenger; seed 337; both need eight timely distinct steps to rank'},
    ]
    return {'profile': profile, 'hard_deadline_seconds': total, 'recovery_seconds': reserve,
            'retry_enabled': profile != STRICT_PROFILE, 'formal': False,
            'teardown_seconds_per_slot': TEARDOWN_SECONDS, 'validation_windows': VALID_NUM, 'phases': phases}


def _read(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _official_point(row, budget=None):
    return (isinstance(row, dict) and type(row.get('step')) is int and row['step'] > 0
            and type(row.get('tokens')) is int and row['tokens'] > 0
            and row.get('formal') is False and row.get('timely') is True
            and _positive(row.get('elapsed_seconds'))
            and (budget is None or row['elapsed_seconds'] <= budget)
            and row.get('shape') == [VALID_NUM, SEQ] and row.get('rank_shapes') == [[VALID_NUM // 2, SEQ]] * 2
            and row.get('count') == VALID_NUM * SEQ and _positive(row.get('loss'))
            and _positive(row.get('nll_sum')) and math.isclose(row['loss'], row['nll_sum'] / row['count'], rel_tol=1e-10))


def _points(result, budget):
    points = {r['step']: r for r in result['validation'] if _official_point(r, budget)}
    return sorted(points.values(), key=lambda r: r['step'])


def _terminal(result, budget):
    if result.get('status') != 'complete':
        return None
    step = result['steps']
    points = _points(result, budget)
    if (not points or points[-1].get('terminal') is not True or points[-1]['step'] != step
            or result['terminal_validation_step'] != step
            or result['terminal_checkpoint_step'] != step or points[-1]['tokens'] != result['tokens']):
        return None
    return points[-1]


def _tail_score(result, budget):
    points = _points(result, budget)
    if len(points) >= 8:
        return math.fsum(p['loss'] for p in points[-8:]) / 8
    return None


def _finite_at_least(value, lower):
    return type(value) in (int, float) and math.isfinite(value) and value >= lower


def _check_strict_metrics(result, events, budget):
    train = {}
    validation = []
    last_elapsed = last_tokens = 0
    for i, event in enumerate(events):
        elapsed = event.get('elapsed_seconds')
        if (event.get('event_id') != i or not _finite_at_least(elapsed, last_elapsed)
                or not _positive(event.get('loss')) or not _finite_at_least(event.get('lr'), 0)
                or not _finite_at_least(event.get('grad_norm'), 0)):
            raise ValueError('Nonfinite or out-of-order training/validation event')
        last_elapsed = elapsed
        step, tokens = event.get('step'), event.get('tokens')
        if event.get('kind') == 'train':
            if (type(step) is not int or step != len(train) + 1 or type(tokens) is not int
                    or tokens <= last_tokens or not _positive(event.get('step_seconds'))):
                raise ValueError('Invalid committed-update order, token count, or timing')
            train[step] = event
            last_tokens = tokens
        elif event.get('kind') == 'valid':
            if (not _official_point(event, budget) or step != len(train)
                    or tokens != last_tokens or not _positive(event.get('validation_seconds'))):
                raise ValueError('Validation does not match the latest committed update')
            previous = train[step]
            if (any(event[k] != previous[k] for k in ('lr', 'grad_norm'))
                    or (validation and step <= validation[-1]['step'])):
                raise ValueError('Duplicate validation or inconsistent update metrics')
            validation.append(event)
        else:
            raise ValueError('Unexpected metric event in a from-scratch run')
    if (not train or len(train) != result['steps'] or last_tokens != result['tokens']
            or result.get('published_checkpoint_step') != result['steps']
            or result.get('validation_count') != len(validation)
            or len(validation) != len(result['validation'])
            or any(any(event.get(k) != value for k, value in row.items())
                   for event, row in zip(validation, result['validation'], strict=True))
            or [v['terminal'] for v in validation] != [False] * (len(validation) - 1) + [True]):
        raise ValueError('Metrics, validation history and published checkpoint disagree')
    timings = result['timing_seconds']
    if not _finite_at_least(timings.get('cold_start'), 0) or not all(
        _positive(timings.get(k)) for k in ('train', 'validation', 'save', 'last_step', 'last_validation', 'last_save')
    ):
        raise ValueError('Missing or nonfinite timing evidence')


def _grid_winner(rows, numeric, device_bytes):
    eligible = [(slot, row) for slot, row in rows if _layout(slot.preset) in numeric and row.get('status') == 'complete'
                and all(used * 100 <= limit * 95 for used, limit in
                        zip(row['peak_reserved_bytes_by_rank'], device_bytes, strict=True))]
    if not eligible:
        return None
    fastest = min(row['median_step_seconds'] for _, row in eligible)
    close = [(s, r) for s, r in eligible if r['median_step_seconds'] < fastest * 1.02]
    return min(close, key=lambda sr: (max(sr[1]['peak_reserved_bytes_by_rank']), sr[1]['median_step_seconds'], sr[0].key))[0]


def _ordered(rows):
    return sorted(((s, r) for s, r in rows if r.get('status') == 'complete'),
                  key=lambda sr: (sr[1]['terminal']['loss'], sr[0].preset.lr, sr[0].key))


def _challenger(lr_rows, combo_rows):
    lr = _ordered(lr_rows)
    if not lr:
        return None
    base, evidence = lr[0]
    combos = _ordered(combo_rows)
    best = combos[0][0] if combos and combos[0][1]['terminal']['loss'] < evidence['terminal']['loss'] else base
    historical = _historical_xl()
    if best.preset != historical:
        return best
    return next((s for s, _ in _ordered(lr_rows + combo_rows) if s.preset != historical), None)


def _boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip()


@contextmanager
def _lock(path):
    import fcntl

    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise RuntimeError(f'Another supervisor owns {path}') from exc
            raise
        yield fd
    finally:
        os.close(fd)


def _device_lock_path(identity):
    return Path('/tmp') / f'a3-ddp-{hashlib.sha256(identity.encode()).hexdigest()}.lock'


def _owned_pids(token):
    marker = f'{MARKER}={token}'.encode()
    for path in Path('/proc').iterdir():
        if path.name.isdecimal():
            try:
                with (path / 'environ').open('rb') as f:
                    if marker in f.read().split(b'\0'):
                        yield int(path.name)
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue


def _signal_owned(token, sig):
    # Torch elastic can put ranks in new sessions. A group signal alone misses them.
    for pid in _owned_pids(token):
        fd = None
        try:
            if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
                try:
                    fd = os.pidfd_open(pid)
                except OSError as exc:
                    if exc.errno != errno.ENOSYS:
                        raise
            with (Path('/proc') / str(pid) / 'environ').open('rb') as f:
                if f'{MARKER}={token}'.encode() in f.read().split(b'\0'):
                    if fd is None:
                        os.kill(pid, sig)
                    else:
                        signal.pidfd_send_signal(fd, sig)
        except (FileNotFoundError, ProcessLookupError):
            continue
        finally:
            if fd is not None:
                os.close(fd)


def _stop_owned(token, deadline, process=None):
    _signal_owned(token, signal.SIGTERM)
    while deadline.remaining() > 1 and next(_owned_pids(token), None) is not None:
        time.sleep(.05)
    _signal_owned(token, signal.SIGKILL)
    while deadline.remaining() > 0:
        if process is not None:
            process.poll()
        if next(_owned_pids(token), None) is None:
            break
        time.sleep(.025)
    return next(_owned_pids(token), None) is None


def _guard(argv):
    gate, utc, monotonic, token, report, *cmd = argv
    gate = int(gate)
    deadline = Deadline(float(utc), float(monotonic))
    if os.read(gate, 1) != b'1' or deadline.remaining() <= KILL_SECONDS:
        return 125
    status = 'exited'
    with subprocess.Popen(cmd, env=os.environ | {MARKER: token}, start_new_session=True) as child:
        while child.poll() is None:
            wait = deadline.remaining() - KILL_SECONDS
            if wait <= 0:
                status = 'timeout'
                break
            if select.select([gate], [], [], min(.2, wait))[0]:
                status = 'interrupted'
                break
        if child.poll() is None or next(_owned_pids(token), None) is not None:
            if child.poll() is not None and status == 'exited':
                status = 'leaked_workers'
            stop = deadline.earlier(Deadline(time.time() + KILL_SECONDS, time.monotonic() + KILL_SECONDS))
            if not _stop_owned(token, stop, child):
                status = 'leaked_workers'
        # Popen.__exit__ waits; only enter it after the local child has been killed/reaped.
        if child.poll() is None:
            child.kill()
            try:
                child.wait(timeout=max(0., deadline.remaining()))
            except subprocess.TimeoutExpired:
                os._exit(126)
        atomic_json(report, {'status': status, 'returncode': child.returncode, 'finished_utc': time.time(),
                             'finished_monotonic': time.monotonic()})
    return 0


def _failure(path):
    with path.open('rb') as f:
        f.seek(max(0, f.seek(0, os.SEEK_END) - 24_576))
        text = f.read().decode(errors='replace').lower()
    for kind, pattern in (
        ('oom', r'out of memory|cuda_error_out_of_memory|cublas_status_alloc_failed'),
        ('nonfinite', r'non.?finite|invalid validation nll'),
        ('storage_error', r'no space left|disk quota exceeded'),
        ('nccl_error', r'distbackenderror|watchdog.*collective|nccl\w*\s*(?:error|timed out)'),
    ):
        if re.search(pattern, text):
            return kind
    return 'error'


def _owt(root):
    root = root.resolve()
    if not (root / 'manifest.json').is_file():
        root = (root / 'owt').resolve()
    before = sha256(root / 'manifest.json')
    verify_manifest(root)
    if sha256(root / 'manifest.json') != before:
        raise ValueError('OWT manifest changed during verification')
    return root, before


def _release(package):
    files = [*package.glob('*.py'), *package.glob('*.toml')]
    for directory in ('train', 'research', 'parallel', 'scripts'):
        files.extend(p for p in (package / directory).iterdir() if p.suffix in ('.py', '.cu', '.sh'))
    files.extend((package / 'tests').glob('*.py'))
    manifest = {p.relative_to(package).as_posix(): sha256(p) for p in sorted(files)}
    return manifest, hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _train_command(slot, data, config, run, reserves):
    cmd = ['train', '--config', str(config), '--backend', 'nccl', '--data', str(data), '--run', str(run),
           '--validation', 'official', '--seed', str(slot.seed), '--diagnostic-every', '0']
    if slot.steps:
        return cmd + ['--steps', str(slot.steps)]
    return cmd + ['--budget-seconds', str(slot.trainer_budget), '--valid-every-seconds', str(slot.every),
                  '--validation-reserve-seconds', str(reserves['validation']),
                  '--checkpoint-reserve-seconds', str(reserves['save'])]


def _torchrun(cmd):
    return [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2', '-m', 'a3', *cmd]


def _cuda_report_passes(report, uuids):
    return (report['exit_code'] == 0 and not report['missing']
            and [d['uuid'] for d in report['devices']] == uuids and bool(report['outcomes'])
            and all(phases == dict.fromkeys(('setup', 'call', 'teardown'), 'passed')
                    for phases in report['outcomes'].values()))


def _cuda_acceptance(output, profile='12h'):
    suites = DDP_CUDA_TESTS if profile == STRICT_PROFILE else CUDA_TESTS
    import pytest

    from a3.gpu_ready import require_allocated_a100

    devices = require_allocated_a100()
    package = Path(__file__).resolve().parents[1]
    outcomes = {}
    coverage = {name: set() for name in suites}

    class Capture:
        def pytest_collection_modifyitems(self, config, items):
            chosen, excluded = [], []
            for item in items:
                file = item.path.name
                suite = suites.get(file, ())
                params = item.callspec.params if hasattr(item, 'callspec') else {}
                name = item.name.split('[', 1)[0]
                if suite is True or name in suite or str(params.get('device', '')).split(':')[0] == 'cuda':
                    outcomes[item.nodeid] = {}
                    coverage[file].add(name)
                    chosen.append(item)
                else:
                    excluded.append(item)
            items[:] = chosen
            config.hook.pytest_deselected(items=excluded)

        def pytest_runtest_logreport(self, report):
            outcomes[report.nodeid][report.when] = 'xfail' if getattr(report, 'wasxfail', False) else report.outcome

    args = ['-q', '-ra', '-o', 'addopts=', '--rootdir', str(package),
            *(str(package / 'tests' / file) for file in suites)]
    exit_code = int(pytest.main(args, plugins=[Capture()]))
    missing = [file for file, names in coverage.items() if not names]
    missing += [f'{file}::{name}' for file, names in suites.items() if names is not True
                for name in names if name not in coverage[file]]
    report = {'profile': profile, 'command': ['pytest', *args], 'devices': devices, 'exit_code': exit_code,
              'outcomes': outcomes, 'missing': missing}
    atomic_json(output, report)
    return 0 if _cuda_report_passes(report, [d['uuid'] for d in devices]) else 1


def _probe_reports(run, probe, uuids):
    reports = [_read(run / f'rank-{rank}.json') for rank in range(2)]
    for rank, report in enumerate(reports):
        if (report['rank'] != rank or report['probe'] != probe or report['passed'] is not True
                or report['optional'][probe]['passed'] is not True
                or [d['uuid'] for d in report['devices']] != uuids):
            raise ValueError(f'{probe} did not pass on assigned rank {rank}')
    if probe != 'ddp_rescreen_xl':
        return []
    expected = {_layout(s.preset) for s in _calibration_slots() if s.steps}
    layouts = []
    for report in reports:
        metrics = report['optional'][probe]['metrics']
        frozen = metrics['frozen_validation']
        if (frozen['passed'] is not True or frozen['expected_count'] != VALID_NUM * SEQ
                or len(frozen['measurements']) != 2 or any(r['count'] != VALID_NUM * SEQ for r in frozen['measurements'])):
            raise ValueError('XL frozen validation did not cover both microbatch layouts and all official tokens')
        rows = metrics['layouts']
        evidence = {(r['microbatch'], r['accum'], r['recompute'], r['recompute_every']):
                    (r['status'], r['passed']) for r in rows}
        if (len(rows) != len(expected) or set(evidence) != expected
                or any(status not in (('passed', True), ('oom', False)) for status in evidence.values())
                or evidence[_layout(_historical_xl())] != ('passed', True)):
            raise ValueError('XL numerical evidence does not cover all six layouts and a passing baseline')
        layouts.append(evidence)
    if layouts[0] != layouts[1]:
        raise ValueError('Ranks disagree on XL numerical evidence')
    return [list(layout) for layout, (status, _) in layouts[0].items() if status == 'passed']


def _baseline_oom(paths, uuids):
    try:
        for rank, path in enumerate(paths):
            report = _read(path)
            checks = report['optional']['ddp_rescreen_xl']
            rows = checks.get('metrics', {}).get('layouts', [])
            if (report['rank'] != rank or report['probe'] != 'ddp_rescreen_xl' or report['passed'] is not False
                    or [d['uuid'] for d in report['devices']] != uuids or len(rows) != 1):
                return False
            row = rows[0]
            if (row['microbatch'], row['accum'], row['recompute'], row['recompute_every'],
                    row['status'], row['passed']) != (*_layout(_historical_xl()), 'oom', False):
                return False
        return len(paths) == 2
    except (KeyError, TypeError, ValueError):
        return False


def _hash_until(path, deadline):
    digest = hashlib.sha256()
    buffer = memoryview(bytearray(1 << 20))
    with path.open('rb') as f:
        while count := f.readinto(buffer):
            if deadline.remaining() <= 0:
                raise TimeoutError('Hard deadline expired while checking checkpoint evidence')
            digest.update(buffer[:count])
    return digest.hexdigest()


def _checkpoint(run, meta, required_keys, step, deadline):
    manifest = _locate_manifest(run / 'checkpoints' / 'current.json')
    receipt = _read(manifest)
    identity = receipt['identity']
    if (receipt['generation'] != manifest.parent.name or not required_keys <= identity.keys()
            or any(meta.get(k) != v for k, v in identity.items()) or receipt['step'] != step
            or len(receipt['shards']) != 2 or receipt['committed_utc'] > deadline.utc):
        raise ValueError('Terminal checkpoint identity or step does not match')
    for rank, record in enumerate(receipt['shards']):
        name = f'rank-{rank}.pt'
        path = manifest.parent / name
        if (record['file'] != name or path.is_symlink() or path.stat().st_size != record['bytes']
                or _hash_until(path, deadline) != record['sha256']):
            raise ValueError(f'Terminal checkpoint shard {rank} failed SHA-256 verification')
    return manifest


class Supervisor:
    def __init__(self, root, data, identity, *, profile='12h', wall=time.time, mono=time.monotonic):
        total, _ = PROFILES[profile]
        self.profile = profile
        self.strict = profile == STRICT_PROFILE
        self.root, self.data = root, data
        self.identity = identity | {'profile': profile, 'budget_seconds': total}
        self.wall, self.mono = wall, mono
        self.state_path = root / 'state.json'
        self.lock_fds = []
        if self.state_path.exists():
            self.state = _read(self.state_path)
            prior = self.state['identity']
            if not self.strict:
                prior = {'profile': '12h', 'budget_seconds': TOTAL_SECONDS} | prior
            if self.state['schema'] != 1 or prior != self.identity:
                raise ValueError('Resume requires the original release, interpreter, OWT and allocation on the same boot')
        else:
            if any(p.name != '.supervisor.lock' for p in root.iterdir()):
                raise ValueError('New campaign root must be empty')
            self.state = {'schema': 1, 'identity': self.identity, 'status': 'running',
                          'start_utc': wall(), 'start_monotonic': mono(), 'attempts': {},
                          'active': None, 'retry': None, 'devices': None}
            self.state['deadline_utc'] = self.state['start_utc'] + total
            self.state['deadline_monotonic'] = self.state['start_monotonic'] + total
            self.save()
        if (self.state['deadline_utc'] != self.state['start_utc'] + total
                or self.state['deadline_monotonic'] != self.state['start_monotonic'] + total):
            raise ValueError('Stored deadline does not match the original profile budget')
        self.deadline = Deadline(self.state['deadline_utc'], self.state['deadline_monotonic'])
        cal_seconds = sum(s.seconds for s in _phase_slots('calibration', profile))
        self.cal_deadline = Deadline(self.state['start_utc'] + cal_seconds, self.state['start_monotonic'] + cal_seconds)
        self.env = os.environ | {'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
                                 'TORCH_NCCL_ASYNC_ERROR_HANDLING': '1',
                                 'TRITON_CACHE_DIR': identity.get('triton_cache_dir', str(root / 'triton-cache'))}

    def save(self, record=None):
        atomic_json(self.state_path, self.state)
        if record is not None:
            atomic_json(self.root / record['directory'] / 'status.json', record)

    def remaining(self, deadline=None):
        return self.deadline.earlier(deadline or self.deadline).remaining(self.wall, self.mono)

    def recover(self):
        active = self.state['active']
        if active:
            bound = self.deadline.earlier(Deadline(self.wall() + KILL_SECONDS, self.mono() + KILL_SECONDS))
            if not _stop_owned(active['token'], bound):
                raise RuntimeError('The previous owned process did not exit')
            self.state['active'] = None
        for attempts in self.state['attempts'].values():
            if attempts[-1]['status'] == 'running':
                attempts[-1].update(status='interrupted', ended_utc=self.wall())
            # Recreate the mirror if the previous supervisor died after committing state.
            self.save(attempts[-1])

    def _attempt(self, slot):
        attempts = self.state['attempts'].setdefault(slot.key, [])
        directory = self.root / 'jobs' / slot.key
        n = len(attempts) + 1
        while (path := directory / f'{n:02d}').exists():
            n += 1
        path.mkdir(parents=True)
        record = {'slot': asdict(slot), 'directory': path.relative_to(self.root).as_posix(), 'status': 'running',
                  'started_utc': self.wall(), 'started_monotonic': self.mono()}
        attempts.append(record)
        self.save(record)
        return path, record

    def skip(self, slot, reason):
        existing = self.state['attempts'].get(slot.key)
        if existing:
            return existing[-1]
        _, record = self._attempt(slot)
        record.update(status=reason, ended_utc=self.wall())
        self.save(record)
        return record

    def _process(self, directory, cmd, deadline, start):
        token = uuid.uuid4().hex
        guard = [sys.executable, str(Path(__file__).resolve()), '_guard', None, str(deadline.utc),
                 str(deadline.monotonic), token, str(directory / 'process.json'), *cmd]
        env = self.env | {'A3_SLOT_START_UTC': str(start[0]), 'A3_SLOT_START_MONOTONIC': str(start[1])}
        rd, wr = os.pipe()
        guard[3] = str(rd)
        proc = None
        clean = True
        try:
            with (directory / 'stdout.log').open('wb') as out, (directory / 'stderr.log').open('wb') as err:
                proc = subprocess.Popen(guard, stdout=out, stderr=err, env=env, start_new_session=True,
                                        pass_fds=(rd, *self.lock_fds))
            self.state['active'] = {'token': token, 'directory': directory.relative_to(self.root).as_posix()}
            self.save()
            if self.remaining(deadline) > KILL_SECONDS:
                os.write(wr, b'1')
            else:
                return {'status': 'timeout', 'returncode': None}
            try:
                proc.wait(timeout=max(0., self.remaining(deadline)))
            except subprocess.TimeoutExpired:
                return {'status': 'timeout', 'returncode': None}
            path = directory / 'process.json'
            if not path.is_file():
                return {'status': 'launch_error', 'returncode': proc.returncode}
            return _read(path)
        finally:
            os.close(rd)
            os.close(wr)
            # Closing the gate also tells the independent guard to stop on supervisor death.
            if proc is not None:
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=max(0., min(KILL_SECONDS, self.remaining(deadline))))
                    except subprocess.TimeoutExpired:
                        proc.kill()
                stop = deadline.earlier(Deadline(self.wall() + KILL_SECONDS, self.mono() + KILL_SECONDS))
                clean = _stop_owned(token, stop)
            if clean:
                self.state['active'] = None
                self.save()
            else:
                raise RuntimeError('Owned CUDA processes did not exit; refusing to start another slot')

    def inventory(self):
        directory = self.root / 'inventory' / uuid.uuid4().hex
        directory.mkdir(parents=True)
        start = self.wall(), self.mono()
        end = Deadline(start[0] + 30, start[1] + 30).earlier(self.deadline)
        if self.state['devices'] is None:
            end = end.earlier(self.cal_deadline)
        cmd = [sys.executable, '-c', 'import json; from a3.gpu_ready import require_allocated_a100; '
               'print(json.dumps(require_allocated_a100()))']
        proc = self._process(directory, cmd, end, start)
        if proc['status'] != 'exited' or proc['returncode'] != 0 or self.remaining() <= 0:
            raise RuntimeError(f'Allocation check did not complete: {directory / "stderr.log"}')
        devices = _read(directory / 'stdout.log')
        uuids = [d['uuid'] for d in devices]
        if (len(devices) != 2 or not all(isinstance(uid, str) and uid.startswith('GPU-') for uid in uuids)
                or len(set(uuids)) != 2 or any(not _positive(d['bytes']) for d in devices)):
            raise ValueError('Expected two distinct physical A100 UUIDs with recorded capacities')
        old = self.state['devices']
        if old is not None and [(d['uuid'], d['bytes']) for d in old] != [(d['uuid'], d['bytes']) for d in devices]:
            raise ValueError('Resume requires the same two physical devices in logical rank order')
        self.state['devices'] = devices
        self.save()
        return uuids

    def _can_retry(self, slot, existing, bound, future):
        if self.strict:
            return False
        return (self.state['retry'] is None and existing['status'] in {'interrupted', 'timeout', 'launch_error', 'nccl_error'}
                and slot.seconds <= RECOVERY_SECONDS and self.remaining(bound) >= slot.seconds
                and self.remaining() >= slot.seconds + future)

    def _evidence(self, directory, paths):
        return {p.relative_to(directory).as_posix(): sha256(p) for p in paths}

    def _verified(self, record):
        directory = self.root / record['directory']
        if any(sha256(directory / name) != digest for name, digest in record.get('evidence', {}).items()):
            raise ValueError(f'Accepted evidence changed: {directory}')
        if record['slot']['phase'] == 'xl_pair' and 'checkpoint_manifest' in record:
            manifest = directory / record['checkpoint_manifest']
            for shard in _read(manifest)['shards']:
                path = manifest.parent / shard['file']
                if path.is_symlink() or path.stat().st_size != shard['bytes'] or sha256(path) != shard['sha256']:
                    raise ValueError(f'Accepted finalist checkpoint changed: {path}')

    def _remove_verified_shards(self, record):
        if record['slot']['phase'] == 'xl_pair' or 'checkpoint_manifest' not in record:
            return
        directory = self.root / record['directory']
        checkpoint = directory / record['checkpoint_manifest']
        for rank in range(2):
            (checkpoint.parent / f'rank-{rank}.pt').unlink(missing_ok=True)

    def _collect(self, slot, directory, run, budget):
        if slot.probe == 'cuda_acceptance':
            report = _read(run)
            if self.strict and report.get('profile') != self.profile:
                raise ValueError('CUDA test report did not use the strict DDP-only profile')
            if not _cuda_report_passes(report, [d['uuid'] for d in self.state['devices']]):
                raise ValueError('CUDA acceptance is missing required passing tests')
            return {'status': 'passed', 'executed_tests': len(report['outcomes']),
                    'evidence': self._evidence(directory, [run])}
        if slot.probe:
            uuids = [d['uuid'] for d in self.state['devices']]
            numeric = _probe_reports(run, slot.probe, uuids)
            return {'status': 'passed', 'numeric_layouts': numeric, 'evidence': self._evidence(
                directory, [run / f'rank-{rank}.json' for rank in range(2)])}
        result_path, run_path, metrics_path = (run / name for name in ('result.json', 'run.json', 'metrics.jsonl'))
        result, meta = _read(result_path), _read(run_path)
        expected = {'preset': asdict(slot.preset), 'seed': slot.seed, 'formal': False, 'backend': 'nccl',
                    'world_size': 2, 'assets': self.identity['owt_manifest_sha256'], 'code': self.identity['trainer_sha256'],
                    'run_id': run.name, 'validation': 'official', 'budget_seconds': budget,
                    'valid_every_seconds': slot.every or None, 'diagnostic_every': 0}
        if any(meta.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Trainer identity differs from the scheduled config: {run_path}')
        cfg = directory / 'config.json'
        if _read(cfg) != expected['preset']:
            raise ValueError('Scheduled configuration changed')
        paths = [cfg, result_path, run_path, metrics_path]
        evidence = {'status': result['status'], 'timing_seconds': result['timing_seconds'],
                    'steps': result['steps'], 'tokens': result['tokens']}
        if result['status'] in {'incomplete_validation', 'incomplete_final_checkpoint'}:
            return evidence | {'evidence': self._evidence(directory, paths)}
        terminal = _terminal(result, budget)
        if terminal is None:
            raise ValueError('Reported completion lacks a timely official terminal point and checkpoint')
        for key in ('peak_allocated_bytes_by_rank', 'peak_reserved_bytes_by_rank'):
            values = result[key]
            if len(values) != 2 or any(type(v) is not int or v <= 0 for v in values):
                raise ValueError(f'Missing two-rank {key}')
            evidence[key] = values
        with metrics_path.open(encoding='utf-8') as f:
            events = [json.loads(line) for line in f]
        if self.strict:
            _check_strict_metrics(result, events, budget)
        train = [event for event in events if event['kind'] == 'train']
        if ([r['step'] for r in train] != list(range(1, result['steps'] + 1))
                or train[-1]['tokens'] != result['tokens'] or not all(_positive(r.get('step_seconds')) for r in train)
                or any(b < a for a, b in zip((r['tokens'] for r in train), (r['tokens'] for r in train[1:])))):
            raise ValueError('Missing or inconsistent committed-update metrics')
        if slot.steps and (len(train) != 6 or not all(_positive(result['timing_seconds'].get(k))
                                                      for k in ('last_validation', 'last_save'))):
            raise ValueError('Calibration requires one warmup, five timed updates, validation and checkpoint calibration')
        pointer = run / 'checkpoints' / 'current.json'
        manifest = _checkpoint(run, meta, expected.keys(), result['steps'], self.deadline)
        paths += [pointer, manifest]
        seconds = [r['step_seconds'] for r in (train[1:] if slot.steps else train[-5:])]
        return evidence | {'terminal': terminal, 'median_step_seconds': statistics.median(seconds),
                           'step_samples_seconds': seconds, 'checkpoint_manifest': manifest.relative_to(directory).as_posix(),
                           'timely_validation_count': len(_points(result, budget)),
                           'last8': _tail_score(result, budget) if slot.phase == 'xl_pair' else None,
                           'evidence': self._evidence(directory, paths)}

    def _storage_need(self, slot):
        from a3.matrix import estimate

        if not slot.preset and slot.probe != 'ddp_rescreen_xl':
            return 0
        p = slot.preset or _historical_xl()
        parameter_bytes = estimate(p)['fp32_master_bytes_per_rank']
        # Two unsharded rank shards each contain one copy of weights and two Adam moments.
        copies = 6 + {'tail_ema': 2, 'tail_lawa': 8}.get(p.average, 0) if slot.preset else 4
        return int(copies * parameter_bytes * 1.05) + (1 << 30)

    def _capacity(self, slot):
        return shutil.disk_usage(self.root).free >= self._storage_need(slot)

    def run_slot(self, slot, reserves, *, bound=None, future=0):
        bound = bound or self.deadline
        while True:
            attempts = self.state['attempts'].get(slot.key, [])
            if attempts:
                old = attempts[-1]
                if old['slot'] != asdict(slot):
                    raise ValueError(f'Queue selection changed on resume: {slot.key}')
                if not self._can_retry(slot, old, bound, future):
                    self._verified(old)
                    self._remove_verified_shards(old)
                    return old
            if self.remaining(bound) < slot.seconds:
                return self.skip(slot, 'skipped_budget')
            if self.strict and self.remaining() < slot.seconds + future:
                return self.skip(slot, 'skipped_budget')
            if not self._capacity(slot):
                return self.skip(slot, 'skipped_capacity')
            if self.remaining(bound) < slot.seconds:
                return self.skip(slot, 'skipped_budget')
            if _release(Path(__file__).resolve().parents[1])[1] != self.identity['release_sha256']:
                raise ValueError('Frozen source changed during the campaign')
            if attempts:
                self.state['retry'] = {'key': slot.key, 'reason': attempts[-1]['status'], 'seconds': slot.seconds}
            directory, record = self._attempt(slot)
            start = record['started_utc'], record['started_monotonic']
            end = bound.earlier(Deadline(start[0] + slot.seconds, start[1] + slot.seconds)).earlier(self.deadline)
            if slot.probe == 'cuda_acceptance':
                output = directory / 'cuda-tests.json'
                command = [sys.executable, str(Path(__file__).resolve()), '_cuda_acceptance', str(output), self.profile]
            elif slot.probe:
                output = directory / 'probe'
                cmd = ['gpu-preflight', '--run', str(output), '--probe', slot.probe]
                if slot.probe == 'ddp_rescreen_xl':
                    cmd += ['--data', str(self.data)]
                command = _torchrun(cmd)
            else:
                output = directory / 'train'
                config = directory / 'config.json'
                atomic_json(config, asdict(slot.preset))
                cmd = _train_command(slot, self.data, config, output, reserves)
                command = _torchrun(cmd)
            record.update(command=command, slot_deadline_utc=end.utc, reserves=reserves if slot.every else None)
            self.save(record)
            try:
                execution = self._process(directory, record['command'], end, start)
                record.update(returncode=execution['returncode'])
                if execution['status'] != 'exited':
                    record.update(status=execution['status'])
                elif execution['returncode'] != 0:
                    record.update(status=_failure(directory / 'stderr.log'))
                    if slot.probe == 'cuda_acceptance' and output.is_file():
                        record['evidence'] = self._evidence(directory, [output])
                    elif slot.probe in PROBES:
                        paths = [output / f'rank-{rank}.json' for rank in range(2)]
                        record['evidence'] = self._evidence(directory, [p for p in paths if p.is_file()])
                        if (slot.probe == 'ddp_rescreen_xl' and all(p.is_file() for p in paths)
                                and _baseline_oom(paths, [d['uuid'] for d in self.state['devices']])):
                            record.update(status='xl_baseline_oom', numeric_layouts=[])
                elif (self.remaining() <= 0 or execution['finished_utc'] > end.utc
                      or execution['finished_monotonic'] > end.monotonic):
                    record.update(status='timeout')
                else:
                    evidence = self._collect(slot, directory, output, slot.trainer_budget if slot.every else None)
                    accepted, accepted_mono = self.wall(), self.mono()
                    if accepted > self.deadline.utc or accepted_mono > self.deadline.monotonic:
                        record.update(status='timeout', reason='Evidence was not accepted before the hard deadline')
                    else:
                        record.update(evidence, accepted_utc=accepted, accepted_monotonic=accepted_mono)
            except TimeoutError as exc:
                record.update(status='timeout', reason=str(exc))
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                record.update(status='invalid_result', reason=str(exc))
            record['elapsed_seconds'] = max(self.wall() - start[0], self.mono() - start[1])
            record['ended_utc'] = self.wall()
            self.save(record)
            self._remove_verified_shards(record)
            if not self._can_retry(slot, record, bound, future):
                return record


def _locate_manifest(pointer):
    generation = _read(pointer)['generation']
    if not isinstance(generation, str) or not re.fullmatch(r'\d{12}-\d+', generation):
        raise ValueError('Invalid checkpoint generation')
    return pointer.parent / generation / 'manifest.json'


def _measured_reserves(grid):
    rows = [r['timing_seconds'] for _, r in grid if r['status'] == 'complete']
    if not rows:
        return {'validation': 180, 'save': 120}
    return {key: math.ceil(1.2 * max(row[f'last_{key}'] for row in rows)) for key in ('validation', 'save')}


def _compare(supervisor, *rows):
    from a3.matrix import compare_curves

    if any(row['status'] != 'complete' for row in rows):
        return None
    return compare_curves([supervisor.root / r['directory'] / 'train' for r in rows])


def _table(rows):
    out = {}
    for slot, record in rows:
        row = {'status': record['status'], 'directory': record['directory'],
               'seed': slot.seed, 'slot_seconds': slot.seconds, 'valid_every_seconds': slot.every or None}
        if 'steps' in record:
            row.update(steps=record['steps'], tokens=record['tokens'],
                       tokens_per_slot_second=record['tokens'] / slot.seconds, timing_seconds=record['timing_seconds'])
        if record['status'] == 'complete':
            row.update(terminal=record['terminal'], median_step_seconds=record['median_step_seconds'],
                       peak_reserved_bytes_by_rank=record['peak_reserved_bytes_by_rank'],
                       peak_allocated_bytes_by_rank=record['peak_allocated_bytes_by_rank'])
        out[slot.key] = row
    return out


def _d329_summary(supervisor, rows):
    controls = {}
    for slot, _ in rows:
        if slot.key in ('b0', 'cosine') or slot.key.startswith(('b0-', 'cosine-')):
            controls.setdefault(slot.every, []).append(slot.key)
    by_key = {s.key: r for s, r in rows}
    comparisons = {}
    for slot, record in rows:
        comparisons[slot.key] = {key: _compare(supervisor, by_key[key], record)
                                 for key in controls.get(slot.every, ()) if key != slot.key}
    return {'runs': _table(rows), 'same_cadence_baselines': comparisons}


def _campaign(supervisor):
    profile = supervisor.profile
    calibration = _phase_slots('calibration', profile)
    research = _phase_slots('d329', profile)
    future_lr = sum(s.seconds for s in _phase_slots('xl_lr', profile))
    future_combo = sum(s.seconds for s in _phase_slots('xl_combinations', profile))
    future_pair = sum(s.seconds for s in _phase_slots('xl_pair', profile))

    def run(slots, reserves, tail, bound=None):
        after = sum(s.seconds for s in slots) + tail
        rows = []
        for slot in slots:
            after -= slot.seconds
            row = supervisor.run_slot(slot, reserves, bound=bound, future=after)
            rows.append((slot, row))
            if supervisor.strict and row['status'] != 'complete':
                break
            if supervisor.strict and slot.phase == 'xl_pair' and row.get('last8') is None:
                break
        return rows

    def stopped(slot, record, *, reason=None):
        report['stop'] = {'slot': slot.key, 'status': record['status'],
                          'reason': reason or record.get('reason', record['status']),
                          'stderr': str(supervisor.root / record['directory'] / 'stderr.log')
                          if 'directory' in record and 'command' in record else None}
        return publish('stopped')

    def failed(rows):
        return supervisor.strict and rows and rows[-1][1]['status'] != 'complete'

    def publish(status):
        report['status'] = status
        report['state'] = str(supervisor.state_path)
        report['deadline_utc'] = supervisor.deadline.utc
        summary = supervisor.root / 'summary.json'
        atomic_json(summary, report)
        supervisor.state['summary_sha256'] = sha256(summary)
        supervisor.state['status'] = status
        supervisor.save()
        return status

    later = future_lr + future_combo + future_pair + sum(s.seconds for s in research)
    report = {'calibration': {}, 'd329': None, 'xl_lr': None, 'xl_combinations': None, 'xl_pair': None}
    report.update(profile=profile, formal=False)
    for i, slot in enumerate(calibration[:len(GATES)]):
        record = supervisor.run_slot(slot, {}, bound=supervisor.cal_deadline,
                                     future=later + sum(s.seconds for s in calibration[i + 1:]))
        report['calibration'][slot.key] = {'status': record['status'], 'directory': record['directory']}
        if supervisor.strict and record['status'] != 'passed':
            return stopped(slot, record)
        if slot.probe == 'ddp_rescreen_xl' and record['status'] == 'xl_baseline_oom':
            break
        if record['status'] != 'passed':
            # A timeout, invalid evidence or failed probe cannot authorize any research runs.
            return publish('validation_gate_failed')
    numeric = {tuple(row) for row in record['numeric_layouts']}
    grid = []
    system_slots = calibration[len(GATES):] if numeric else []
    for i, slot in enumerate(system_slots, len(GATES)):
        if supervisor.strict and _layout(slot.preset) not in numeric:
            grid.append((slot, supervisor.skip(slot, 'probe_capacity_oom')))
            continue
        row = supervisor.run_slot(slot, {}, bound=supervisor.cal_deadline,
                                  future=later + sum(s.seconds for s in calibration[i + 1:]))
        grid.append((slot, row))
        if supervisor.strict and row['status'] != 'complete':
            report['calibration']['grid'] = _table(grid)
            return stopped(slot, row)
        if row['status'] not in {'complete', 'oom'}:
            report['calibration']['grid'] = _table(grid)
            missing = {'timeout', 'skipped_budget', 'skipped_capacity', 'incomplete_validation', 'incomplete_final_checkpoint'}
            return publish('incomplete_calibration' if row['status'] in missing else 'validation_gate_failed')
    device_bytes = [d['bytes'] for d in supervisor.state['devices']]
    winner = _grid_winner(grid, numeric, device_bytes)
    reserves = _measured_reserves(grid)
    report['calibration'].update(grid=_table(grid), selected=winner.key if winner else None, seconds_reserved=reserves)
    if supervisor.strict:
        if winner is None:
            return stopped(calibration[-1], {'status': 'no_eligible_system_layout'})
        _, first = next((slot, row) for slot, row in grid if row['status'] == 'complete')
        timing = first['timing_seconds']
        needed = timing['cold_start'] + max(first['step_samples_seconds']) + sum(reserves.values())
        if needed >= min(s.trainer_budget for s in research):
            return stopped(research[0], {'status': 'insufficient_slot_budget'},
                           reason=f'Estimated cold start, update, validation and save: {needed:.1f}s')

    screens = run(research, reserves, future_lr + future_combo + future_pair)
    report['d329'] = _d329_summary(supervisor, screens)
    if failed(screens):
        return stopped(*screens[-1])
    if winner is None:
        report['xl_lr'] = {'status': 'no_eligible_system_layout'}
        return publish('incomplete')
    lrs = run(_phase_slots('xl_lr', profile, winner.preset), reserves, future_combo + future_pair)
    ordered = _ordered(lrs)
    report['xl_lr'] = {'runs': _table(lrs), 'ordered': [s.key for s, _ in ordered]}
    if failed(lrs):
        return stopped(*lrs[-1])
    if not ordered:
        return publish('incomplete')
    base, baseline = ordered[0]
    report['xl_lr'].update(winner=base.key, right_censored=base.preset.lr == PEAK_LRS[-1],
                           common_curves={s.key: _compare(supervisor, baseline, row) for s, row in lrs if s != base})
    combinations = run(_phase_slots('xl_combinations', profile, base.preset), reserves, future_pair)
    report['xl_combinations'] = {'runs': _table(combinations), 'baseline': base.key, 'paired': {
        s.key: {'curves': _compare(supervisor, baseline, row), 'beats_terminal': row['terminal']['loss'] <
                baseline['terminal']['loss'] if row['status'] == 'complete' else None} for s, row in combinations}}
    if failed(combinations):
        return stopped(*combinations[-1])
    challenger = _challenger(lrs, combinations)
    if challenger is None:
        report['xl_pair'] = {'status': 'no_distinct_eligible_challenger'}
        return publish('incomplete')
    pair = _phase_slots('xl_pair', profile, challenger.preset)
    pending = [s for s in pair if s.key not in supervisor.state['attempts']]
    if sum(s.seconds for s in pending) > supervisor.remaining():
        blocked = 'skipped_budget'
    elif sum(supervisor._storage_need(s) for s in pending) > shutil.disk_usage(supervisor.root).free:
        blocked = 'skipped_capacity'
    else:
        blocked = None
    if blocked:
        slots = pending[:1] if supervisor.strict else pair
        finals = [(s, supervisor.skip(s, blocked)) for s in slots]
        if supervisor.strict:
            report['xl_pair'] = {'challenger_source': challenger.key, 'runs': _table(finals), 'status': 'insufficient'}
            return stopped(*finals[-1])
    else:
        finals = run(pair, reserves, 0)
    report['xl_pair'] = {'challenger_source': challenger.key, 'runs': _table(finals), 'status': 'insufficient'}
    if failed(finals):
        return stopped(*finals[-1])
    if len(finals) != len(pair):
        report['xl_pair']['reason'] = 'fewer_than_eight_distinct_timely_validation_steps'
        return publish('incomplete')
    metrics = {s.key: r.get('last8') for s, r in finals}
    report['xl_pair'].update(last8=metrics, common_curves=_compare(supervisor, *(r for _, r in finals)))
    if all(row['status'] == 'complete' and metrics[s.key] is not None for s, row in finals):
        first, second = (metrics[s.key] for s, _ in finals)
        report['xl_pair'].update(status='ranked', winner='tie' if first == second else pair[int(second < first)].key)
    return publish('complete' if report['xl_pair']['status'] == 'ranked' else 'incomplete')


def _triton_cache(root):
    configured = os.environ.get('TRITON_CACHE_DIR')
    path = Path(configured).resolve() if configured else root / 'triton-cache'
    # Triton dlopens a host-side CUDA helper from here; writable is not enough.
    parent = next(p for p in (path, *path.parents) if p.exists())
    if (not parent.is_dir() or os.statvfs(parent).f_flag & os.ST_NOEXEC
            or not os.access(parent, os.W_OK | os.X_OK)):
        raise ValueError(f'Triton cache requires a writable, executable mount: {path}; set TRITON_CACHE_DIR')
    return path


def execute(root, data, profile='12h'):
    if sys.platform != 'linux':
        raise ValueError('DDP supervision requires Linux process sessions and /proc')
    raw = [x.strip() for x in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if x.strip()]
    assigned = {k: os.environ[k] for k in SCHEDULERS if os.environ.get(k)}
    if len(raw) != 2 or len(set(raw)) != 2 or '-1' in raw or not (
        any(k in assigned for k in SCHEDULERS[:-1]) or assigned.get('A3_ALLOCATED_GPUS') == '1'
    ):
        raise ValueError('Inherit a confirmed allocation with exactly two distinct visible GPUs')
    if any(k in os.environ for k in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE')):
        raise ValueError('Launch the supervisor directly; it owns its torchrun children')
    from a3.train.checkpoint import code_identity

    package = Path(__file__).resolve().parents[1]
    import a3

    if Path(a3.__file__).resolve().parent != package:
        raise ValueError('PYTHONPATH must load a3 from the same release as this supervisor')
    data, assets = _owt(data)
    sources, release_sha = _release(package)
    identity = {'root': str(root), 'owt': str(data), 'owt_manifest_sha256': assets,
                'package': str(package), 'release_sha256': release_sha, 'trainer_sha256': code_identity(),
                'python': str(Path(sys.executable).resolve()), 'node': socket.gethostname(), 'boot': _boot_id(),
                'visible': raw, 'allocation': assigned}
    root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        env_lock = _device_lock_path('visible:' + ','.join(sorted(raw)))
        supervisor_fd = locks.enter_context(_lock(root / '.supervisor.lock'))
        allocation_fd = locks.enter_context(_lock(env_lock))
        cache = _triton_cache(root)
        if cache != root / 'triton-cache':
            identity['triton_cache_dir'] = str(cache)
        supervisor = Supervisor(root, data, identity, profile=profile)
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        supervisor.lock_fds.extend((supervisor_fd, allocation_fd))
        existing = supervisor.state['devices']
        if existing:
            for d in sorted(existing, key=lambda d: d['uuid']):
                supervisor.lock_fds.append(locks.enter_context(_lock(_device_lock_path(d['uuid']))))
        supervisor.recover()
        if supervisor.state['status'] != 'running':
            if sha256(root / 'summary.json') != supervisor.state['summary_sha256']:
                raise ValueError('Published campaign summary changed')
            for attempts in supervisor.state['attempts'].values():
                supervisor._verified(attempts[-1])
            return supervisor.state['status']
        atomic_json(root / 'release.json', {'identity': supervisor.identity, 'source_sha256': sources})
        if supervisor.remaining() > KILL_SECONDS and (existing or supervisor.remaining(supervisor.cal_deadline) > KILL_SECONDS):
            uuids = supervisor.inventory()
            if not existing:
                for uid in sorted(uuids):
                    supervisor.lock_fds.append(locks.enter_context(_lock(_device_lock_path(uid))))
        return _campaign(supervisor)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == '_guard':
        return _guard(argv[1:])
    if argv and argv[0] == '_cuda_acceptance':
        os.environ.pop('PYTEST_ADDOPTS', None)
        profile = argv[2] if len(argv) > 2 else '12h'
        os.environ.update(A3_GPU_TESTS='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        if profile != STRICT_PROFILE:
            os.environ['A3_TEST_CUDA_IPC'] = '1'
        return _cuda_acceptance(Path(argv[1]), profile)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--profile', choices=PROFILES, default='12h')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preview', action='store_true')
    mode.add_argument('--execute', action='store_true')
    opts = parser.parse_args(argv)
    if opts.preview:
        print(json.dumps(preview(opts.profile), indent=2))
        return 0
    root = opts.root.resolve()
    status = execute(root, opts.data, opts.profile)
    print(json.dumps({'status': status, 'root': str(root), 'summary': str(root / 'summary.json')}))
    return 0 if status == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
