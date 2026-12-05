"""Run and resume one private, serial TP/PP campaign on an assigned GPU pair."""

import argparse
import csv
import errno
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from a3.assets import NPZ_FILES, PDF_NAME, atomic_json, sha256
from a3.parallel.campaign import _bench_protocol, _check_accuracy, _read_report

TASKS = ('tp', 'pp')
FLOATS = ('tf32x3', 'fp16_compensated', 'fp16_acc32', 'tf32x3_ieee_dw')
INTEGERS = ('int8_slicing3', 'int8_slicing4', 'fp16_acc32:int8_slicing4:ozaki2_16')
STAGES = {
    'preflight': (30, 30), 'tp-baseline': (30, 60), 'pp-baseline': (60, 120),
    'tp-float': (90, 210), 'tp-comm': (90, 300), 'pp-float': (120, 420),
    'pp-schedule': (120, 540), 'tp-integer': (30, 570), 'pp-integer': (30, 600),
    'retest': (90, 690), 'final': (120, 720),
}
HOURS_SECONDS = 43_200
FINAL_RESERVE = 1_800
CLEANUP_SECONDS = 8
TERMINAL = {'passed', 'preflight_failed', 'unaccepted', 'deadline_exceeded', 'error'}
GPU_NAME = 'A100-SXM4-80GB'
SCHEDULERS = ('SLURM_JOB_ID', 'PBS_JOBID', 'LSB_JOBID')
MARKER = 'A3_TPPP_JOB_ID'
# The child cannot start work until its group and token have been durably recorded.
START_GATE = (
    'import os,sys; fd=int(sys.argv[1]); start=os.read(fd,1); os.close(fd); '
    'start == b"1" and os.execvpe(sys.argv[2],sys.argv[2:],os.environ)'
)


@dataclass(frozen=True)
class Settings:
    policy: str = 'ieee'
    pp_policy: str = 'ieee'
    row_chunks: int = 1
    overlap: bool = False
    row_overlap: bool = False
    pp_schedule: str = '1f1b'

    def key(self, task):
        if task == 'pp':
            return f'pp-{self.pp_policy.replace(":", "-")}-{self.pp_schedule}'
        return f'tp-{self.policy.replace(":", "-")}-c{self.row_chunks}-b{int(self.overlap)}-f{int(self.row_overlap)}'

    def manifest_settings(self):
        return {'FROZEN_' + key.upper(): value for key, value in asdict(self).items()} | {
            'FROZEN_ROW_BACKEND': 'nccl', 'FROZEN_GELU_EPILOGUE': False,
            'FROZEN_DGELU_LAYOUT': False, 'FROZEN_GRAPH': False,
            'FROZEN_PP_DW_GROUP': 1, 'FROZEN_PP_DW_ORDERED': False,
            'FROZEN_TP_PACK_QKV': False, 'FROZEN_TP_SUM_FFN_BACKWARD': False,
        }


BASELINE = Settings()


def _json(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def _lines(path):
    return path.read_text(encoding='utf-8', errors='replace').splitlines()


def _log_tail(path):
    with path.open('rb') as f:
        f.seek(max(0, f.seek(0, os.SEEK_END) - 16_384))
        return f.read().decode('utf-8', errors='replace')


def _failure(text):
    text = text.casefold()
    for status, pattern in (
        ('oom', r'out of memory|cuda_error_out_of_memory|cublas_status_alloc_failed'),
        ('nonfinite', r'non.?finite|\bnan\b|\binf tensor'),
        ('nccl_error', r'nccl\w*\s*(?:error|timed out)|watchdog.*collective|distbackenderror'),
        ('compile_error', r'compilationerror|compileerror|ptxas.*(?:error|failed)|invalid ptx|unsupported toolchain'),
        ('storage_error', r'no space left|disk quota exceeded'),
    ):
        if re.search(pattern, text):
            return status
    return None


@contextmanager
def _lock(path):
    import fcntl

    with path.open('a+b') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise RuntimeError(f'another supervisor owns {path}') from exc
            raise
        yield


def _owns_group(pgid, token):
    """Confirm a live member before signaling a recovered process-group ID."""
    marker = f'{MARKER}={token}'.encode()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        pid = int(proc.name)
        try:
            if os.getpgid(pid) != pgid or os.getsid(pid) != pgid:
                continue
            if marker in (proc / 'environ').read_bytes().split(b'\0'):
                return True
        except (ProcessLookupError, FileNotFoundError, PermissionError):
            continue
    return False


def _stop_group(pgid, token, *, until, process=None):
    def send(sig):
        # An unreaped child is still ours, even if /proc reports it as a zombie.
        if (process is not None and process.returncode is None) or _owns_group(pgid, token):
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                pass

    send(signal.SIGTERM)
    graceful = min(until - 1, time.monotonic() + CLEANUP_SECONDS - 2)
    while time.monotonic() < graceful:
        if process is not None:
            process.poll()
        if not _owns_group(pgid, token):
            break
        time.sleep(.1)
    send(signal.SIGKILL)
    if process is not None and process.returncode is None:
        # Reap the session leader; descendants share the signaled group.
        process.wait(timeout=max(0., until - time.monotonic()))
    while time.monotonic() < until and _owns_group(pgid, token):
        time.sleep(.05)
    if _owns_group(pgid, token):
        raise RuntimeError(f'owned process group {pgid} did not exit')


def _asset_identity(data):
    return {task: _file_identity(data / name) for task, (name, _, _) in NPZ_FILES.items()}


def _file_identity(path):
    st = path.stat()
    return {'path': str(path.resolve()), 'device': st.st_dev, 'inode': st.st_ino,
            'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}


def _retry_t0(path, data, options, now):
    previous = _json(path)
    t0 = previous.get('t0')
    if (previous.get('status') != 'preflight_failed' or previous.get('active') is not None
            or previous.get('candidates') or type(t0) not in (int, float) or not 0 < t0 <= now
            or previous.get('deadline') != t0 + HOURS_SECONDS
            or any(previous.get('options', {}).get(k) != options[k] for k in ('gpu_indices', 'pinned_uuids'))
            or previous.get('input_identity') != _asset_identity(data)):
        raise ValueError('retry requires a failed preflight on the same pinned pair and verified input files')
    return t0


def _gpu_rows(lines):
    rows = {}
    for fields in csv.reader(lines, skipinitialspace=True):
        if not fields:
            continue
        index, gpu_uuid, bus, name, total, used = (field.strip() for field in fields)
        rows[int(index)] = {'index': int(index), 'uuid': gpu_uuid, 'pci_bus_id': bus, 'name': name,
                            'memory_total_mib': int(total), 'memory_used_mib': int(used)}
    return rows


def _check_visible(rows, expected, env):
    if not any(env.get(key) for key in SCHEDULERS):
        if env.get('A3_ALLOCATED_GPUS') != '1':
            raise ValueError('confirm assignment of the selected physical GPUs with A3_ALLOCATED_GPUS=1')
        return ','.join(expected), list(expected)
    visible = env.get('CUDA_VISIBLE_DEVICES', '')
    selectors = [part.strip() for part in visible.split(',')]
    if len(selectors) != 2 or not all(selectors):
        raise ValueError('scheduler CUDA_VISIBLE_DEVICES must contain exactly two selectors')
    devices = sorted(rows.values(), key=lambda gpu: gpu['pci_bus_id'])
    ordered = []
    for selector in selectors:
        if selector.startswith('GPU-'):
            matches = [gpu['uuid'] for gpu in devices if gpu['uuid'].startswith(selector)]
            if len(matches) != 1:
                raise ValueError(f'ambiguous scheduler UUID: {selector}')
            ordered.append(matches[0])
        elif (env.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID' and selector.isdecimal()
              and int(selector) < len(devices)):
            ordered.append(devices[int(selector)]['uuid'])
        else:
            raise ValueError('cannot safely map scheduler device selectors; use UUIDs or PCI_BUS_ID order')
    if set(ordered) != set(expected):
        raise ValueError(f'scheduler mapping {ordered} does not match the assigned pair {expected}')
    return visible, ordered


COURSE_ROOTS = (Path('/data/3-parallel-data'), Path('/mnt/mnt/zjdx/data/3-parallel-data'))
COURSE_SUBMISSION = Path('/mnt/mnt/zjdx/data/hw3')
MATERIAL_DIRS = {'course', 'course_material', 'course_materials', '3-parallel-data', 'parallel',
                 'tppp', 'grader', 'grading', 'scorer', 'evaluation', 'eval', 'templates', 'benchmark',
                 'benchmarks', 'hw3', 'assignment3', 'assignment3-distributed', 'starter', 'scripts'}
MATERIAL = re.compile(r'(^base\.py$|template|grader|scor|benchmark|tppp|readme|^assignment.?3)', re.I)
EVIDENCE = re.compile(r'allclose|assert_close|isclose|[ar]tol|argparse|add_argument|__main__|'
                      r'perf_counter|cuda\.Event|time\.time|synchronize|TPPP_RESULT_PATH|'
                      r'tensor_parallelism_main|pipeline_parallelism_main|precision.coefficient', re.I)


def _inventory(roots, package):
    """Hash source candidates and capture protocol evidence without executing course files."""
    evidence = []
    scans = []
    seen = set()
    for root in dict.fromkeys(Path(p) for p in roots):
        scan = {'root': str(root), 'errors': [], 'files': []}
        scans.append(scan)
        if not root.is_dir():
            scan['status'] = 'missing_or_inaccessible'
            continue
        scan['status'] = 'scanned'
        for parent, dirs, files in os.walk(root, onerror=lambda e: scan['errors'].append(str(e))):
            parent = Path(parent)
            depth = len(parent.relative_to(root).parts)
            dirs[:] = sorted(d for d in dirs if depth < 3 and d.casefold() in MATERIAL_DIRS)
            for name in sorted(files):
                path = parent / name
                ext = path.suffix.casefold()
                if not MATERIAL.search(name) or ext not in {'.py', '.sh', '.md', '.txt', '.json', '.yaml',
                                                             '.yml', '.pdf', '.zip', '.toml', '.ipynb'}:
                    continue
                scan['files'].append(str(path))
                try:
                    resolved = path.resolve(strict=True)
                    if resolved in seen or not resolved.is_file():
                        continue
                    seen.add(resolved)
                    rec = {'path': str(path), 'resolved': str(resolved), 'sha256': sha256(resolved),
                           'bytes': resolved.stat().st_size,
                           'provenance': 'local_package' if resolved.is_relative_to(package) else 'course_material_candidate'}
                    if ext not in {'.pdf', '.zip'} and rec['bytes'] <= 2_000_000:
                        rec['protocol_lines'] = [
                            {'line': i, 'text': line.strip()[:500]} for i, line in enumerate(_lines(resolved), 1)
                            if EVIDENCE.search(line)
                        ][:100]
                    evidence.append(rec)
                except OSError as exc:
                    scan['errors'].append(f'{path}: {exc}')
    scorer_candidates = [rec['path'] for rec in evidence
                         if rec['provenance'] == 'course_material_candidate'
                         and re.search(r'grader|grading|scor|benchmark', Path(rec['path']).name, re.I)]
    return {
        'status': 'unverified_interface' if scorer_candidates else 'not_found_in_scanned_roots',
        'scorer_candidates': scorer_candidates, 'search': scans, 'files': evidence,
        'base_model_candidates': [rec['path'] for rec in evidence if Path(rec['path']).name == 'base.py'],
        'template_candidates': [rec['path'] for rec in evidence if 'template' in Path(rec['path']).name.casefold()],
        'grader_invoked': False, 'official_coefficient': None, 'official_timing_boundary': None,
        'pdf_scoring_bands': [[1e-3, 1], [1e-2, .7], [1e-1, .4], [None, .1]],
        'protocol': 'campaign proxy; no confirmed course grader command, tolerance algorithm, or timer',
        'proxy': {'atol': 1e-3, 'rtol': 1e-3, 'require_all_tensors': True},
        'diagnostic': {'atol': 1e-3, 'rtol': 1e-5},
    }


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _peak(value):
    return (isinstance(value, dict) and all(_positive(value.get(key)) for key in ('allocated', 'reserved'))
            and value['allocated'] <= value['reserved'])


def _valid_timing(timing, repeats):
    if type(repeats) is not int or repeats < 1:
        return False
    if not isinstance(timing, dict):
        return False
    ranks = timing.get('per_rank')
    if not isinstance(ranks, list) or len(ranks) != 2:
        return False
    for rank in ranks:
        if not isinstance(rank, dict):
            return False
        times, peaks = rank.get('seconds'), rank.get('cuda_peak_bytes')
        warmup = rank.get('checked_warmup_peak_bytes')
        if (not isinstance(times, list) or len(times) != repeats or not all(map(_positive, times))
                or not isinstance(peaks, list) or len(peaks) != repeats or not all(map(_peak, peaks))
                or not _positive(rank.get('checked_warmup_seconds'))
                or not isinstance(warmup, list) or len(warmup) != 1 or not _peak(warmup[0])):
            return False
    slowest = list(map(max, zip(*(rank['seconds'] for rank in ranks), strict=True)))
    return (timing.get('max_rank_seconds') == slowest
            and timing.get('median_seconds') == statistics.median(slowest)
            and timing.get('stdev_seconds') == statistics.pstdev(slowest))


def _campaign_result(report, *, returncode, timed_out, task, phase, digest, settings, repeats, stderr,
                     sweep=False, accuracy_evidence=None):
    failure = _failure(stderr + '\n' + str(report.get('reason', report.get('error', ''))))
    if timed_out:
        return 'timeout', failure or 'phase/slot deadline expired'
    identity = tuple(report.get(k) for k in ('task', 'phase', 'submission_sha256', 'data_sha256', 'backend', 'shapes'))
    if identity == (task, phase, digest, NPZ_FILES[task][2], 'nccl', 'official'):
        status = report.get('status')
        if status == 'accuracy_failed' and phase == 'accuracy':
            accuracy = report.get('accuracy')
            invalid = isinstance(accuracy, dict) and any(
                m.get('nonfinite') or m.get('reference_nonfinite') for case in accuracy.values() if isinstance(case, dict)
                for m in case.values() if isinstance(m, dict))
            return 'accuracy_failed', failure or ('nonfinite' if invalid else None) or (
                'official proxy failed' if report.get('official_passed') is not True else report.get('stress_gate'))
        if status == 'passed' and returncode == 0:
            actual = report.get('frozen_settings') or {}
            if not isinstance(actual, dict) or any(actual.get(key.removeprefix('FROZEN_').lower()) != value
                    for key, value in settings.manifest_settings().items()):
                return 'error', 'campaign frozen settings differ from the export'
            if phase == 'accuracy':
                try:
                    _check_accuracy(report, sweep=sweep)
                except (OSError, ValueError) as exc:
                    return 'error', str(exc)
                return 'passed', None
            if accuracy_evidence is None or report.get('accuracy_report') != accuracy_evidence:
                return 'error', 'bench did not bind its qualified accuracy report'
            if (report.get('repeats') == repeats and _valid_timing(report.get('timing'), repeats)
                    and all(report.get(key) == value for key, value in _bench_protocol(task, 'official').items())):
                return 'passed', None
            return 'error', 'bench report lacks the aligned protocol or a complete two-rank sample set'
        if status in {'oom', 'nonfinite', 'nccl_error', 'compile_error', 'storage_error'}:
            return status, failure or report.get('reason')
    return failure or 'error', report.get('reason') or f'no qualifying {task} {phase} report (exit {returncode})'


def _campaign_key(stage, candidate, kind, variant='standard', label=None):
    return '/'.join(filter(None, (stage, candidate, kind, variant, label)))


def _fitting_prefix(costs, available):
    total = 0.
    for i, cost in enumerate(costs):
        if total + cost >= available:
            return i, total
        total += cost
    return len(costs), total


def _paired_retests(a, b):
    other = {sample['pair_id']: sample for sample in b['retest_attempts'] if sample['status'] == 'passed'}
    for left in a['retest_attempts']:
        right = other.get(left['pair_id'])
        if (left['status'] == 'passed' and right is not None and left['pair_id'] is not None
                and {left['position'], right['position']} == {'left', 'right'}
                and len(left['seconds']) == len(right['seconds']) == 1):
            yield left['pair_id'], left['position'], left['seconds'][0] - right['seconds'][0]


def _estimate(record, repeats):
    if repeats == 0:
        return record['elapsed_seconds'] * 1.25
    timing = record['timing']
    max_sample = max(timing['max_rank_seconds'])
    checked = max(rank['checked_warmup_seconds'] for rank in timing['per_rank'])
    overhead = max(0., record['elapsed_seconds'] - sum(timing['max_rank_seconds']) - checked)
    return (overhead + max(checked, max_sample) + repeats * max_sample) * 1.15


def _source_hashes(package):
    files = sorted(p for p in (package / 'parallel').iterdir() if p.suffix in ('.py', '.cu'))
    files.extend(package / name for name in ('__main__.py', 'assets.py', 'export.py', 'gpu_ready.py',
                                            'tests/reference_models.py', 'scripts/tppp_12h.py'))
    return {str(path.relative_to(package)): sha256(path) for path in files}


def _clean_job(directory, keep=None):
    shutil.rmtree(directory / 'tmp', ignore_errors=True)
    campaign = directory / 'campaign'
    for pattern in ('official-*', 'stress-*'):
        for path in campaign.glob(pattern):
            if path == keep:
                continue
            if path.is_dir():
                shutil.rmtree(path)
            elif path.suffix == '.npz':
                path.unlink()


class Supervisor:
    def __init__(self, data, root, package, pinned, course, *, gpu_indices=(4, 5), retry_preflight=None,
                 wall=time.time):
        self.data, self.root, self.package = data, root, package
        self.state_path = root / 'state.json'
        self.wall = wall
        self.env = os.environ.copy()
        self.env.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TORCH_NCCL_ASYNC_ERROR_HANDLING='1',
                        PYTHONUNBUFFERED='1', TRITON_CACHE_DIR=str(root / 'triton-cache'))
        self.env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(package.parent), self.env.get('PYTHONPATH'))))
        self.inputs = root / 'inputs'
        self.course = (data, *course, *COURSE_ROOTS, *(p.parent for p in COURSE_ROOTS), COURSE_SUBMISSION, package)
        self.gpu_indices = tuple(gpu_indices)
        self.options = {'data': str(data), 'package': str(package), 'pinned_uuids': list(pinned),
                        'course_material': list(map(str, course)), 'gpu_indices': list(self.gpu_indices)}
        if retry_preflight is not None:
            self.options['retry_preflight'] = str(retry_preflight)
        self.pinned = tuple(pinned)
        if self.state_path.exists():
            self.state = _json(self.state_path)
            if self.state.get('schema') != 2:
                raise ValueError('prior campaign state uses a retired accuracy and timing evidence protocol; choose a new run')
            if self.state['options'] != self.options:
                raise ValueError('resume requires the original data, package and GPU/course options')
        else:
            # A repaired source snapshot uses a fresh directory and the original clock.
            t0 = (self.wall() if retry_preflight is None else _retry_t0(retry_preflight, data, self.options, self.wall()))
            cache = root / 'triton-cache'
            self.state = {'schema': 2, 'status': 'running', 't0': t0, 'deadline': t0 + HOURS_SECONDS,
                          'options': self.options, 'jobs': {}, 'stages': {}, 'candidates': {},
                          'decisions': {}, 'active': None, 'supervisors': [],
                          'initial_triton_cache': 'absent' if not cache.is_dir() else (
                              'nonempty' if next(cache.iterdir(), None) is not None else 'empty')}
            self.save()
        self.cutoff = time.monotonic() + max(0., self.state['deadline'] - self.wall())

    def save(self):
        atomic_json(self.state_path, self.state)

    def rel(self, path):
        return str(path.relative_to(self.root))

    def records(self):
        for attempts in self.state['jobs'].values():
            yield from attempts

    def result(self, key):
        attempts = self.state['jobs'].get(key)
        if attempts and attempts[-1]['status'] not in {'running', 'interrupted'}:
            return attempts[-1]
        return None

    def recover(self):
        active = self.state['active']
        if active is not None and active['boot_id'] == _boot_id():
            _stop_group(active['pgid'], active['token'], until=time.monotonic() + CLEANUP_SECONDS)
        for attempts in self.state['jobs'].values():
            record = attempts[-1]
            if record['status'] == 'running' or active is not None and record['key'] == active['key']:
                _clean_job(self.root / record['directory'])
                record.update(status='interrupted', ended_at=self.wall(),
                              reason='supervisor stopped before accepting a result')
        self.state['active'] = None
        self.save()

    def skip(self, key, stage, reason, *, task=None, kind=None, candidate=None, estimate=None, deadline=None,
             pair_id=None, position=None, purpose=None):
        if (old := self.result(key)) is not None:
            return old
        now = self.wall()
        record = {'key': key, 'stage': stage, 'status': 'budget_skipped', 'reason': reason,
                  'started_at': now, 'ended_at': now, 'task': task, 'kind': kind, 'candidate': candidate,
                  'estimated_seconds': estimate, 'slot_deadline': deadline}
        if purpose is not None:
            record['purpose'] = purpose
        if pair_id is not None:
            record.update(pair_id=pair_id, position=position)
        self.state['jobs'].setdefault(key, []).append(record)
        self.save()
        return record

    def run_job(self, key, stage, args, deadline, *, validate=None, task=None, kind=None, candidate=None,
                estimate=0., pair_id=None, position=None, purpose=None):
        if (old := self.result(key)) is not None:
            return old
        deadline = min(deadline, self.state['deadline'])
        t0 = self.wall()
        if min(deadline - t0, self.cutoff - time.monotonic()) <= estimate + CLEANUP_SECONDS:
            return self.skip(key, stage, 'estimated work and cleanup exceed slot', task=task, kind=kind,
                             candidate=candidate, estimate=estimate, deadline=deadline, pair_id=pair_id, position=position,
                             purpose=purpose)
        attempts = self.state['jobs'].setdefault(key, [])
        directory = self.root / 'jobs' / key / f'{len(attempts) + 1:02d}'
        # A crash before state commit can leave an unused attempt directory.
        while directory.exists():
            directory = directory.with_name(f'{int(directory.name) + 1:02d}')
        directory.mkdir(parents=True)
        scratch = directory / 'tmp'
        scratch.mkdir()
        args = [str(s).replace('{job}', str(directory)) for s in args]
        record = {'key': key, 'stage': stage, 'task': task, 'kind': kind, 'candidate': candidate,
                  'status': 'running', 'started_at': t0, 'slot_deadline': deadline, 'estimated_seconds': estimate,
                  'directory': self.rel(directory), 'command': args}
        if purpose is not None:
            record['purpose'] = purpose
        if pair_id is not None:
            record.update(pair_id=pair_id, position=position)
        attempts.append(record)
        self.save()
        token = uuid.uuid4().hex
        env = self.env | {MARKER: token, 'TMPDIR': str(scratch), 'TMP': str(scratch), 'TEMP': str(scratch)}
        group = None
        timed_out = False
        start = time.monotonic()
        cutoff = min(self.cutoff, start + max(0., deadline - self.wall()))
        try:
            rd, wr = os.pipe()
            try:
                with (directory / 'stdout.log').open('wb') as out, (directory / 'stderr.log').open('wb') as err:
                    group = subprocess.Popen([sys.executable, '-c', START_GATE, str(rd), *args], env=env,
                                             cwd=self.package.parent, start_new_session=True, pass_fds=(rd,),
                                             stdout=out, stderr=err)
                self.state['active'] = {'key': key, 'pgid': group.pid, 'token': token, 'boot_id': _boot_id()}
                self.save()
                os.write(wr, b'1')
            finally:
                os.close(rd)
                os.close(wr)
            try:
                group.wait(timeout=max(0., cutoff - CLEANUP_SECONDS - time.monotonic()))
            except subprocess.TimeoutExpired:
                timed_out = True
            if timed_out or _owns_group(group.pid, token):
                _stop_group(group.pid, token, until=cutoff, process=group)
            elapsed = time.monotonic() - start
            if validate:
                record.update(validate(directory, group.returncode, timed_out))
            else:
                reason = _failure(_log_tail(directory / 'stderr.log'))
                status = 'timeout' if timed_out else 'passed' if group.returncode == 0 else reason or 'error'
                record.update(status=status, reason=reason or (None if status == 'passed' else f'exit {group.returncode}'))
            ended_at = self.wall()
            if record['status'] == 'passed':
                if ended_at <= deadline and time.monotonic() <= cutoff:
                    record['accepted_at'] = ended_at
                else:
                    record.update(status='timeout', reason='validation completed after the deadline')
                    record.pop('output', None)
                    record.pop('output_sha256', None)
                    record.pop('timing', None)
            record.update(returncode=group.returncode, elapsed_seconds=elapsed, ended_at=ended_at)
        except (OSError, ValueError) as exc:
            if group is not None:
                _stop_group(group.pid, token, until=min(cutoff, time.monotonic() + CLEANUP_SECONDS), process=group)
            record.update(status='error', reason=str(exc), ended_at=self.wall())
        except BaseException:
            if group is not None:
                _stop_group(group.pid, token, until=min(cutoff, time.monotonic() + CLEANUP_SECONDS), process=group)
            record.update(status='interrupted', ended_at=self.wall())
            raise
        finally:
            # Keep active ownership on disk if cleanup could not be proven.
            if group is None or not _owns_group(group.pid, token):
                self.state['active'] = None
                keep = self.root / record['output'] if record.get('output') else None
                _clean_job(directory, keep)
            self.save()
        return record

    @contextmanager
    def stage(self, name):
        minutes, offset = STAGES[name]
        stages = self.state['stages']
        if name not in stages:
            now = self.wall()
            cap = self.state['t0'] + offset * 60
            end = min(cap, now + minutes * 60)
            if name == 'retest':
                end = self.state['deadline'] - FINAL_RESERVE
            stages[name] = {'planned_minutes': minutes, 'started_at': now, 'deadline': end, 'status': 'running'}
            self.save()
        stage = stages[name]
        yield stage['deadline'], stage['status'] == 'complete'
        if stage['status'] != 'complete':
            stage.update(ended_at=self.wall(), status='complete')
            self.save()

    def decision(self, key, decide):
        decisions = self.state['decisions']
        if key not in decisions:
            decisions[key] = decide()
            self.save()
        return decisions[key]

    def _plain(self, key, args, end, **kwargs):
        record = self.run_job('preflight/' + key, 'preflight', args, end, **kwargs)
        if record['status'] != 'passed':
            raise ValueError(f"preflight/{key}: {record['status']}: {record.get('reason')}")
        return self.root / record['directory']

    def check_assignment(self, end, *, check='initial'):
        prefix = f'{check}-{len(self.state["supervisors"]):02d}-'
        hardware = self._plain(prefix + 'gpu-inventory', [
            'nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,name,memory.total,memory.used', '--format=csv,noheader,nounits',
        ], end)
        apps = self._plain(prefix + 'gpu-processes', [
            'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits',
        ], end)
        rows = _gpu_rows(_lines(hardware / 'stdout.log'))
        targets = [rows[i] for i in self.gpu_indices if i in rows]
        expected = tuple(gpu['uuid'] for gpu in targets)
        self.state['hardware'] = {'inventory': self.rel(hardware), 'compute_apps': self.rel(apps), 'targets': targets}
        self.save()
        if len(expected) != 2 or len(set(expected)) != 2 or any(
            not re.fullmatch(r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', code, re.I) for code in expected
        ):
            raise ValueError(f'physical GPU indices {self.gpu_indices} must expose distinct full GPU UUIDs')
        if self.pinned and self.pinned != expected:
            raise ValueError(f'physical GPUs {self.gpu_indices} have UUIDs {expected}, expected {self.pinned}')
        if any(GPU_NAME not in gpu['name'] or gpu['memory_total_mib'] < 75_500 for gpu in targets):
            raise ValueError(f'physical GPUs {self.gpu_indices} must both be {GPU_NAME}')
        occupied = [line for line in _lines(apps / 'stdout.log') if line.split(',', 1)[0].strip() in expected]
        if occupied or any(gpu['memory_used_mib'] > 1024 for gpu in targets):
            raise ValueError('assigned GPUs are in use; see the GPU inventory and compute process logs')
        visible, ordered = _check_visible(rows, expected, self.env)
        self.env['CUDA_VISIBLE_DEVICES'] = visible
        previous = self.state.get('gpu_mapping')
        mapping = {'uuids': list(expected), 'visible': visible, 'rank_uuids': ordered}
        if previous is not None and any(previous[k] != value for k, value in mapping.items()):
            raise ValueError('GPU UUIDs or rank selectors changed since preflight')
        self.state['gpu_mapping'] = (previous or {}) | mapping
        self.save()
        return ordered

    def _module_path(self, key, final):
        return self.root / ('final-attempts' if final else 'candidates') / key / 'wzhgjz.py'

    def module(self, key, settings, *, final=False, must_exist=False):
        from a3.export import export_submission

        path = self._module_path(key, final)
        manifest_path = path.with_suffix('.manifest.json')
        if path.is_file() and manifest_path.is_file():
            manifest = _json(manifest_path)
            digest = sha256(path)
            if manifest['settings'] != settings.manifest_settings() or manifest['sha256'] != digest:
                raise ValueError(f'{path}: frozen artifact or manifest changed')
        elif must_exist or path.exists() or manifest_path.exists():
            raise ValueError(f'{path}: the frozen artifact and manifest must both exist')
        else:
            path, digest = export_submission(group='wzhgjz', out=path, row_backend='nccl', **asdict(settings))
        return path, digest

    def preflight(self, end):
        self.check_assignment(end)
        identity = self._plain('account', ['id', '-un'], end)
        runtime = self._plain('runtime', [sys.executable, '-c',
            'import json,sys,numpy,torch,triton; print(json.dumps(dict(python=sys.executable, '
            'version=sys.version,numpy=numpy.__version__,torch=torch.__version__,triton=triton.__version__,'
            'cuda=torch.version.cuda,nccl_available=torch.distributed.is_nccl_available()))); '
            'sys.exit(not torch.distributed.is_nccl_available())'], end)
        self.state['account'] = _lines(identity / 'stdout.log')[0]
        self.state['environment'] = _json(runtime / 'stdout.log')
        disk = shutil.disk_usage(self.root)
        self.state['disk'] = {'total': disk.total, 'free': disk.free, 'minimum_free': 6 * 1024 ** 3}
        if shutil.which('quota'):
            quota = self.run_job('preflight/quota', 'preflight', ['quota', '-s'], end)
            self.state['disk']['quota_evidence'] = quota.get('directory')
        else:
            self.state['disk']['quota_evidence'] = 'quota command unavailable'
        self.save()
        if disk.free < self.state['disk']['minimum_free']:
            raise ValueError('batch scratch needs at least 6 GiB free for official outputs and campaign scratch')
        inputs = _asset_identity(self.data)
        if self.state.get('input_identity', inputs) != inputs:
            raise ValueError('official input files changed since the first preflight')
        self.state['input_identity'] = inputs
        self.inputs.mkdir(exist_ok=True)
        for task, (name, _, _) in NPZ_FILES.items():
            link = self.inputs / name
            source = Path(inputs[task]['path'])
            if not link.is_symlink():
                link.symlink_to(source)
            if link.resolve(strict=True) != source:
                raise ValueError(f'{link}: private input symlink no longer matches the official archive')
        self.save()
        self._plain('contract', [sys.executable, '-m', 'a3', 'contract', '--pdf', self.package / PDF_NAME,
                                 '--data', self.inputs], end)
        self.state['contract'] = self.rel(self.inputs / 'model_contract.json')
        grader = self._plain('grader-inventory', [sys.executable, Path(__file__).resolve(), '--inventory-only',
                             '--package', self.package, '--inventory-output', '{job}/grader.json',
                             '--roots', *self.course], end)
        self.state['grader_inventory'] = self.rel(grader / 'grader.json')
        self.save()
        expected = self.check_assignment(end, check='before-torchrun')
        torchrun = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2', '-m', 'a3']
        devices = self._plain('devices', [*torchrun, 'gpu-preflight', '--run', '{job}/devices'], end)
        expected_checks = {'bf16', 'gemm_ieee', 'causal_flash_forward_backward', 'all_reduce',
                           'reduce_scatter', 'all_gather', 'matched_p2p'}
        for rank in range(2):
            rec = _json(devices / 'devices' / f'rank-{rank}.json')
            mapping = [dev['uuid'] for dev in rec['devices']]
            if (rec['rank'] != rank or mapping != expected or not expected_checks <= rec['required'].keys()
                    or not all(probe['passed'] for probe in rec['required'].values())):
                raise ValueError('GPU rank preflight did not establish the expected pair and required checks')
        base, digest = self.module('baseline', BASELINE)
        tiny = self._plain('tiny', [*torchrun, 'parallel', '--mode', 'accuracy', '--shapes', 'tiny',
            '--tasks', 'tp,pp', '--backend', 'nccl', '--module', base, '--run', '{job}/tiny'], end)
        tiny_report = _json(tiny / 'tiny' / 'report.json')
        if (tiny_report['submission_sha256'] != digest or set(tiny_report['accuracy']) != set(TASKS)
                or tiny_report['pass_diagnostic_atol1e-3_rtol1e-5'] is not True):
            raise ValueError('both tiny TP/PP checks must pass on the IEEE submission')
        self.state['preflight'] = {'devices': self.rel(devices / 'devices'), 'tiny': self.rel(tiny / 'tiny' / 'report.json')}
        self.save()
        for task in TASKS:
            (tiny / 'tiny' / f'{task}.npz').unlink(missing_ok=True)

    def candidate(self, task, settings):
        key = settings.key(task)
        candidates = self.state['candidates']
        if key not in candidates:
            candidates[key] = {'task': task, 'settings': asdict(settings), 'order': len(candidates)}
            self.save()
        return key

    def settings(self, key):
        return Settings(**self.state['candidates'][key]['settings'])

    def evidence(self, task, candidate, kind, *, variant=None, statuses=('passed',), purpose='initial'):
        return [rec for rec in self.records() if rec.get('task') == task and rec.get('candidate') == candidate
                and rec.get('kind') == kind and rec.get('purpose') == purpose and rec['status'] in statuses
                and (variant is None or rec.get('variant') == variant)]

    def estimate(self, task, kind, repeats=0, *, sweep=False):
        previous = [rec for rec in self.records() if rec.get('task') == task and rec.get('kind') == kind
                    and rec['status'] == 'passed']
        matching = [rec for rec in previous if rec.get('variant') == ('sweep' if sweep else 'standard')]
        if matching or previous:
            return _estimate(max(matching or previous, key=lambda rec: rec['ended_at']), repeats)
        if kind == 'accuracy':
            return (90. if task == 'tp' else 210.) + (30. if sweep else 0.)
        return (90. + 30. * repeats) if task == 'tp' else (150. + 60. * repeats)

    def campaign(self, stage, task, candidate, settings, kind, end, *, sweep=False, accuracy=None,
                 repeats=3, label=None, purpose='initial', pair_id=None, position=None):
        variant = 'sweep' if sweep else 'standard'
        key = _campaign_key(stage, candidate, kind, variant, label)
        if (old := self.result(key)) is not None:
            return old
        estimate = self.estimate(task, kind, repeats if kind == 'bench' else 0, sweep=sweep)
        if min(end - self.wall(), self.cutoff - time.monotonic()) <= estimate + CLEANUP_SECONDS:
            return self.skip(key, stage, 'estimated work and cleanup exceed slot', task=task, kind=kind,
                             candidate=candidate, estimate=estimate, deadline=end, pair_id=pair_id, position=position,
                             purpose=purpose)
        module_key = candidate if purpose == 'final' or settings != BASELINE else 'baseline'
        module, digest = self.module(module_key, settings, final=purpose == 'final', must_exist=kind == 'bench')
        manifest_sha = sha256(module.with_suffix('.manifest.json'))
        args = [sys.executable, '-m', 'a3.parallel.campaign', '--task', task, '--module', module,
                '--phase', kind, '--data', self.inputs, '--run', '{job}/campaign', '--repeats', repeats]
        ieee_evidence = accuracy_evidence = None
        if kind == 'accuracy':
            if settings.key(task) != BASELINE.key(task):
                reference = self.evidence(task, BASELINE.key(task), 'accuracy', variant='sweep' if task == 'pp' else 'standard')
                if reference:
                    ieee_path = self.root / reference[0]['report']
                    _, ieee_evidence = _read_report(ieee_path)
                    if ieee_evidence['sha256'] != reference[0]['report_sha256']:
                        raise ValueError('qualified IEEE report changed')
                    args += ['--ieee-reference', ieee_path]
            if sweep:
                args += ['--pp-sweep']
            if purpose == 'final':
                args += ['--keep-official-output']
        else:
            if (accuracy is None or accuracy['status'] != 'passed' or accuracy['submission_sha256'] != digest
                    or accuracy.get('manifest_sha256') != manifest_sha
                    or accuracy['data_sha256'] != NPZ_FILES[task][2] or accuracy['task'] != task):
                raise ValueError('benchmark requires a passed accuracy report of the same task, data, and SHA')
            accuracy_path = self.root / accuracy['report']
            _, accuracy_evidence = _read_report(accuracy_path)
            if accuracy_evidence['sha256'] != accuracy['report_sha256']:
                raise ValueError('qualified accuracy report changed')
            args += ['--accuracy', accuracy_path]

        def validate(directory, code, timed_out):
            path = directory / 'campaign' / 'report.json'
            report, evidence = _read_report(path) if path.is_file() and not timed_out else ({}, None)
            status, reason = _campaign_result(report, returncode=code, timed_out=timed_out, task=task, phase=kind,
                digest=digest, settings=settings, repeats=repeats, stderr=_log_tail(directory / 'stderr.log'),
                sweep=sweep, accuracy_evidence=accuracy_evidence)
            if status == 'passed' and [d['uuid'] for d in report.get('devices', [])] != self.state['gpu_mapping']['rank_uuids']:
                status, reason = 'error', 'campaign did not confirm the GPU rank mapping'
            if status == 'passed' and kind == 'accuracy' and report.get('ieee_reference') != ieee_evidence:
                status, reason = 'error', 'campaign used a different IEEE calibration report'
            fields = {'status': status, 'reason': reason, 'purpose': purpose, 'variant': variant,
                      'submission_sha256': digest, 'data_sha256': NPZ_FILES[task][2], 'repeats': repeats,
                      'module': self.rel(module), 'report': self.rel(path) if evidence else None,
                      'manifest_sha256': manifest_sha,
                      'report_sha256': evidence['sha256'] if evidence else None}
            if status == 'passed' and kind == 'bench':
                fields.update(timing=report['timing'], accuracy=accuracy['report'])
            if kind == 'accuracy':
                fields.update(official_passed=report.get('official_passed'), stress_gate=report.get('stress_gate'))
                metrics = report.get('accuracy')
                normalized = [m.get('max_normalized_error') for case in metrics.values() if isinstance(case, dict)
                              for m in case.values() if isinstance(m, dict)] if isinstance(metrics, dict) else []
                fields['max_normalized_error'] = max((v for v in normalized if _positive(v) or v == 0), default=None)
                output = directory / 'campaign' / f'official-{task}.npz'
                if purpose == 'final' and status == 'passed':
                    claimed = report.get('official_output')
                    output_hash = claimed.get('sha256') if isinstance(claimed, dict) else None
                    if (output.is_file() and isinstance(output_hash, str)
                            and claimed.get('file') == output.name and re.fullmatch(r'[0-9a-f]{64}', output_hash)):
                        fields.update(output=self.rel(output), output_sha256=output_hash)
                    else:
                        fields.update(status='error', reason='final accuracy did not retain the official output')
            return fields

        return self.run_job(key, stage, args, end, validate=validate, task=task, kind=kind,
                            candidate=candidate, estimate=estimate, pair_id=pair_id, position=position, purpose=purpose)

    def matrix(self, stage, task, settings_list, end, *, sweep=False):
        keys = list(dict.fromkeys(self.candidate(task, settings) for settings in settings_list))
        variant = 'sweep' if sweep else 'standard'
        resolved, pending, needs_bench = {}, [], set()
        for key in keys:
            terminal = self.result(_campaign_key(stage, key, 'accuracy', variant))
            records = self.evidence(task, key, 'accuracy', variant=variant, statuses=('passed', 'accuracy_failed'))
            # A positive sweep is a strict superset of standard PP accuracy.
            if not records and task == 'pp' and not sweep:
                records = self.evidence(task, key, 'accuracy', variant='sweep')
            if terminal or records:
                resolved[key] = terminal or records[0]
            else:
                pending.append(key)
            if (self.result(_campaign_key(stage, key, 'bench')) is None
                    and not self.evidence(task, key, 'bench')):
                needs_bench.add(key)

        def bench_floor():
            return self.estimate(task, 'bench', 1) + CLEANUP_SECONDS

        for i, key in enumerate(pending):
            now = self.wall()
            a = self.estimate(task, 'accuracy', sweep=sweep) + CLEANUP_SECONDS
            b = bench_floor()
            ready = sum(resolved[k]['status'] == 'passed' for k in needs_bench & resolved.keys())
            _, reserve = _fitting_prefix([b] * ready, end - now)
            costs = [a + (b if k in needs_bench else 0.) for k in pending[i:]]
            count, minimum = _fitting_prefix(costs, end - now - reserve)
            slot = end - reserve - (minimum - a) if count else min(now, end)
            resolved[key] = self.campaign(stage, task, key, self.settings(key), 'accuracy', slot, sweep=sweep)

        bench = [key for key in keys if key in needs_bench and resolved[key]['status'] == 'passed']
        for i, key in enumerate(bench):
            now = self.wall()
            b = bench_floor()
            count, reserve = _fitting_prefix([b] * (len(bench) - i), end - now)
            slot = end - (reserve - b) if count else min(now, end)
            repeats = self.fit_repeats(task, slot)
            self.campaign(stage, task, key, self.settings(key), 'bench', slot, accuracy=resolved[key], repeats=repeats)
        return keys

    def fit_repeats(self, task, end):
        available = end - self.wall() - CLEANUP_SECONDS
        return next((n for n in (3, 2) if self.estimate(task, 'bench', n) < available), 1)

    def ranking(self, task, *, only=None, retest=False):
        rows = []
        for key, info in self.state['candidates'].items():
            if info['task'] != task or (only is not None and key not in only):
                continue
            passed = self.evidence(task, key, 'accuracy')
            failed = self.evidence(task, key, 'accuracy', variant='sweep',
                                   statuses=('accuracy_failed', 'nonfinite', 'error', 'compile_error'))
            if not passed or (failed and not any(rec['variant'] == 'sweep' for rec in passed)):
                continue
            initial = self.evidence(task, key, 'bench')
            if not initial:
                continue
            attempts = (self.evidence(task, key, 'bench', purpose='retest', statuses=(
                'passed', 'timeout', 'budget_skipped', 'error', 'interrupted', 'oom', 'nonfinite',
                'nccl_error', 'compile_error', 'storage_error')) if retest else [])
            attempts.sort(key=lambda rec: rec['started_at'])
            extra = [rec for rec in attempts if rec['status'] == 'passed']
            records = initial + extra
            samples = [sample for rec in records for sample in rec['timing']['max_rank_seconds']]
            tide = [sample for rec in extra for sample in rec['timing']['max_rank_seconds']]
            checked = [rank['checked_warmup_seconds'] for rec in records for rank in rec['timing']['per_rank']]
            peaks = [peak for rec in records for rank in rec['timing']['per_rank']
                     for peak in (*rank['checked_warmup_peak_bytes'], *rank['cuda_peak_bytes'])]
            quality = max((rec['max_normalized_error'] for rec in passed
                           if rec['max_normalized_error'] is not None), default=None)
            rows.append({'candidate': key, **info, 'sample_count': len(samples), 'max_rank_seconds': samples,
                         'median_seconds': statistics.median(samples), 'stdev_seconds': statistics.pstdev(samples),
                         'checked_warmup_max_seconds': max(checked),
                         'peak_cuda_bytes': max(p['allocated'] for p in peaks),
                         'peak_reserved_cuda_bytes': max(p['reserved'] for p in peaks),
                         'retest_seconds': tide, 'sample_reports': [rec['report'] for rec in records],
                         'retest_attempts': [
                             {'pair_id': rec.get('pair_id'), 'position': rec.get('position'), 'status': rec['status'],
                              'seconds': rec.get('timing', {}).get('max_rank_seconds', []), 'report': rec.get('report')}
                             for rec in attempts],
                         'accuracy_reports': [rec['report'] for rec in passed],
                         'max_normalized_error': quality,
                         'retest_status': 'incomplete'})
        rows.sort(key=lambda row: (row['median_seconds'], row['order']))
        if retest and len(rows) >= 2:
            a, b = rows[:2]
            groups = {}
            for pair_id, position, difference in _paired_retests(a, b):
                group = groups.setdefault(pair_id.rsplit('-', 1)[0], {})
                group[position] = difference
            complete = [group for group in groups.values() if group.keys() == {'left', 'right'}]
            for row in (a, b):
                if complete and row['sample_count'] >= 5:
                    row['retest_status'] = 'completed'
            if (b['median_seconds'] / a['median_seconds'] < 1.01
                    and any(min(group.values()) < 0 < max(group.values()) for group in complete)):
                rows[:2] = sorted((a, b), key=lambda row: (row['candidate'] != BASELINE.key(task),
                    math.inf if row['max_normalized_error'] is None else row['max_normalized_error'], row['order']))
                for row in rows[:2]:
                    row['tie_break'] = 'less than 1% with order reversal; IEEE baseline, normalized error, matrix order'
        elif retest and rows and rows[0]['sample_count'] >= 5 and len(rows[0]['retest_seconds']) >= 2:
            if all(rec['position'] == 'single' for rec in rows[0]['retest_attempts']):
                rows[0]['retest_status'] = 'completed'
        base = next((row['median_seconds'] for row in rows if row['candidate'] == BASELINE.key(task)), None)
        for row in rows:
            row['speedup_over_ieee'] = None if base is None else base / row['median_seconds']
        return rows

    def _baseline_ready(self, task, stage, end):
        key = BASELINE.key(task)
        if not self.evidence(task, key, 'bench'):
            self.matrix(stage, task, [BASELINE], end, sweep=task == 'pp')
        if self.evidence(task, key, 'bench'):
            return True
        self.state['stages'][stage]['optimization_skipped'] = f'{task} IEEE baseline has no accepted benchmark'
        self.save()
        return False

    def screens(self):
        for task in TASKS:
            stage = f'{task}-baseline'
            with self.stage(stage) as (end, done):
                if not done:
                    self.matrix(stage, task, [BASELINE], end, sweep=task == 'pp')
        with self.stage('tp-float') as (end, done):
            if not done and self._baseline_ready('tp', 'tp-float', end):
                self.matrix('tp-float', 'tp', [replace(BASELINE, policy=p) for p in FLOATS], end)
        with self.stage('tp-comm') as (end, done):
            if not done and self._baseline_ready('tp', 'tp-comm', end):
                initial = self.decision('tp-comm-policy', lambda: self.ranking('tp')[0]['candidate'])
                start = self.settings(initial)
                batch = [replace(start, overlap=flag) for flag in (False, True)]
                bw_end = self.decision('tp-comm-backward-deadline', lambda: self.wall() + max(0., end - self.wall()) / 3)
                keys = self.matrix('tp-comm', 'tp', batch, bw_end)
                key = self.decision('tp-comm-backward', lambda: self.ranking('tp', only=keys)[0]['candidate'])
                best = self.settings(key)
                self.matrix('tp-comm', 'tp', [replace(best, row_chunks=n, row_overlap=flag)
                                              for n in (2, 4) for flag in (False, True)], end)
        with self.stage('pp-float') as (end, done):
            if not done and self._baseline_ready('pp', 'pp-float', end):
                self.matrix('pp-float', 'pp', [replace(BASELINE, pp_policy=p) for p in FLOATS], end)
        with self.stage('pp-schedule') as (end, done):
            if not done and self._baseline_ready('pp', 'pp-schedule', end):
                initial = self.decision('pp-schedule-policy', lambda: self.ranking('pp')[0]['candidate'])
                start = self.settings(initial)
                self.matrix('pp-schedule', 'pp', [replace(start, pp_schedule=p)
                                                  for p in ('1f1b', 'gpipe', 'bw_priority')], end, sweep=True)
        for task in TASKS:
            stage = f'{task}-integer'
            with self.stage(stage) as (end, done):
                if not done and self._baseline_ready(task, stage, end):
                    initial = self.decision(stage + '-schedule', lambda: self.ranking(task)[0]['candidate'])
                    setting = self.settings(initial)
                    policy = 'policy' if task == 'tp' else 'pp_policy'
                    self.matrix(stage, task, [replace(setting, **{policy: p}) for p in INTEGERS], end,
                                sweep=task == 'pp')

    def retest(self, end):
        pair = self.decision('retest_pair', lambda: {task: [row['candidate'] for row in self.ranking(task)[:2]]
                                                    for task in TASKS})
        self._retest_round(pair, 'screen', end)
        supplement = {task: keys for task, keys in pair.items() if keys and self.decision(
            f'retest-supplement-{task}', lambda: any(row['retest_status'] == 'incomplete'
                for row in self.ranking(task, only=keys, retest=True)))}
        self._retest_round(supplement, 'supplement', end)
        rankings = {}
        for task in TASKS:
            all_rows = self.ranking(task, retest=True)
            finalists = self.ranking(task, only=pair[task], retest=True)
            rankings[task] = finalists + [row for row in all_rows if row['candidate'] not in pair[task]]
            base = next((row['median_seconds'] for row in all_rows if row['candidate'] == BASELINE.key(task)), None)
            for row in rankings[task]:
                row['speedup_over_ieee'] = None if base is None else base / row['median_seconds']
        self.state['rankings'] = rankings
        self.save()

    def _retest_round(self, candidates, group, end):
        pending = []
        for order, reverse in (('ab', False), ('ba', True)):
            pair_id = f'{group}-{order}'
            for task, keys in candidates.items():
                if not keys:
                    continue
                positions = ('left', 'right') if len(keys) == 2 else ('single',)
                legs = [(key, position, f'{pair_id}-{position}')
                        for key, position in zip(keys[::-1] if reverse else keys, positions, strict=True)]
                remaining = [leg for leg in legs if self.result(
                    _campaign_key('retest', leg[0], 'bench', label=leg[2])) is None]
                if remaining:
                    pending.append((task, pair_id, remaining))
        for i, (task, pair_id, remaining) in enumerate(pending):
            now = self.wall()
            cost = self.estimate(task, 'bench', 1) + CLEANUP_SECONDS
            minimum = len(remaining) * cost
            count, reserve = _fitting_prefix(
                [minimum, *((self.estimate(t, 'bench', 1) + CLEANUP_SECONDS) * len(legs)
                            for t, _, legs in pending[i + 1:])], end - now)
            for j, (key, position, label) in enumerate(remaining):
                slot = end - (reserve - (j + 1) * cost) if count else min(now, end)
                accuracy = self.evidence(task, key, 'accuracy')[-1]
                self.campaign('retest', task, key, self.settings(key), 'bench', slot, accuracy=accuracy,
                              repeats=1, label=label, purpose='retest', pair_id=pair_id, position=position)

    def final(self, end):
        rankings = self.state['rankings']
        selected = {task: rankings[task][0]['candidate'] for task in TASKS if rankings[task]}
        if set(selected) != set(TASKS):
            return None
        def minimum(task):
            return (self.estimate(task, 'accuracy', sweep=task == 'pp')
                    + self.estimate(task, 'bench', 1) + 2 * CLEANUP_SECONDS)

        can_fallback = any(selected[task] != BASELINE.key(task) for task in TASKS)
        def first_deadline():
            reserve = sum(map(minimum, TASKS))
            if can_fallback and end - self.wall() > 2 * reserve:
                return end - reserve
            return end

        first_end = self.decision('final-first-deadline', first_deadline)
        tried = set()
        attempt = 0
        while (pair := tuple(selected[t] for t in TASKS)) not in tried:
            attempt += 1
            tried.add(pair)
            candidate = f'attempt-{attempt:02d}'
            tp, pp = (self.settings(selected[task]) for task in TASKS)
            combined = replace(tp, pp_policy=pp.pp_policy, pp_schedule=pp.pp_schedule)
            # Same key and selection on resume, even if this attempt has already finished some jobs.
            saved = self.decision('final-' + candidate, lambda: selected.copy())
            if saved != selected:
                raise ValueError('final selection diverged from the saved batch decision')
            attempt_end = first_end if attempt == 1 else end
            accuracy = {task: self.result(_campaign_key('final', candidate, 'accuracy',
                         'sweep' if task == 'pp' else 'standard', task)) for task in TASKS}
            bench = {task: self.result(_campaign_key('final', candidate, 'bench', label=task)) for task in TASKS}
            failed = set()
            bench_floor = sum(self.estimate(t, 'bench', 1) + CLEANUP_SECONDS for t in TASKS if bench[t] is None)
            for i, task in enumerate(TASKS):
                if accuracy[task] is None:
                    other_accuracy = sum(self.estimate(t, 'accuracy', sweep=t == 'pp') + CLEANUP_SECONDS
                                         for t in TASKS[i + 1:] if accuracy[t] is None)
                    accuracy[task] = self.campaign('final', task, candidate, combined, 'accuracy',
                                                   attempt_end - bench_floor - other_accuracy, sweep=task == 'pp',
                                                   purpose='final', label=task)
                if accuracy[task]['status'] != 'passed':
                    failed.add(task)
            if not failed:
                for i, task in enumerate(TASKS):
                    if bench[task] is None:
                        remaining = (t for t in TASKS[i + 1:] if bench[t] is None)
                        slot = attempt_end - sum(self.estimate(t, 'bench', 1) + CLEANUP_SECONDS for t in remaining)
                        repeats = self.fit_repeats(task, slot)
                        bench[task] = self.campaign('final', task, candidate, combined, 'bench', slot, label=task,
                            accuracy=accuracy[task], repeats=repeats, purpose='final')
                    if bench[task]['status'] != 'passed':
                        failed.add(task)
            if not failed:
                try:
                    return self._accept_final(candidate, selected, attempt, accuracy, bench)
                except (OSError, ValueError) as exc:
                    self.state['final_rejection'] = str(exc)
                    return None
            for row in accuracy.values():
                if row.get('output'):
                    (self.root / row['output']).unlink(missing_ok=True)
            fallback = {task: BASELINE.key(task) for task in failed if self.evidence(task, BASELINE.key(task), 'bench')}
            if set(fallback) != failed or all(selected[task] == key for task, key in fallback.items()):
                break
            selected = selected | fallback
        return None

    def _accept_final(self, candidate, selected, attempt, accuracy, bench):
        if self.wall() > self.state['deadline'] or time.monotonic() > self.cutoff:
            raise ValueError('final evidence validation completed after the deadline')
        path = self._module_path(candidate, True)
        digest = accuracy['tp']['submission_sha256']
        manifest_sha = accuracy['tp']['manifest_sha256']
        target = self.root / 'final' / path.name
        proof = {'sha256': digest, 'source': self.rel(path), 'manifest_sha256': manifest_sha,
                 'file': self.rel(target), 'manifest': self.rel(target.with_suffix('.manifest.json')),
                 'selection': selected, 'attempt': attempt, 'tasks': {}}
        for task in TASKS:
            a, b = accuracy[task], bench[task]
            if any(r.get('submission_sha256') != digest or
                   r.get('manifest_sha256') != manifest_sha or
                   not self.state['t0'] <= r.get('accepted_at', math.inf) <= self.state['deadline'] for r in (a, b)):
                raise ValueError(f'final {task} did not qualify the same submission before the deadline')
            proof['tasks'][task] = {'accuracy': a['report'], 'accuracy_sha256': a['report_sha256'],
                                    'bench': b['report'], 'bench_sha256': b['report_sha256'],
                                    'input_sha256': a['data_sha256'], 'output': a['output'],
                                    'output_sha256': a['output_sha256'], 'timing': b['timing'],
                                    'sample_count': b['repeats'], 'stress_gate': a['stress_gate']}
        self._verify_final(proof)
        accepted_at = self.wall()
        if not self.state['t0'] <= accepted_at <= self.state['deadline'] or time.monotonic() > self.cutoff:
            raise ValueError('final evidence validation completed after the deadline')
        proof['accepted_at'] = accepted_at
        return proof

    def _final_links(self, proof):
        source = self.root / proof['source']
        return ((source.with_suffix('.manifest.json'), self.root / proof['manifest'], proof['manifest_sha256']),
                (source, self.root / proof['file'], proof['sha256']))

    def _verify_final(self, proof):
        tp, pp = (self.settings(proof['selection'][task]) for task in TASKS)
        settings = replace(tp, pp_policy=pp.pp_policy, pp_schedule=pp.pp_schedule)
        (manifest, _, manifest_sha), (path, _, digest) = self._final_links(proof)
        meta, evidence = _read_report(manifest)
        if (evidence['sha256'] != manifest_sha or meta.get('sha256') != digest
                or meta.get('settings') != settings.manifest_settings() or sha256(path) != digest):
            raise ValueError('final submission or manifest changed')
        for task in TASKS:
            row = proof['tasks'][task]
            reports = {}
            accuracy_evidence = None
            for phase in ('accuracy', 'bench'):
                report, evidence = _read_report(self.root / row[phase])
                status, reason = _campaign_result(report, returncode=0, timed_out=False, task=task, phase=phase,
                    digest=digest, settings=settings, repeats=row['sample_count'], stderr='', sweep=task == 'pp',
                    accuracy_evidence=accuracy_evidence)
                if status != 'passed' or evidence['sha256'] != row[f'{phase}_sha256']:
                    raise ValueError(f'final {task} {phase} report changed or no longer qualifies: {reason or "SHA mismatch"}')
                reports[phase] = report
                if phase == 'accuracy':
                    accuracy_evidence = evidence
            if (reports['bench']['timing'] != row['timing']
                    or reports['accuracy']['stress_gate'] != row['stress_gate']):
                raise ValueError(f'final {task} reports do not match the qualified accuracy and samples')
            output = self.root / row['output']
            if (reports['accuracy'].get('official_output') != {'file': output.name, 'sha256': row['output_sha256']}
                    or sha256(output) != row['output_sha256']):
                raise ValueError(f'final {task} output changed')
            name, size, expected = NPZ_FILES[task]
            source = self.inputs / name
            if (row['input_sha256'] != expected or _file_identity(source) != self.state['input_identity'][task]
                    or source.stat().st_size != size or sha256(source) != expected):
                raise ValueError(f'final {task} official input changed')
        for source, target, expected in self._final_links(proof):
            if target.exists() and not source.samefile(target) and sha256(target) != expected:
                raise ValueError(f'{target}: refusing to replace a different private final artifact')

    def _publish_final(self, proof):
        for source, target, expected in self._final_links(proof):
            target.parent.mkdir(exist_ok=True)
            try:
                os.link(source, target)
            except FileExistsError:
                if not source.samefile(target) and sha256(target) != expected:
                    raise ValueError(f'{target}: refusing to replace a different private final artifact')

    def _resume_final(self):
        proof = self.state['final']
        try:
            if not self.state['t0'] <= proof.get('accepted_at', math.inf) <= self.state['deadline']:
                raise ValueError('no final evidence was accepted before the deadline')
            self._verify_final(proof)
            self._publish_final(proof)
        except (OSError, ValueError) as exc:
            self.state['rejected_final'] = self.state.pop('final')
            return self.finish('unaccepted', str(exc))
        return self.finish('passed')

    def finish(self, status, reason=None):
        self.state.update(status=status, ended_at=self.wall(), reason=reason)
        if status in TERMINAL:
            keep = {task['output'] for task in self.state['final']['tasks'].values()} if status == 'passed' else set()
            for rec in self.records():
                if rec.get('output') and rec['output'] not in keep:
                    (self.root / rec['output']).unlink(missing_ok=True)
            # A terminal state is also the collection signal; its complete report must already exist.
            atomic_json(self.root / 'report.json', self.state)
        self.save()
        print(json.dumps({'status': status, 'reason': reason, 'run': str(self.root),
                          'report': str(self.root / 'report.json') if status in TERMINAL else None}), flush=True)
        return 0 if status == 'passed' else 1

    def run(self):
        status = self.state['status']
        if status == 'passed':
            return self._resume_final()
        if status in TERMINAL:
            print(json.dumps({'status': status, 'report': str(self.root / 'report.json')}), flush=True)
            return 1
        self.recover()
        if self.state.get('final'):
            return self._resume_final()
        if self.wall() >= self.state['deadline'] or time.monotonic() >= self.cutoff:
            return self.finish('deadline_exceeded', 'wall-clock deadline expired before final acceptance')
        self.state['supervisors'].append({'pid': os.getpid(), 'pgid': os.getpgrp(), 'boot_id': _boot_id(),
                                         'started_at': self.wall()})
        self.state['status'] = 'running'
        self.save()
        try:
            sources = _source_hashes(self.package)
            if self.state.get('sources', sources) != sources:
                raise ValueError('campaign source changed since this batch started')
            self.state['sources'] = sources
            self.save()
            with self.stage('preflight') as (end, done):
                if not done:
                    self.preflight(end)
                else:
                    if _asset_identity(self.data) != self.state['input_identity']:
                        raise ValueError('official input files changed since preflight')
                    self.check_assignment(min(self.wall() + 60., self.state['deadline']), check='resume')
        except (OSError, ValueError) as exc:
            stage = self.state['stages'].get('preflight')
            if stage and stage['status'] != 'complete':
                stage.update(status='failed', ended_at=self.wall())
            return self.finish('preflight_failed', str(exc))
        self.screens()
        with self.stage('retest') as (end, done):
            if not done:
                self.retest(end)
        with self.stage('final') as (end, done):
            if not done:
                self.state['final'] = self.final(end)
                self.save()
        if self.state.get('final'):
            self._publish_final(self.state['final'])
            return self.finish('passed')
        reason = self.state.get('final_rejection')
        if self.wall() >= self.state['deadline'] - CLEANUP_SECONDS or time.monotonic() >= self.cutoff:
            return self.finish('deadline_exceeded', reason or 'no dual-task final artifact passed before the deadline')
        return self.finish('unaccepted', reason or 'no same-SHA final artifact passed both accuracy and full timing checks')


def _boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip()


def _stop_signal(signum, _frame):
    raise KeyboardInterrupt(f'signal {signum}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='directory containing the two official NPZ archives')
    parser.add_argument('--run', type=Path, help='private batch directory; rerunning resumes its original clock')
    parser.add_argument('--gpu-indices', nargs=2, type=int, metavar=('FIRST', 'SECOND'), default=(4, 5),
                        help='assigned physical nvidia-smi indices, in desired rank order (default: 4 5)')
    parser.add_argument('--gpu-uuids', nargs=2, metavar=('FIRST_UUID', 'SECOND_UUID'), default=(),
                        help='pin the full UUIDs of --gpu-indices in the same order')
    parser.add_argument('--retry-preflight', type=Path,
                        help='use the original 12-hour clock after a failed preflight on this pair and data')
    parser.add_argument('--course-material', type=Path, action='append', default=[],
                        help='additional course material directory for read-only scorer/template inventory')
    parser.add_argument('--inventory-only', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--package', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--inventory-output', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--roots', type=Path, nargs='+', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.inventory_only:
        atomic_json(args.inventory_output, _inventory(args.roots, args.package))
        return 0
    if args.data is None or args.run is None:
        parser.error('--data and --run are required')
    if len(set(args.gpu_indices)) != 2 or min(args.gpu_indices) < 0:
        parser.error('--gpu-indices requires two distinct nonnegative physical indices')
    if not sys.platform.startswith('linux'):
        parser.error('the supervisor requires Linux process groups and /proc')
    if any(key in os.environ for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE')):
        parser.error('run the supervisor as a parent process, not under torchrun')
    signal.signal(signal.SIGTERM, _stop_signal)
    data, run = args.data.resolve(), args.run.resolve()
    package = Path(__file__).resolve().parents[1]
    protected = (data, *COURSE_ROOTS, COURSE_SUBMISSION)
    if any(run.is_relative_to(root.resolve()) for root in protected):
        parser.error('--run must be a private directory outside the official data and submission directories')
    run.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = run.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        parser.error('--run must be owned by the current user and inaccessible to group and other users')
    try:
        with _lock(run / '.supervisor.lock'):
            sup = Supervisor(data, run, package, args.gpu_uuids, [p.resolve() for p in args.course_material],
                             gpu_indices=args.gpu_indices,
                             retry_preflight=args.retry_preflight.resolve() if args.retry_preflight else None)
            try:
                return sup.run()
            except KeyboardInterrupt as exc:
                return sup.finish('interrupted', str(exc) or 'supervisor interrupted; resume the same run directory')
            except Exception as exc:
                sup.finish('interrupted' if sup.state['active'] else 'error', f'{type(exc).__name__}: {exc}')
                raise
    except (OSError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
