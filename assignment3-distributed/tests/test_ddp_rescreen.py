import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from a3.assets import atomic_json, fingerprint
from a3.scripts import ddp_rescreen as queue


def _new(tmp_path, wall=time.time, mono=time.monotonic, *, profile='12h'):
    root = tmp_path / 'queue'
    root.mkdir(exist_ok=True)
    package = Path(queue.__file__).resolve().parents[1]
    identity = {'owt_manifest_sha256': 'data-sha', 'release_sha256': queue._release(package)[1]}
    return queue.Supervisor(root, tmp_path / 'data', identity, wall=wall, mono=mono, profile=profile)


def _point(step, *, loss=2., elapsed=None, timely=True, terminal=False):
    count = queue.VALID_NUM * queue.SEQ
    return {'step': step, 'loss': loss, 'nll_sum': loss * count, 'count': count, 'tokens': step * count,
            'elapsed_seconds': step * 60 if elapsed is None else elapsed, 'timely': timely, 'formal': False,
            'terminal': terminal, 'shape': [256, 4096], 'rank_shapes': [[128, 4096]] * 2}


def _result(*rows, status='complete', published=None):
    last = rows[-1]
    return {'steps': last['step'], 'tokens': last['tokens'], 'validation': list(rows), 'status': status,
            'terminal_validation_step': last['step'],
            'terminal_checkpoint_step': last['step'] if published is None else published}


def test_preview_preserves_phase_order_and_never_touches_data_or_root(tmp_path, capsys):
    root = tmp_path / 'not-created'
    assert queue.main(['--root', str(root), '--data', str(tmp_path / 'missing'), '--preview']) == 0
    preview = json.loads(capsys.readouterr().out)
    pre, d329, lr, combo, pair = [phase['slots'] for phase in preview['phases']]
    assert not root.exists()
    assert [sum(s['seconds'] for s in slots) for slots in (pre, d329, lr, combo, pair)] == [2700, 15360, 7200, 5760, 10800]
    assert sum(s['seconds'] for slots in (pre, d329, lr, combo, pair) for s in slots) + preview['recovery_seconds'] == 43200
    assert [s['probe'] for s in pre[:3]] == ['cuda_acceptance', 'ddp_rescreen', 'ddp_rescreen_xl']
    assert all(s['steps'] == 6 for s in pre[3:])
    assert [s['key'] for s in d329] == ('b0-240 b0 ngpt muon-01 muon-02 muon-04 polar3 polar4 polar5 mtp0 mtp005 '
        'mtp mtp020 cce qk rfast rmatch zero_residual doc v1_half cautious_update batch_warm tail_ema tail_lawa '
        'attnres_block attnres_full moe looped_moe wsd_end wsd_early cosine cosine-240').split()
    assert [s['key'] for s in d329 if s['every'] == 60] == ['b0', 'tail_ema', 'tail_lawa', 'cosine']
    assert {s['every'] for s in lr + combo} == {480}
    assert {(s['seed'], s['every']) for s in pair} == {(337, 600)}
    assert [s['preset']['muon_lr'] for s in d329 if s['key'].startswith('muon')] == [.01, .02, .04]


def test_resume_keeps_earliest_clock_and_rejects_changed_identity(tmp_path):
    clock = [50_000., 10_000.]
    wall, mono = lambda: clock[0], lambda: clock[1]
    supervisor = _new(tmp_path, wall, mono)
    original = supervisor.deadline
    clock[:] = [clock[0] - 1000, original.monotonic - 100]
    resumed = queue.Supervisor(supervisor.root, supervisor.data, supervisor.identity, wall=wall, mono=mono)
    slot = queue._research_slots()[0]
    assert resumed.deadline == original
    assert resumed.run_slot(slot, {})['status'] == 'skipped_budget'
    assert len(resumed.state['attempts'][slot.key]) == 1
    assert resumed.run_slot(slot, {})['status'] == 'skipped_budget'
    clock[:] = [original.utc + 10, original.monotonic - 1000]
    assert resumed.remaining() == -10
    with pytest.raises(ValueError, match='original release'):
        queue.Supervisor(supervisor.root, supervisor.data, supervisor.identity | {'owt_manifest_sha256': 'changed'})


@pytest.mark.skipif(sys.platform != 'linux', reason='uses Linux allocation locks')
def test_second_supervisor_cannot_take_the_physical_allocation(tmp_path):
    same_device = tmp_path / 'gpu.lock'
    with queue._lock(same_device):
        with pytest.raises(RuntimeError, match='Another supervisor'):
            with queue._lock(same_device):
                pytest.fail('Physical allocation shared between supervisors')
    with queue._lock(same_device):
        pass


@pytest.mark.skipif(sys.platform != 'linux', reason='uses Linux detached process sessions')
def test_slot_kills_a_rank_in_its_own_session(tmp_path):
    supervisor = _new(tmp_path)
    output = supervisor.root / 'child'
    output.mkdir()
    pid_file = output / 'rank.pid'
    start = time.time(), time.monotonic()
    cmd = [sys.executable, '-c', 'import subprocess,sys,time; from pathlib import Path; '
           'rank=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"], start_new_session=True); '
           'Path(sys.argv[1]).write_text(str(rank.pid)); time.sleep(60)', str(pid_file)]
    report = supervisor._process(output, cmd, queue.Deadline(start[0] + 5, start[1] + 5), start)
    assert report['status'] == 'timeout'
    proc = Path('/proc') / pid_file.read_text()
    # An unreaped zombie no longer owns the allocation.
    if proc.exists():
        try:
            assert (proc / 'environ').read_bytes() == b''
        except (FileNotFoundError, ProcessLookupError):
            pass
    assert supervisor.state['active'] is None


def test_exited_child_cannot_be_accepted_after_deadline(tmp_path, monkeypatch):
    start = [1000., 100.]
    supervisor = _new(tmp_path, lambda: start[0], lambda: start[1])
    slot = queue._research_slots()[0]
    start[0] = supervisor.deadline.utc - slot.seconds - 1
    start[1] = supervisor.deadline.monotonic - slot.seconds - 1
    monkeypatch.setattr(supervisor, '_capacity', lambda slot: True)
    monkeypatch.setattr(supervisor, '_process', lambda *_: {
        'status': 'exited', 'returncode': 0, 'finished_utc': start[0] + slot.seconds - 1,
        'finished_monotonic': start[1] + slot.seconds - 1})

    def late_evidence(*_):
        start[1] = supervisor.deadline.monotonic + 1
        return {'status': 'complete', 'terminal': {'loss': .1}}

    monkeypatch.setattr(supervisor, '_collect', late_evidence)
    row = supervisor.run_slot(slot, {'validation': 1, 'save': 1})
    assert row['status'] == 'timeout' and 'terminal' not in row


def test_missing_late_and_nonterminal_points_cannot_rank():
    early = [_point(i) for i in range(1, 8)]
    late = _point(8, elapsed=501, terminal=True)
    assert queue._terminal(_result(*early, late), 500) is None
    assert queue._tail_score(_result(*early, late), 500) is None
    duplicate = _point(7, loss=.1, terminal=True)
    assert queue._tail_score(_result(*early, duplicate), 500) is None
    terminal = _point(8, terminal=True)
    assert queue._terminal(_result(*early, terminal, published=7), 500) is None
    assert queue._terminal(_result(*early, terminal, status='incomplete_final_checkpoint'), 500) is None
    assert queue._terminal(_result(*early, terminal), 500) == terminal
    assert queue._tail_score(_result(*early, terminal), 500) == 2.


def test_oom_capacity_and_missing_numeric_gate_do_not_win_system_grid():
    slots = [s for s in queue._calibration_slots() if s.steps]
    statuses = ('complete', 'complete', 'complete', 'oom', 'complete', 'complete')
    rows = [(slot, {'status': status, 'median_step_seconds': timing, 'peak_reserved_bytes_by_rank': [mem, mem]})
            for slot, status, timing, mem in zip(slots, statuses, (3., 3.03, .01, .02, .03, .04),
                                                 (94, 93, 98, 80, 80, 96), strict=True)]
    numeric = {queue._layout(slot.preset) for i, slot in enumerate(slots) if i != 4}
    assert queue._grid_winner(rows, numeric, [100, 100]).key == slots[1].key
    assert queue._grid_winner(rows, set(), [100, 100]) is None


def test_lr_and_combo_do_not_promote_ineligible_or_compare_baseline_to_itself():
    lr = queue._lr_slots(queue._historical_xl())
    assert queue._challenger([(lr[0], {'status': 'complete', 'terminal': {'loss': 2.}})], []) is None
    rows = [(lr[0], {'status': 'complete', 'terminal': {'loss': 2.}}),
            (lr[1], {'status': 'complete', 'terminal': {'loss': 2.}}),
            (lr[2], {'status': 'incomplete_final_checkpoint', 'terminal': {'loss': .1}})]
    combo = queue._combo_slots(lr[0].preset)[0]
    assert queue._ordered(rows)[0][0] == lr[0]
    assert queue._challenger(rows, [(combo, {'status': 'complete', 'terminal': {'loss': 3.}})]) == lr[1]
    assert queue._challenger(rows, [(combo, {'status': 'complete', 'terminal': {'loss': 1.}})]) == combo
    assert queue._challenger([(lr[0], {'status': 'oom'})], []) is None


def test_terminal_checkpoint_must_match_actual_shard_bytes(tmp_path):
    root = tmp_path / 'checkpoints'
    gen = '000000000001-12345678'
    manifest = root / gen / 'manifest.json'
    manifest.parent.mkdir(parents=True)
    shards = []
    for i in range(2):
        path = manifest.parent / f'rank-{i}.pt'
        path.write_bytes(bytes([i + 1]))
        shards.append({'file': path.name, **fingerprint(path)})
    identity = {'preset': 'frozen'}
    atomic_json(root / 'current.json', {'generation': gen})
    atomic_json(manifest, {'generation': gen, 'step': 1, 'identity': identity, 'committed_utc': 5, 'shards': shards})
    deadline = queue.Deadline(time.time() + 30, time.monotonic() + 30)
    assert queue._checkpoint(tmp_path, identity, identity.keys(), 1, deadline) == manifest
    path.write_bytes(bytes([9]))
    with pytest.raises(ValueError, match='shard 1 failed SHA-256'):
        queue._checkpoint(tmp_path, identity, identity.keys(), 1, deadline)


def test_probe_needs_both_assigned_ranks_to_report_success(tmp_path):
    probe = queue.PROBES[0]
    devices = ['GPU-a', 'GPU-b']
    reports = [dict(rank=rank, probe=probe, passed=True, devices=[{'uuid': d} for d in devices],
                    optional={probe: {'passed': rank == 0}}) for rank in range(2)]
    for report in reports:
        atomic_json(tmp_path / f"rank-{report['rank']}.json", report)
    with pytest.raises(ValueError, match='assigned rank 1'):
        queue._probe_reports(tmp_path, probe, devices)
    reports[1]['optional'][probe]['passed'] = True
    atomic_json(tmp_path / 'rank-1.json', reports[1])
    assert queue._probe_reports(tmp_path, probe, devices) == []


def test_owt_resolution_prefers_direct_directory_and_verifies_parent_layout(tmp_path, monkeypatch):
    owt = tmp_path / 'owt'
    owt.mkdir()
    atomic_json(owt / 'manifest.json', {'frozen': True})
    seen = []
    monkeypatch.setattr(queue, 'verify_manifest', seen.append)
    assert queue._owt(owt) == queue._owt(tmp_path)
    assert seen == [owt.resolve(), owt.resolve()]


def test_cuda_acceptance_rejects_required_skip_even_if_pytest_succeeds():
    uuids = ['GPU-a', 'GPU-b']
    node = 'tests/test_sm80.py::test_required'
    completed = dict.fromkeys(('setup', 'call', 'teardown'), 'passed')
    report = dict(exit_code=0, missing=[], devices=[{'uuid': uuid} for uuid in uuids],
                  outcomes={node: completed})
    assert queue._cuda_report_passes(report, uuids)
    assert not queue._cuda_report_passes(report | {'outcomes': {node: {'setup': 'skipped', 'teardown': 'passed'}}},
                                         uuids)
    assert not queue._cuda_report_passes(report | {'missing': ['tests/test_second.py']}, uuids)


@pytest.mark.skipif(sys.platform != 'linux', reason='uses Linux mount flags')
def test_cache_requires_executable_mount_without_initializing_queue(tmp_path, monkeypatch):
    root = tmp_path / 'queue'
    root.mkdir()
    monkeypatch.delenv('TRITON_CACHE_DIR', raising=False)
    statvfs = queue.os.statvfs
    monkeypatch.setattr(queue.os, 'statvfs', lambda p: SimpleNamespace(
        f_flag=queue.os.ST_NOEXEC) if p == root else statvfs(p))
    with pytest.raises(ValueError, match='executable mount'):
        queue._triton_cache(root)
    cache = tmp_path / 'disk-cache'
    monkeypatch.setenv('TRITON_CACHE_DIR', str(cache))
    assert queue._triton_cache(root) == cache
    assert not any(root.iterdir())


def test_strict_preview_preserves_coverage_and_caps_all_phases(tmp_path, capsys):
    root = tmp_path / 'not-created'
    assert queue.main(['--profile', '8h-strict', '--root', str(root), '--data', str(root), '--preview']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert not root.exists()
    assert plan['hard_deadline_seconds'] == 28800 and plan['recovery_seconds'] == 1200
    assert plan['formal'] is False and plan['retry_enabled'] is False
    cal, d329, lr, combo, pair = [p['slots'] for p in plan['phases']]
    assert [(len(slots), sum(s['seconds'] for s in slots)) for slots in (cal, d329, lr, combo, pair)] == [
        (9, 2700), (32, 9600), (5, 4500), (4, 3600), (2, 7200)]
    assert [s['key'] for s in d329] == [s.key.replace('-240', '-150') for s in queue._research_slots()]
    assert [s['key'] for s in d329 if s['every'] == 45] == ['b0', 'tail_ema', 'tail_lawa', 'cosine']
    assert sum(s['every'] == 150 for s in d329) == 28
    assert {(s['seconds'], s['seed'], s['every']) for s in lr + combo} == {(900, 336, 300)}
    assert {(s['seconds'], s['seed'], s['every']) for s in pair} == {(3600, 337, 300)}


def test_strict_resume_pins_profile_original_deadline_and_disables_retry(tmp_path):
    clock = [50_000., 10_000.]
    wall, mono = lambda: clock[0], lambda: clock[1]
    supervisor = _new(tmp_path, wall, mono, profile='8h-strict')
    deadline = supervisor.deadline
    assert deadline == queue.Deadline(78_800., 38_800.)
    clock[:] = [49_000., 21_000.]
    resumed = _new(tmp_path, wall, mono, profile='8h-strict')
    assert resumed.deadline == deadline and resumed.remaining() == 17_800.
    slot = queue._phase_slots('d329', '8h-strict')[0]
    assert not resumed._can_retry(slot, {'status': 'timeout'}, deadline, 0)
    with pytest.raises(ValueError, match='original release'):
        _new(tmp_path, wall, mono)
    resumed.state['deadline_monotonic'] += 1
    resumed.save()
    with pytest.raises(ValueError, match='original profile budget'):
        _new(tmp_path, wall, mono, profile='8h-strict')


def test_legacy_state_without_profile_is_not_upgraded(tmp_path):
    old = _new(tmp_path)
    del old.state['identity']['profile'], old.state['identity']['budget_seconds']
    old.save()
    assert _new(tmp_path).deadline == old.deadline
    with pytest.raises(ValueError, match='original release'):
        _new(tmp_path, profile='8h-strict')


@pytest.mark.parametrize('failure,status', [
    ('cuda_acceptance', 'timeout'), ('ddp_rescreen_xl', 'xl_baseline_oom'),
    ('b0-150', 'nonfinite'), ('xl-lr-2e-04', 'incomplete_final_checkpoint'),
    ('xl-combo-a', 'oom'), ('xl-final-baseline', 'invalid_result'),
    ('xl-final-baseline', 'insufficient'),
])
def test_strict_campaign_stops_before_dispatching_next_slot(tmp_path, monkeypatch, failure, status):
    launched, skipped = [], []
    slots = queue._calibration_slots()[len(queue.GATES):]
    oom = slots[-1]
    layout = [list(queue._layout(s.preset)) for s in slots if s != oom]
    record = {'status': 'complete', 'terminal': {'loss': 3.}, 'median_step_seconds': 5.,
              'step_samples_seconds': [5.] * 5, 'peak_allocated_bytes_by_rank': [70, 70],
              'peak_reserved_bytes_by_rank': [80, 80], 'timing_seconds': {
                  'cold_start': 30., 'last_save': 30., 'last_validation': 60.}}

    def run_slot(slot, *_args, **_kwargs):
        launched.append(slot.key)
        meta = {'directory': f'jobs/{slot.key}/01', 'command': ['test-command']}
        if slot.key == failure and status == 'insufficient':
            return meta | record | {'last8': None}
        if slot.key == failure:
            return meta | {'status': status}
        assert slot != oom
        if slot.probe:
            return meta | {'status': 'passed', 'numeric_layouts': layout if slot.probe == 'ddp_rescreen_xl' else []}
        loss = 2. if slot.phase == 'xl_lr' and slot.preset.lr == 4e-4 else 3.
        return meta | record | {'terminal': {'loss': loss}}

    def skip(slot, reason):
        skipped.append((slot.key, reason))
        return {'directory': f'jobs/{slot.key}/01', 'status': reason}

    monkeypatch.setattr(queue, '_compare', lambda *_: None)
    supervisor = SimpleNamespace(profile='8h-strict', strict=True, root=tmp_path, deadline=queue.Deadline(28800, 28800),
                                 cal_deadline=queue.Deadline(2700, 2700),
                                 state_path=tmp_path / 'state.json', state={'devices': [{'bytes': 100}] * 2, 'attempts': {}},
                                 run_slot=run_slot, skip=skip, save=lambda: None, remaining=lambda: 10_000,
                                 _storage_need=lambda s: 1)
    assert queue._campaign(supervisor) == ('incomplete' if status == 'insufficient' else 'stopped')
    assert launched[-1] == failure and oom.key not in launched
    if failure not in queue.GATES:
        assert skipped == [(oom.key, 'probe_capacity_oom')]
    result = json.loads((tmp_path / 'summary.json').read_text())
    if status == 'insufficient':
        assert result['xl_pair']['status'] == 'insufficient' and 'winner' not in result['xl_pair']
        return
    assert result['stop']['slot'] == failure and result['stop']['status'] == status
    assert result['stop']['stderr'].endswith(f'jobs/{failure}/01/stderr.log')


def test_strict_metrics_reject_bad_validation_or_unpublished_checkpoint():
    point = _point(1, terminal=True) | {'lr': .001, 'grad_norm': 1., 'validation_seconds': 10.}
    train = {'kind': 'train', 'event_id': 0, 'step': 1, 'tokens': point['tokens'], 'elapsed_seconds': 30.,
             'loss': 4., 'grad_norm': 1., 'lr': .001, 'step_seconds': 5.}
    valid = point | {'kind': 'valid', 'event_id': 1}
    result = _result(point) | {'published_checkpoint_step': 1, 'validation_count': 1,
                               'timing_seconds': dict.fromkeys(('cold_start', 'train', 'validation', 'save',
                                                                'last_step', 'last_validation', 'last_save'), 1.)}
    queue._check_strict_metrics(result, [train, valid], 100)
    assert queue._tail_score(result, 100) is None
    for faulty in ({'grad_norm': float('nan')}, {'tokens': 512}, {'elapsed_seconds': 101.}, {'step': 2}):
        with pytest.raises(ValueError):
            queue._check_strict_metrics(result, [train, valid | faulty], 100)
    with pytest.raises(ValueError, match='checkpoint disagree'):
        queue._check_strict_metrics(result | {'published_checkpoint_step': 0}, [train, valid], 100)
