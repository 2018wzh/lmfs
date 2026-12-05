import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

if __package__:
    from .audit_no_nn_f import SOURCES, audit
else:
    from audit_no_nn_f import SOURCES, audit

BUDGET, INTERVAL = 28800, 900
SLOTS = BUDGET // INTERVAL
SAMPLES, SEQUENCE, WORLD_SIZE, UPDATE_TOKENS = 256, 4096, 2, 65536
INPUT_ERRORS = (OSError, ValueError, OverflowError, RecursionError)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _number(row, key, minimum=0):
    value = row.get(key)
    _require(type(value) in (int, float) and math.isfinite(value) and value >= minimum,
             f'{key} must be finite and >= {minimum}')
    return value


def _integer(row, key, minimum=1):
    value = row.get(key)
    _require(type(value) is int and value >= minimum, f'{key} must be an integer >= {minimum}')
    return value


def _object(pairs):
    data = {}
    for key, value in pairs:
        _require(key not in data, f'duplicate JSON key: {key}')
        data[key] = value
    return data


def _reject_constant(key):
    raise ValueError(f'nonstandard JSON number: {key}')


def _decode(text):
    row = json.loads(text, object_pairs_hook=_object, parse_constant=_reject_constant)
    _require(isinstance(row, dict), 'expected a JSON object')
    return row


def _local(path):
    _require(path.resolve(strict=True) == path and path.is_file(), f'not a regular local file: {path}')
    return path


def _read(path):
    return _decode(_local(path).read_text(encoding='utf-8'))


def _timestamp(row):
    value = row.get('utc')
    _require(isinstance(value, str) and 'T' in value, 'utc must be an ISO 8601 timestamp')
    stamp = datetime.fromisoformat(value)
    _require(stamp.utcoffset() == timedelta(0), 'utc must specify UTC')
    return stamp.timestamp()


def _check_result(result):
    _require(result.get('status') == 'complete', 'result status is not complete')
    _require(_integer(result, 'budget_seconds') == BUDGET
             and _integer(result, 'valid_every_seconds') == INTERVAL, 'incorrect formal schedule')
    start = _number(result, 'start_utc', 1)
    end = _number(result, 'end_utc', start)
    published = _number(result, 'published_utc', start)
    elapsed = _number(result, 'elapsed')
    _require(published <= end <= start + BUDGET and elapsed <= BUDGET and end - start <= elapsed + .001,
             'result or checkpoint publication is inconsistent with the formal budget')
    _require(end >= start + INTERVAL * (SLOTS - 1) and elapsed >= INTERVAL * (SLOTS - 1),
             'run ended before the terminal window')
    run_id = result.get('run_id')
    _require(isinstance(run_id, str) and bool(run_id.strip()), 'missing run_id')
    step = _integer(result, 'step')
    _require(_integer(result, 'terminal_checkpoint_step') == step, 'terminal checkpoint step differs from result')
    _require(_integer(result, 'tokens') == step * UPDATE_TOKENS, 'result token total differs from update count')
    _require(_integer(result, 'validation_count') == SLOTS, 'incorrect result validation count')
    _number(result, 'last8_mean')


def _check_validation(row, elapsed, previous_end):
    slot = _integer(row, 'slot')
    _require(slot <= SLOTS, f'invalid validation slot {slot}')
    start = _number(row, 'start_elapsed')
    lower, upper = min(slot, SLOTS - 1) * INTERVAL, min(slot + 1, SLOTS) * INTERVAL
    _require(lower <= start < elapsed < upper and start >= previous_end,
             f'slot {slot} starts or ends outside its window [{lower}, {upper}), or overlaps an earlier event')
    _require(row.get('terminal') is (slot == SLOTS), f'incorrect terminal flag for slot {slot}')
    _require(row.get('weight_source') == 'raw', f'slot {slot} did not validate raw weights')
    shape, ranks = row.get('shape'), row.get('rank_shapes')

    def shape_is(value, rows):
        return isinstance(value, list) and all(type(x) is int for x in value) and value == [rows, SEQUENCE]

    _require(shape_is(shape, SAMPLES) and isinstance(ranks, list) and len(ranks) == WORLD_SIZE
             and all(shape_is(rank, SAMPLES // WORLD_SIZE) for rank in ranks), f'incorrect shape for slot {slot}')
    count = _integer(row, 'count')
    _require(count == SAMPLES * SEQUENCE, f'incorrect token denominator for slot {slot}')
    total, loss = _number(row, 'nll_sum'), _number(row, 'loss')
    _require(total > 0 and loss == total / count, f'incorrect NLL for slot {slot}')
    return slot


def _check_metrics(path, result, report):
    slots = {}
    errors = report['errors']
    last_id = None
    last_step = last_valid_step = 0
    last_elapsed = last_utc = 0
    with _local(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = _decode(line)
                event_id = _integer(row, 'event_id', 0)
                _require(event_id in (0, 1) if last_id is None else event_id == last_id + 1,
                         'noncontiguous event_id')
                last_id = event_id
                _require(row.get('run_id') == result.get('run_id') and result.get('run_id'), 'foreign run_id')
                utc = _timestamp(row)
                elapsed = _number(row, 'elapsed')
                start_utc = _number(result, 'start_utc', 1)
                end_utc = _number(result, 'end_utc', start_utc)
                _require(last_elapsed <= elapsed <= BUDGET and elapsed <= _number(result, 'elapsed')
                         and max(last_utc, start_utc) <= utc <= min(end_utc, start_utc + BUDGET),
                         'metric timestamps are unordered or outside the run')
                _require(SLOTS not in slots, 'metric written after terminal validation')
                step = _integer(row, 'step')
                tokens = _integer(row, 'tokens')
                _require(tokens == step * UPDATE_TOKENS, 'token total differs from update count')
                if row.get('phase') == 'train':
                    _require(step == last_step + 1, 'noncontiguous training step')
                    _number(row, 'loss')
                    _number(row, 'grad_norm')
                    _number(row, 'lr')
                    _require(_number(row, 'step_seconds') > 0, 'nonpositive update duration')
                    last_step = step
                elif row.get('phase') == 'valid':
                    _require(last_valid_step < step == last_step, 'validation does not follow a new completed step')
                    slot = _check_validation(row, elapsed, last_elapsed)
                    _require(slot not in slots and slot > max(slots, default=0), 'duplicate or unordered validation slot')
                    slots[slot] = row
                    last_valid_step = step
                else:
                    raise ValueError('phase must be train or valid')
                last_elapsed, last_utc = elapsed, utc
            except INPUT_ERRORS as exc:
                if len(errors) < 32:
                    errors.append(f'{path.name}:{number}: {exc}')
    report['missing_slots'] = sorted(set(range(1, SLOTS + 1)) - slots.keys())
    if report['missing_slots']:
        errors.append('missing valid slot(s)')
    if last_step != result.get('step') or last_valid_step != result.get('terminal_checkpoint_step'):
        errors.append('final training and validation steps do not match the result and terminal checkpoint')
    if not report['missing_slots']:
        tail = [slots[slot] for slot in range(SLOTS - 7, SLOTS + 1)]
        score = math.fsum(row['loss'] for row in tail) / 8
        report['last8'] = [{key: row[key] for key in ('slot', 'step', 'elapsed', 'loss')} for row in tail]
        report['last8_mean'] = score
        if f'{score:.6f}' != f'{_number(result, "last8_mean"):.6f}':
            errors.append('last8 mean differs from raw metrics')
        return _timestamp(tail[-1])
    return None


def _check_checkpoint(run, result, terminal_utc):
    root = run / 'checkpoints'
    pointer_path = root / 'current.json'
    pointer = _read(pointer_path)
    generation = pointer.get('generation')
    _require(isinstance(generation, str) and re.fullmatch(r'[0-9]{12,}-[0-9]+', generation),
             'invalid checkpoint generation name')
    manifest_path = root / generation / 'manifest.json'
    manifest = _read(manifest_path)
    _require(manifest.get('generation') == generation, 'checkpoint generation does not match current pointer')
    step = _integer(manifest, 'step')
    _require(step == _integer(result, 'step') == _integer(result, 'terminal_checkpoint_step')
             and generation.split('-')[0] == f'{step:012d}',
             'current pointer does not refer to the terminal checkpoint')
    _require(manifest.get('run_id') == result.get('run_id') and result.get('run_id') is not None,
             'checkpoint run_id differs from result')
    _require(manifest.get('code_sha256') == result.get('code_sha256'), 'checkpoint code SHA-256 differs from result')
    committed = _number(manifest, 'committed_utc', _number(result, 'start_utc', 1))
    _require(terminal_utc is None or terminal_utc <= committed, 'checkpoint committed before terminal validation')
    _require(committed <= _number(result, 'published_utc') <= result['start_utc'] + BUDGET,
             'checkpoint committed or published after the budget')
    shards = manifest.get('shards')
    _require(isinstance(shards, list) and len(shards) == WORLD_SIZE, 'expected two checkpoint shard records')
    for rank, record in enumerate(shards):
        name = f'rank-{rank}.pt'
        _require(isinstance(record, dict) and record.get('file') == name, f'expected shard record for {name}')
        path = _local(manifest_path.parent / name)
        _require(path.stat().st_size == _integer(record, 'bytes'), f'checkpoint byte count mismatch: {name}')
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        _require(digest == record.get('sha256'), f'checkpoint SHA-256 mismatch: {name}')
    _require(_read(pointer_path) == pointer, 'checkpoint pointer changed during verification')
    return {'manifest': str(manifest_path), 'generation': generation, 'step': step, 'committed_utc': committed,
            'shards': [{k: record[k] for k in ('file', 'bytes', 'sha256')} for record in shards]}


def verify(run, code, *, freeze=None):
    run = Path(run).resolve()
    report = {'passed': False, 'scope': 'local_artifacts', 'errors': [], 'missing_slots': list(range(1, SLOTS + 1)),
              'run': str(run), 'metrics': str(run / 'metrics.jsonl')}
    errors = report['errors']
    try:
        result = _read(run / 'result.json')
    except INPUT_ERRORS as exc:
        errors.append(f'result.json: {exc}')
        result = {}
    else:
        try:
            _check_result(result)
            report.update({key: result[key] for key in ('run_id', 'step', 'tokens', 'start_utc', 'end_utc',
                                                        'elapsed', 'published_utc')})
        except INPUT_ERRORS as exc:
            errors.append(f'result.json: {exc}')
    terminal_utc = None
    try:
        terminal_utc = _check_metrics(run / 'metrics.jsonl', result, report)
    except INPUT_ERRORS as exc:
        errors.append(f'metrics.jsonl: {exc}')
    try:
        report['checkpoint'] = _check_checkpoint(run, result, terminal_utc)
    except INPUT_ERRORS as exc:
        errors.append(f'checkpoint: {exc}')
    report['audit'] = audit(code)
    if not report['audit']['passed']:
        errors.append('source audit failed')
    files = report['audit']['files']
    if files.keys() != SOURCES:
        errors.append('expected exactly the six flat submission sources')
    if result.get('code_sha256') != files:
        errors.append('result code SHA-256 mapping does not match the audited files')
    if freeze is not None:
        try:
            _require(_read(Path(freeze).absolute()) == files, 'frozen code SHA-256 does not match the audited files')
        except INPUT_ERRORS as exc:
            errors.append(f'freeze: {exc}')
    report['passed'] = not errors
    return report


def _publish(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.part')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description='Verify formal run artifacts locally.')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--code', type=Path, required=True)
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.run, args.code, freeze=args.freeze)
    try:
        _publish(args.out, report)
    except OSError as exc:
        print(f'{args.out}: {exc}', file=sys.stderr)
        return 1
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
