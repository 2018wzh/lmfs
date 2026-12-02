import json
import logging
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path


def init_wandb(run_dir, *, config, enabled, project='lmfs-assignment3', entity=None, run_id=None):
    run_dir = Path(run_dir)
    event_id = 0
    metrics = run_dir / 'metrics.jsonl'
    if metrics.is_file():
        with metrics.open(encoding='utf-8') as f:
            for line in f:
                event_id = max(event_id, json.loads(line)['event_id'] + 1)
    writer = {
        'run_id': run_id or secrets.token_hex(4), 'url': None, 'run_dir': run_dir,
        'enabled': enabled, 'next_event': event_id, 'project': project, 'entity': entity,
        'path': metrics, 'wandb': None,
    }
    if enabled:
        os.environ.setdefault('WANDB_DIR', str(run_dir))
        try:
            import wandb

            writer['wandb'] = wandb.init(id=writer['run_id'], project=project, entity=entity, name=run_dir.name,
                                         config=config, resume='allow', dir=str(run_dir))
            writer['url'] = writer['wandb'].get_url()
        except Exception as exc:
            logging.warning('W&B initialization failed; metric events remain local: %s', exc)
    return writer


def _record(writer, kind, step, elapsed, values):
    event = writer['next_event']
    writer['next_event'] += 1
    data = {'kind': kind, 'event_id': event, 'run_id': writer['run_id'], 'step': step,
            'utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': elapsed, **values}
    with writer['path'].open('a', encoding='utf-8') as f:
        f.write(json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n')
    if writer['wandb'] is not None:
        try:
            writer['wandb'].log(data, step=event)
        except Exception as exc:
            logging.warning('W&B event %d not synced: %s', event, exc)
    return data


def log_training_metrics(writer, step, elapsed, **values):
    return _record(writer, 'train', step, elapsed, values)


def log_validation_metrics(writer, step, elapsed, **values):
    return _record(writer, 'valid', step, elapsed, values)


def finish_wandb(writer):
    if writer is not None and writer['wandb'] is not None:
        try:
            writer['wandb'].finish()
        except Exception as exc:
            logging.warning('W&B finish failed: %s', exc)


def sync_metrics(run_dir):
    import wandb

    run_dir = Path(run_dir)
    settings = json.loads((run_dir / 'run.json').read_text(encoding='utf-8'))
    state = settings['wandb']
    group = state['project'] if not state['entity'] else f"{state['entity']}/{state['project']}"
    try:
        remote = wandb.Api().run(f"{group}/{state['run_id']}")
        committed = {row['event_id'] for row in remote.scan_history(keys=['event_id'])}
    except wandb.errors.CommError as exc:
        # A missing run can be created. Authentication/connection failures must
        # not cause replay against an unverified remote event history.
        if 'Could not find run' not in str(exc):
            raise
        committed = set()
    with wandb.init(id=state['run_id'], project=state['project'], entity=state['entity'],
                    name=run_dir.name, resume='allow', dir=str(run_dir)) as run:
        with (run_dir / 'metrics.jsonl').open(encoding='utf-8') as f:
            for line in f:
                event = json.loads(line)
                if event['event_id'] not in committed:
                    run.log(event)
        return run.get_url()
