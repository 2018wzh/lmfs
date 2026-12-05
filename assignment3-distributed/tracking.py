import json
import logging
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_LOGGER = 'swanlab'
DEFAULT_PROJECT = 'lmfs-assignment3'
LOGGERS = (DEFAULT_LOGGER, 'wandb', 'local')


def _swanlab_key():
    for name in ('SWANLAB_API_KEY', 'SWANDB_KEY'):
        if value := os.environ.get(name):
            return value
    path = Path.home() / '.env'
    if not path.is_file():
        return None
    from dotenv import dotenv_values

    values = dotenv_values(path, interpolate=False, encoding='utf-8-sig')
    return values.get('SWANLAB_API_KEY') or values.get('SWANDB_KEY')


def _login_swanlab(swanlab, key):
    if not key:
        raise ValueError('SwanLab needs SWANLAB_API_KEY or SWANDB_KEY in ~/.env')
    if not swanlab.login(api_key=key, save=False):
        raise ValueError('SwanLab authentication failed')


def _swanlab_run(writer, config, workspace, required):
    import swanlab

    mode = os.environ.get('SWANLAB_MODE', 'online')
    mode = 'online' if mode == 'cloud' else mode
    if required and mode != 'online':
        raise ValueError('Formal SwanLab logging requires online mode')
    if mode == 'online':
        key = _swanlab_key()
        if not key and not required:
            mode = 'offline'
        else:
            _login_swanlab(swanlab, key)
    run_dir = writer['run_dir']
    return swanlab.init(id=writer['run_id'], resume='allow', mode=mode,
                        on_online_error='raise' if required else 'offline', project=writer['project'],
                        workspace=workspace, name=run_dir.name, config=config, log_dir=str(run_dir / 'swanlog'))


def _wandb_run(writer, config, entity):
    import wandb

    run_dir = writer['run_dir']
    return wandb.init(id=writer['run_id'], project=writer['project'], entity=entity, name=run_dir.name,
                     config=config, resume='allow', dir=str(run_dir))


def check_swanlab():
    import swanlab

    if not (key := _swanlab_key()):
        raise ValueError('SwanLab needs SWANLAB_API_KEY or SWANDB_KEY in ~/.env')
    swanlab.Api(api_key=key).user().json()


def sync_swanlab(logdir):
    import swanlab

    if not Path(logdir).is_dir():
        raise ValueError('Supply an existing SwanLab run directory under swanlog/')
    _login_swanlab(swanlab, _swanlab_key())
    swanlab.sync(logdir)



def verify_wandb_run(reference, *, project, entity=None):
    """Resolve an already uploaded run in the target project under the active account."""
    import wandb

    path = reference.split('/')
    if (len(path) != 3 or not all(path) or path[1] != project
            or (entity is not None and path[0] != entity)):
        raise ValueError(f'Use entity/{project}/run_id for the verified W&B run')
    api = wandb.Api(timeout=10)
    remote = api.run(reference)
    url = remote.url
    if not isinstance(url, str) or not url.startswith('https://'):
        raise ValueError('W&B did not return an HTTPS run URL')
    return path[0], url


def init_tracking(run_dir, *, config, provider=DEFAULT_LOGGER, project=DEFAULT_PROJECT,
                  owner=None, run_id=None, required=False):
    if provider not in LOGGERS:
        raise ValueError(f'Unknown logging provider: {provider}')
    run_dir = Path(run_dir)
    event_id = 0
    branch_id = 0
    metrics = run_dir / 'metrics.jsonl'
    if metrics.is_file():
        with metrics.open(encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                event_id = max(event_id, row['event_id'] + 1)
                branch_id = row.get('branch_id', branch_id)
    writer = {
        'run_id': run_id or secrets.token_hex(4), 'url': None, 'run_dir': run_dir,
        'provider': provider, 'next_event': event_id, 'project': project, 'owner': owner,
        'path': metrics, 'remote': None, 'branch_id': branch_id,
    }
    if provider != 'local':
        try:
            if provider == 'swanlab':
                writer['remote'] = _swanlab_run(writer, config, owner, required)
                if writer['remote'].mode == 'online':
                    writer['url'] = writer['remote'].url
            else:
                writer['remote'] = _wandb_run(writer, config, owner)
                writer['url'] = writer['remote'].get_url()
            if required and not writer['url']:
                raise RuntimeError(f'Formal {provider} run has no online URL')
        except Exception as exc:
            finish_tracking(writer)
            writer['remote'] = None
            if required:
                raise RuntimeError(f'{provider} initialization failed ({type(exc).__name__})') from None
            logging.warning('%s initialization failed (%s); metric events remain local',
                            provider, type(exc).__name__)
    return writer


def _record(writer, kind, step, elapsed, values):
    event = writer['next_event']
    writer['next_event'] += 1
    data = {'kind': kind, 'event_id': event, 'run_id': writer['run_id'], 'step': step,
            'branch_id': writer['branch_id'], 'utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': elapsed, **values}
    with writer['path'].open('a', encoding='utf-8') as f:
        f.write(json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n')
    if writer['remote'] is not None:
        try:
            payload = (data if writer['provider'] == 'wandb' else
                       {f'{kind}/{k}': v for k, v in data.items() if type(v) in (int, float)})
            writer['remote'].log(payload, step=event)
        except Exception as exc:
            logging.warning('%s event %d not synced (%s)', writer['provider'], event, type(exc).__name__)
    return data


def log_resume_metrics(writer, step, elapsed, *, parent_validation, checkpoint):
    writer['branch_id'] = writer['next_event']
    return _record(writer, 'branch', step, elapsed, {
        'parent_checkpoint_step': step, 'parent_validation': parent_validation, 'checkpoint': checkpoint,
    })


def log_training_metrics(writer, step, elapsed, **values):
    return _record(writer, 'train', step, elapsed, values)


def log_validation_metrics(writer, step, elapsed, **values):
    return _record(writer, 'valid', step, elapsed, values)


def finish_tracking(writer):
    if writer is not None and writer['remote'] is not None:
        try:
            writer['remote'].finish()
        except Exception as exc:
            logging.warning('%s finish failed (%s)', writer['provider'], type(exc).__name__)


def sync_wandb_metrics(run_dir):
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
