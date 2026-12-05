import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from a3 import tracking


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    for name in ('SWANLAB_API_KEY', 'SWANDB_KEY', 'SWANLAB_MODE'):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def test_default_swanlab_uses_home_alias_and_preserves_local_metrics(home, monkeypatch):
    key = 'test-key with punctuation # $'
    (home / '.env').write_text(f'export SWANDB_KEY="{key}"\nUNRELATED=unread\n', encoding='utf-8')
    calls, events = [], []
    run = SimpleNamespace(mode='online', url='https://swanlab.cn/test/lmfs-assignment3/runs/example',
                          log=lambda payload, step: events.append((step, payload)),
                          finish=lambda: calls.append('finished'))

    def login(*, api_key, save):
        assert api_key == key and save is False
        return True

    def start(**kwargs):
        assert 'api_key' not in kwargs and key not in repr(kwargs)
        calls.append(kwargs)
        return run

    monkeypatch.setitem(sys.modules, 'swanlab', SimpleNamespace(login=login, init=start))
    writer = tracking.init_tracking(home, config={'layers': 4}, owner='workspace')
    tracking.log_training_metrics(writer, 1, 1., loss=4., diagnostic={'sample': 1})
    tracking.log_validation_metrics(writer, 1, 2., loss=3., shape=[256, 4096])
    tracking.finish_tracking(writer)
    assert calls[0]['mode'] == 'online' and calls[0]['workspace'] == 'workspace'
    assert calls[0]['log_dir'] == str(home / 'swanlog') and calls[1] == 'finished'
    assert writer['url'] == run.url and [step for step, _ in events] == [0, 1]
    assert events[0][1]['train/loss'] == 4. and events[1][1]['valid/loss'] == 3.
    assert 'valid/shape' not in events[1][1]
    text = (home / 'metrics.jsonl').read_text(encoding='utf-8')
    assert key not in text and json.loads(text.splitlines()[1])['shape'] == [256, 4096]


def test_swanlab_without_credentials_records_offline_without_login(home, monkeypatch):
    modes = []

    class OfflineRun:
        mode = 'offline'

        @property
        def url(self):
            raise ValueError('The real SDK does not expose a URL in offline mode')

    monkeypatch.setitem(sys.modules, 'swanlab', SimpleNamespace(
        init=lambda **kwargs: modes.append(kwargs['mode']) or OfflineRun()))
    writer = tracking.init_tracking(home, config={})
    assert modes == ['offline'] and isinstance(writer['remote'], OfflineRun) and writer['url'] is None
    with pytest.raises(RuntimeError, match='swanlab initialization failed'):
        tracking.init_tracking(home, config={}, required=True)
    assert modes == ['offline']


def test_swanlab_check_and_offline_sync_use_process_key_before_dotenv(home, monkeypatch):
    (home / '.env').write_text('SWANDB_KEY=file-key\n', encoding='utf-8')
    monkeypatch.setenv('SWANLAB_API_KEY', 'process-key')
    calls = []

    def api(*, api_key):
        calls.append(('check', api_key))
        return SimpleNamespace(user=lambda: SimpleNamespace(json=lambda: {'account': 'test'}))

    def login(*, api_key, save):
        calls.append(('login', api_key, save))
        return True

    monkeypatch.setitem(sys.modules, 'swanlab', SimpleNamespace(
        Api=api, login=login, sync=lambda path: calls.append(('sync', path))))
    tracking.check_swanlab()
    tracking.sync_swanlab(home)
    assert calls == [('check', 'process-key'), ('login', 'process-key', False), ('sync', home)]
