import errno
import json
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from a3.train import checkpoint


def _same_error(exc_type, match, call):
    with pytest.raises(exc_type, match=match) as exc:
        call()
    errors = [None, None]
    dist.all_gather_object(errors, str(exc.value))
    assert errors[0] == errors[1]


def _checkpoint_worker(rank, run, store_path):
    store = dist.FileStore(store_path, 2)
    dist.init_process_group('gloo', store=store, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        checkpoints = checkpoint.Checkpoints(run, {'run': 'transaction-test'})

        def save(step):
            return checkpoints.save(step, {'step': step, 'payload': torch.tensor([rank, step])})

        previous, current = save(1), save(2)
        pointer = checkpoints.root / 'current.json'
        published = pointer.read_bytes()
        untouched = checkpoints.root / 'unrelated'
        if rank == 0:
            untouched.mkdir()
            (untouched / 'sentinel').write_bytes(b'keep')
        dist.barrier()

        def assert_prior_intact():
            assert pointer.read_bytes() == published
            assert set(checkpoints.root.iterdir()) == {previous.parent, current.parent, pointer, untouched}
            assert (untouched / 'sentinel').read_bytes() == b'keep'
            for path, step in ((None, 2), (previous, 1)):
                state = checkpoints.load(path)
                assert state['step'] == step
                assert state['payload'].tolist() == [rank, step]

        def disk_full(state, output):
            output.write(b'partial shard')
            raise OSError(errno.ENOSPC, 'injected shard write failure')

        with pytest.MonkeyPatch.context() as patch:
            if rank == 1:
                patch.setattr(torch, 'save', disk_full)
            _same_error(RuntimeError, 'Checkpoint shard write failed: .*injected shard write failure', lambda: save(3))
        assert_prior_intact()

        original_replace = checkpoint.os.replace

        def fail_publish(source, destination):
            if Path(destination) == pointer:
                raise OSError(errno.ENOSPC, 'injected pointer publication failure')
            original_replace(source, destination)

        with pytest.MonkeyPatch.context() as patch:
            if rank == 0:
                patch.setattr(checkpoint.os, 'replace', fail_publish)
            _same_error(RuntimeError, 'Checkpoint manifest publication failed: .*injected pointer', lambda: save(3))
        assert_prior_intact()

        manifest = json.loads(current.read_text(encoding='utf-8'))
        original_read = Path.read_text
        corruptions = (
            (pointer, '{', 'JSONDecodeError'),
            (pointer, json.dumps({'generation': '../outside', 'previous': None}), 'Invalid checkpoint pointer'),
            (current, json.dumps({**manifest, 'shards': manifest['shards'][:1]}), 'Invalid checkpoint shard table'),
            (current, json.dumps({**manifest, 'shards': [manifest['shards'][0], []]}), 'Invalid checkpoint shard record'),
        )
        for path, text, match in corruptions:
            def read(path_read, *args, **kwargs):
                return text if path_read == path else original_read(path_read, *args, **kwargs)

            with pytest.MonkeyPatch.context() as patch:
                if rank == 1:
                    patch.setattr(Path, 'read_text', read)
                _same_error(ValueError, f'Checkpoint rejected: .*{match}', checkpoints.load)

        _same_error(ValueError, 'ranks selected different generations',
                    lambda: checkpoints.load(previous if rank else current))

        newest = save(3)
        assert checkpoints.load()['step'] == 3
        assert checkpoints.load(current)['step'] == 2
        assert json.loads(pointer.read_text(encoding='utf-8')) == {
            'generation': newest.parent.name, 'previous': current.parent.name,
        }
        assert not previous.parent.exists()
    finally:
        dist.destroy_process_group()


def test_rank_local_checkpoint_failures_preserve_published_generations(tmp_path):
    mp.spawn(_checkpoint_worker, args=(str(tmp_path), str(tmp_path / 'checkpoint-store')), nprocs=2)


def test_code_identity_covers_release_queue_scripts(tmp_path, monkeypatch):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    queue = scripts / 'ddp_rescreen.py'
    queue.write_text('BUDGET_SECONDS = 43200\n', encoding='utf-8')
    monkeypatch.setattr(checkpoint, '__file__', str(tmp_path / 'train' / 'checkpoint.py'))
    original = checkpoint.code_identity()
    queue.write_text('BUDGET_SECONDS = 39600\n', encoding='utf-8')
    assert checkpoint.code_identity() != original
