import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from a3 import export


def test_snapshot_and_manifest_come_from_one_read(tmp_path, monkeypatch):
    path = Path(export.__file__).with_name('segments.py')
    read = Path.read_bytes
    original = read(path)
    modified = original + b'\nSENTINEL_NEW_SOURCE = True\n'

    def change_after_first_read(self):
        if self == path:
            change_after_first_read.calls += 1
            return original if change_after_first_read.calls == 1 else modified
        return read(self)

    change_after_first_read.calls = 0
    monkeypatch.setattr(Path, 'read_bytes', change_after_first_read)
    out, _ = export.export_submission(group='test', policy='ieee', out=tmp_path / 's.py')
    manifest = json.loads(out.with_suffix('.manifest.json').read_text(encoding='utf-8'))
    assert change_after_first_read.calls == 1
    assert manifest['sources']['segments'] == hashlib.sha256(original).hexdigest()
    assert b'SENTINEL_NEW_SOURCE' not in out.read_bytes()


def test_publication_failure_restores_previous_verified_pair(tmp_path, monkeypatch):
    out, old = export.export_submission(group='first', policy='ieee', out=tmp_path / 's.py')
    dest = out.with_suffix('.manifest.json')
    prior = dest.read_bytes()
    replace = export.os.replace

    def fail_manifest(src, dst):
        if Path(dst) == dest:
            raise OSError('cannot publish manifest')
        replace(src, dst)

    monkeypatch.setattr(export.os, 'replace', fail_manifest)
    with pytest.raises(OSError, match='cannot publish manifest'):
        export.export_submission(group='second', policy='ieee', out=out)
    assert dest.read_bytes() == prior
    assert export.verified_submission(out) == (out, old)


def test_concurrent_writers_and_immutable_pointer_validation(tmp_path):
    out = tmp_path / 'concurrent.py'
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(export.export_submission, group=g, policy='ieee', out=out) for g in ('left', 'right')]
        results = [job.result() for job in jobs]
    assert export.verified_submission(out) in results
    pointer, digest = export.publish_submission(tmp_path / 'published', group='test', policy='ieee')
    source, actual = export.verified_submission(pointer)
    assert actual == digest
    with source.open('ab') as f:
        f.write(b'\n')
    with pytest.raises(ValueError, match='do not match'):
        export.verified_submission(pointer)
