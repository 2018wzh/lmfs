import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest

from a3 import assets
from a3.assets import StoredArrays, atomic_json, fingerprint, official_arrays
from a3.owt import (EOS, FILES, SCHEMA, SEED, SEQ, SOURCE_SHA, TOKENIZER, TOKENIZER_SHA, VALID_NUM, VOCAB,
                    SlotSampler, document_ids, encode_file, load_tokenizer, validation_offsets, verify_manifest)


@pytest.mark.parametrize('payload', [b'', bytes(range(256)) * 8192 + b'tail'], ids=['empty', 'two-blocks-and-tail'])
def test_sha256_streams_blocks_and_tail(tmp_path, payload):
    path = tmp_path / 'blob'
    path.write_bytes(payload)
    assert assets.sha256(path) == hashlib.sha256(payload).hexdigest()


def test_contract_uses_packaged_pdf_from_other_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(assets, 'NPZ_FILES', {})
    report = json.loads(assets.contract(tmp_path).read_text(encoding='utf-8'))
    assert report['pdf']['sha256'] == assets.PDF_SHA256
    wrong = tmp_path / 'wrong.pdf'
    wrong.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        assets.contract(tmp_path, pdf=wrong)


def test_stored_zip64_and_shape(tmp_path):
    path = tmp_path / 'test.npz'
    x = np.arange(24, dtype='<f4').reshape(6, 4)
    with zipfile.ZipFile(path, 'w', allowZip64=True) as z:
        with z.open('x.npy', 'w', force_zip64=True) as member:
            np.lib.format.write_array(member, x)
    archive = StoredArrays(path, {'x': x.shape})
    np.testing.assert_array_equal(archive['x'], x)
    with pytest.raises(ValueError, match='unexpected NPZ keys'):
        StoredArrays(path, {'y': x.shape})
    with pytest.raises(ValueError, match='invalid shape'):
        StoredArrays(path, {'x': (4, 6)})
    path.rename(tmp_path / 'attention_block_fp32.npz')
    with pytest.raises(ValueError, match='size or SHA-256'):
        official_arrays(tmp_path, 'tp')


def test_utf8_and_eos_across_read_blocks(tmp_path):
    a1 = Path(__file__).resolve().parents[2] / 'assignment1-basics'
    if not (a1 / TOKENIZER).is_file():
        pytest.skip('A1 tokenizer needed for streaming equivalence test')
    bpe = load_tokenizer(a1, a1 / TOKENIZER)
    text = '<|endoftext|>你好🙂\n\nA<|endoftext|><|endoftext|>終わり!'
    source = tmp_path / 'text.txt'
    source.write_bytes(text.encode('utf-8'))
    for block in (1, 5, 12, 17):
        output, eos_path = tmp_path / f'ids-{block}.npy', tmp_path / f'eos-{block}.npy'
        n = encode_file(bpe, source, output, eos_path, block_bytes=block)
        tokens = np.load(output)
        expected = np.array(bpe.encode(text))
        assert n == len(expected)
        np.testing.assert_array_equal(tokens, expected)
        eos = np.load(eos_path)
        np.testing.assert_array_equal(eos, np.flatnonzero(expected == 256))
        docs = document_ids(eos, 0, n)
        np.testing.assert_array_equal(docs, np.r_[0, (expected == 256).cumsum()[:-1]])
        np.testing.assert_array_equal(tokens[:-1], expected[:-1])
        np.testing.assert_array_equal(tokens[1:], expected[1:])


def test_validation_offsets_and_epoch_restart():
    with pytest.raises(ValueError, match='available 2'):
        validation_offsets(11, 4, 3)
    offsets = validation_offsets(4096 * 301 + 1)
    assert len(offsets) == len(np.unique(offsets)) == 256
    assert (offsets % 4096 == 0).all() and (offsets <= 4096 * 300).all()
    a, b = (SlotSampler(21, 4) for _ in range(2))
    serial = SlotSampler(21, 4)
    for _ in range(3):
        slots = np.r_[a.take(0, 2, 2), b.take(1, 2, 2)]
        np.testing.assert_array_equal(slots, serial.take(0, 1, 4))
    assert a.cursor == b.cursor == 12 and a.epoch == b.epoch == 2
    resumed = SlotSampler(21, 4, cursor=b.cursor)
    np.testing.assert_array_equal(resumed.take(1, 2, 2), b.take(1, 2, 2))


def test_cache_rejects_truncation_and_equal_size_corruption(tmp_path):
    project = Path(__file__).resolve().parents[1]
    candidates = (project / 'data/owt/tokenizer.json', project.parent / 'assignment1-basics' / TOKENIZER)
    source = next((p for p in candidates if p.is_file()), None)
    if source is None:
        pytest.skip('Official tokenizer needed to construct a verified manifest')
    shutil.copyfile(source, tmp_path / 'tokenizer.json')
    for name in FILES[1:]:
        np.save(tmp_path / name, np.arange(5, dtype='<i8'))
    atomic_json(tmp_path / 'manifest.json', {
        'schema': SCHEMA, 'seed': SEED, 'sequence': SEQ, 'samples': VALID_NUM, 'vocab': VOCAB, 'eos': EOS,
        'tokenizer_source': {'sha256': TOKENIZER_SHA},
        'sources': {k: {'sha256': v} for k, v in SOURCE_SHA.items()},
        'files': {k: fingerprint(tmp_path / k) for k in FILES},
    })
    verify_manifest(tmp_path)
    target = tmp_path / 'valid.npy'
    original = target.read_bytes()
    for corrupted in (original[:-8], original[:-1] + bytes([original[-1] ^ 1])):
        target.write_bytes(corrupted)
        with pytest.raises(ValueError, match='valid.npy: cached size or SHA-256 mismatch'):
            verify_manifest(tmp_path)
