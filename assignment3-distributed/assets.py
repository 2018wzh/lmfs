import hashlib
import importlib.metadata
import json
import math
import os
import platform
import struct
import tempfile
import zipfile
from pathlib import Path

PDF_NAME = 'Assignment 3 Distributed Training.pdf'
PDF_SHA256 = 'f9b88c056982b3d3bed5a1a13758f6aedaf6163c31626ee7cd7837da58a3e4ef'
NPZ_FILES = {
    'tp': ('attention_block_fp32.npz', 134256282, '0822165ca3169b7bc5c99974c053dd1ffdb26214d47bf9a228ad165c78dca685'),
    'pp': ('mlp_fp32.npz', 4297069418, '93ff8faf24e54df8026366ac8a5b360e4d528dfae8408c9e037dede05ba01b28'),
}
TP_NAMES = tuple(f'ln{i}.{kind}' for i in (1, 2) for kind in ('weight', 'bias')) + tuple(
    f'attn.{kind}_proj.weight' for kind in ('q', 'k', 'v', 'out')
) + ('ffn.fc1.weight', 'ffn.fc2.weight')
PP_NAMES = tuple(f'linears.{i}.weight' for i in range(8))
ACCURACY = {'tp': {'B': 4, 'T': 1024, 'd_model': 1024, 'd_ff': 4096, 'n_heads': 16}, 'pp': {'B': 32, 'D': 8192}}
BENCH = {'tp': {'B': 16, 'T': 2048, 'd_model': 8192, 'd_ff': 32768, 'n_heads': 32}, 'pp': {'B': 65536, 'D': 16384}}


def sha256(path):
    digest = hashlib.sha256()
    buffer = memoryview(bytearray(1 << 20))
    with open(path, 'rb') as f:
        while count := f.readinto(buffer):
            digest.update(buffer[:count])
    return digest.hexdigest()


def fingerprint(path):
    path = Path(path)
    return {'bytes': path.stat().st_size, 'sha256': sha256(path)}


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.part')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def expected_shapes(task):
    c = ACCURACY[task]
    if task == 'tp':
        d, f = c['d_model'], c['d_ff']
        x = (c['B'], c['T'], d)
        weights = dict(zip(TP_NAMES, [(d,)] * 4 + [(d, d)] * 4 + [(f, d), (d, f)], strict=True))
    else:
        d = c['D']
        x = (c['B'], d)
        weights = dict.fromkeys(PP_NAMES, (d, d))
    return {'x': x, 'out': x, **weights, **{f'{k}_grad': v for k, v in weights.items()}}


class StoredArrays:
    """Read-only mmap of individual STORED NPY members, including ZIP64 offsets."""

    def __init__(self, path, expected):
        import numpy as np
        from numpy.lib import format as fmt

        self.path = Path(path)
        self.members = {}
        with zipfile.ZipFile(self.path, allowZip64=True) as archive, self.path.open('rb') as raw:
            entries = archive.infolist()
            if sorted(e.filename for e in entries) != sorted(f'{key}.npy' for key in expected):
                raise ValueError(f'{self.path}: unexpected NPZ keys')
            for entry in entries:
                key = entry.filename.removesuffix('.npy')
                if entry.compress_type != zipfile.ZIP_STORED or entry.flag_bits & 1:
                    raise ValueError(f'{self.path}:{key} is not unencrypted STORED')
                with archive.open(entry) as stream:
                    version = fmt.read_magic(stream)
                    if version == (1, 0):
                        shape, fortran, dtype = fmt.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, fortran, dtype = fmt.read_array_header_2_0(stream)
                    else:
                        raise ValueError(f'{self.path}:{key} unsupported NPY version {version}')
                    header_size = stream.tell()
                if (shape != expected[key] or fortran or dtype.str != '<f4'
                        or entry.file_size != header_size + 4 * math.prod(shape)):
                    raise ValueError(f'{self.path}:{key} invalid shape, layout, or size')
                raw.seek(entry.header_offset)
                header = raw.read(30)
                if len(header) != 30 or header[:4] != b'PK\x03\x04':
                    raise ValueError(f'{self.path}:{key} invalid local ZIP header')
                name_size, extra_size = struct.unpack_from('<HH', header, 26)
                offset = entry.header_offset + 30 + name_size + extra_size + header_size
                self.members[key] = (offset, shape)

    def __getitem__(self, key):
        import numpy as np

        offset, shape = self.members[key]
        return np.memmap(self.path, mode='r', dtype='<f4', offset=offset, shape=shape)


def official_arrays(data, task):
    name, size, digest = NPZ_FILES[task]
    path = Path(data) / name
    if path.stat().st_size != size or sha256(path) != digest:
        raise ValueError(f'{path}: official size or SHA-256 mismatch')
    return StoredArrays(path, expected_shapes(task))


def environment():
    versions = {}
    for name in ('torch', 'triton', 'numpy', 'swanlab', 'wandb', 'bpe-rs'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'python': platform.python_version(), 'platform': platform.platform(), **versions}


def contract(data, pdf=None):
    data = Path(data)
    pdf = Path(pdf) if pdf is not None else Path(__file__).resolve().with_name(PDF_NAME)
    pdf_info = fingerprint(pdf)
    if pdf_info['sha256'] != PDF_SHA256:
        raise ValueError(f'{pdf}: SHA-256 mismatch')
    result = {
        'pdf': {'name': PDF_NAME, **pdf_info}, 'environment': environment(), 'world_size': 2,
        'result_path_env': 'TPPP_RESULT_PATH', 'result_dtype': 'float32',
        'mode': 'exactly one non-null argument: input or config',
        'timing_and_official_tolerance': 'unverified — confirm first', 'tasks': {},
    }
    for task in NPZ_FILES:
        arrays = official_arrays(data, task)
        names = TP_NAMES if task == 'tp' else PP_NAMES
        name, size, digest = NPZ_FILES[task]
        result['tasks'][task] = {
            'archive': {'name': name, 'bytes': size, 'sha256': digest},
            'members': {k: {'shape': shape, 'payload_offset': offset, 'dtype': '<f4'}
                        for k, (offset, shape) in arrays.members.items()},
            'input_keys': ['x', *names], 'result_keys': ['out', *(f'{k}_grad' for k in names)],
            'abi': ('tensor_parallelism_main(rank, world_size, input, config)' if task == 'tp'
                    else 'pipeline_parallelism_main(rank, world_size, input, config, num_micro_batches=4)'),
            'accuracy': ACCURACY[task], 'bench': BENCH[task], 'upstream': 1 if task == 'tp' else 1000,
        }
        if task == 'pp':
            result['tasks'][task]['microbatches'] = {'accuracy': 4, 'bench': 1024}
    target = data / 'model_contract.json'
    atomic_json(target, result)
    return target
