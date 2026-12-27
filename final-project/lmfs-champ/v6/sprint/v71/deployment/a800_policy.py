"""Fail-closed A800 preflight. Importing this module does not load any GPU driver."""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import re
import uuid

MIB = 1 << 20
GIB = 1 << 30
MIN_BYTES = 20_000_000_000
UUID = re.compile(r"GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")


@dataclass(frozen=True)
class Grant:
    uuid: str
    quota_bytes: int
    reference: str
    shared: bool


# Packaging decision only. Never infer this from the operator's arguments,
# visibility masks, free memory, or an untrusted runtime JSON file.
ASSIGNMENT: Grant | None = None


@dataclass(frozen=True)
class Identity:
    nv_uuid: str
    cuda_uuid: str
    nv_name: str
    cuda_name: str
    nv_pci: str
    cuda_pci: str
    nv_total: int
    cuda_total: int
    nv_free: int


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def _text(x):
    return x.decode("ascii") if isinstance(x, bytes) else x


def _pci(value):
    found = re.fullmatch(r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})[.]([0-7])",value)
    require(found, "Malformed PCI identity")
    return tuple(int(k,16) for k in found.groups())


def _cuda():
    # Driver API only: enumerate the assigned visible device, no allocations.
    lib = C.CDLL("libcuda.so.1")
    def call(symbol, *args):
        status = getattr(lib, symbol)(*args)
        require(status == 0, f"{symbol} failed ({status})")
    call("cuInit", 0)
    count, dev = C.c_int(), C.c_int()
    call("cuDeviceGetCount", C.byref(count))
    require(count.value == 1, "CUDA must expose one device")
    call("cuDeviceGet", C.byref(dev), 0)
    uid, pci, name = C.create_string_buffer(16), C.create_string_buffer(32), C.create_string_buffer(128)
    total = C.c_size_t()
    call("cuDeviceGetUuid_v2", uid, dev)
    call("cuDeviceGetPCIBusId", pci, len(pci), dev)
    call("cuDeviceGetName", name, len(name), dev)
    call("cuDeviceTotalMem_v2", C.byref(total), dev)
    return "GPU-"+str(uuid.UUID(bytes=uid.raw)), name.value.decode("ascii"), pci.value.decode("ascii"), total.value


def _probe(expected):
    import pynvml as nv
    nv.nvmlInit()
    try:
        require(nv.nvmlDeviceGetCount() == 1, "NVML must expose one physical device")
        handle = nv.nvmlDeviceGetHandleByIndex(0)
        uid = _text(nv.nvmlDeviceGetUUID(handle))
        require(uid == expected, "NVML assignment mismatch")
        name = _text(nv.nvmlDeviceGetName(handle))
        require(re.fullmatch(r"NVIDIA A800(?:[ -].+)?", name), "Expected NVIDIA A800")
        require(nv.nvmlDeviceIsMigDeviceHandle(handle) == 0, "MIG handle")
        require(tuple(nv.nvmlDeviceGetMigMode(handle)) == (0,0), "MIG enabled or pending")
        pci = _text(nv.nvmlDeviceGetPciInfo(handle).busId)
        cu_uid, cu_name, cu_pci, total = _cuda()
        mem = nv.nvmlDeviceGetMemoryInfo(handle)
        return Identity(uid, cu_uid, name, cu_name, pci, cu_pci, mem.total, total, mem.free)
    finally:
        nv.nvmlShutdown()


def authorize(args, env):
    grant = ASSIGNMENT
    require(grant and grant.shared is True and grant.reference.strip(), "No packaged organizer grant")
    require(args.confirm_shared is True, "Explicit shared-use confirmation required")
    require(UUID.fullmatch(grant.uuid) and args.uuid == grant.uuid, "Expected full assigned GPU UUID")
    require(grant.quota_bytes == args.quota_bytes >= MIN_BYTES, "Confirm exact quota in bytes")
    require(args.peak in (2,3,4), "Peak must be 2, 3 or 4")
    require(env.get("CUDA_VISIBLE_DEVICES") == grant.uuid and
            env.get("NVIDIA_VISIBLE_DEVICES", grant.uuid) == grant.uuid, "Require a single UUID mask")
    require("LMFS_L40_SLOT" not in env and "CUDA_MPS_PIPE_DIRECTORY" not in env,
            "Conflicting device selection")
    for name, expected in settings(args).items():
        require(env.get(name, expected) == expected, f"Conflicting {name}")
    return grant


def settings(args):
    return dict(LMFS_SHARED="1", LMFS_MAX_ACTIVE=str(args.peak),
                LMFS_QUOTA_BYTES=str(args.quota_bytes), LMFS_BATCH_TOKENS="4096")


def prepare(args, env, argv):
    grant = authorize(args, env)
    card = _probe(grant.uuid)
    require(card.cuda_uuid == card.nv_uuid == grant.uuid, "CUDA and NVML UUID mismatch")
    require(card.cuda_name == card.nv_name and re.fullmatch(r"NVIDIA A800(?:[ -].+)?", card.cuda_name),
            "Unverified device type")
    require(_pci(card.cuda_pci) == _pci(card.nv_pci), "PCI identity mismatch")
    require(grant.quota_bytes <= card.cuda_total <= card.nv_total, "Inconsistent capacity")
    require(18*GIB <= card.nv_free <= card.nv_total, "Insufficient or invalid free memory")
    from serving.shared_profile import configure
    # Rounding the denominator up makes the byte target conservative.
    cmd, profile = configure(argv, (card.cuda_total + MIB - 1)//MIB,
                             quota_bytes=grant.quota_bytes, active=args.peak, chunk=4096)
    require(profile["nominal_budget_mib"] == 16384 and
            profile["fraction"]*card.cuda_total <= 16*GIB, "Unexpected executor budget")
    profile.update(uuid=grant.uuid, grant_reference=grant.reference, cuda_total_bytes=card.cuda_total,
                   nvml_total_bytes=card.nv_total, nvml_free_bytes=card.nv_free)
    return cmd, profile
