"""Submission-time GEMM choices. No tensor values or evaluator state enter routing."""

FLOAT_GEMMS = ('ieee', 'tf32x3', 'fp16_acc32', 'fp16_compensated')
SLICING_TERMS = {f'int8_slicing{i}': i for i in range(1, 5)}
OZAKI_BITS = {f'ozaki2_{b}': b for b in (7, 9, 10, 12, 13, 16)}
ATOMIC_GEMMS = (*FLOAT_GEMMS, *SLICING_TERMS, *OZAKI_BITS)
POLICIES = (*ATOMIC_GEMMS, 'tf32x3_ieee_dw')
# Optional independent quantization grids along K; not part of the default sweep.
BLOCK_GEMMS = {f'{name}@{k}': (name, k) for name in (*SLICING_TERMS, *OZAKI_BITS) for k in (32, 64, 128)}


def projection_roles(policy):
    """One atomic GEMM or a frozen forward:dx:dw triple."""
    if policy == 'tf32x3_ieee_dw':
        modes = ('tf32x3', 'tf32x3', 'ieee')
    elif policy in ATOMIC_GEMMS or policy in BLOCK_GEMMS:
        modes = (policy,) * 3
    else:
        modes = policy.split(':')
        if len(modes) != 3 or any(mode not in ATOMIC_GEMMS and mode not in BLOCK_GEMMS for mode in modes):
            raise ValueError(f'Unknown precision policy: {policy!r}; expected one GEMM or forward:dx:dw')
    return dict(zip(('forward', 'dx', 'dw'), modes, strict=True))
