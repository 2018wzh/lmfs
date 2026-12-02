import math

import numpy as np

ABSOLUTE_THRESHOLDS = (1e-3, 1e-2, 1e-1)


def compare_arrays(actual, expected, *, atol=1e-3, rtol=1e-5, elements=1 << 20):
    if actual.shape != expected.shape or actual.dtype != np.float32 or expected.dtype != np.float32:
        raise ValueError(f'FP32 shape mismatch: {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}')
    if min(atol, elements) <= 0 or rtol < 0:
        raise ValueError('Invalid diagnostic thresholds')
    count = actual.size
    nonfinite = reference_nonfinite = above = 0
    max_abs = max_normalized = error2 = expected2 = 0.0
    mismatches = [0] * len(ABSOLUTE_THRESHOLDS)
    for start in range(0, count, elements):
        a = actual.reshape(-1)[start:start + elements].astype(np.float64)
        b = expected.reshape(-1)[start:start + elements].astype(np.float64)
        af, bf = np.isfinite(a), np.isfinite(b)
        nonfinite += int(np.count_nonzero(~af))
        reference_nonfinite += int(np.count_nonzero(~bf))
        valid = af & bf
        invalid = int(np.count_nonzero(~valid))
        if invalid:
            a, b = a[valid], b[valid]
        diff = np.abs(a - b)
        normalized = diff / (atol + rtol * np.abs(b))
        max_abs = max(max_abs, float(diff.max(initial=0)))
        max_normalized = max(max_normalized, float(normalized.max(initial=0)))
        error2 += float(np.sum(diff * diff))
        expected2 += float(np.sum(b * b))
        above += int(np.count_nonzero(normalized > 1)) + invalid
        for i, threshold in enumerate(ABSOLUTE_THRESHOLDS):
            mismatches[i] += int(np.count_nonzero(diff > threshold)) + invalid
    clean = not (nonfinite or reference_nonfinite)
    rel_l2 = math.sqrt(error2 / expected2) if expected2 else (None if error2 else 0.0)
    return {
        'count': count, 'nonfinite': nonfinite, 'reference_nonfinite': reference_nonfinite,
        'max_abs': max_abs if clean else None, 'relative_l2': rel_l2 if clean else None,
        'max_normalized_error': max_normalized if clean else None,
        'atol': atol, 'rtol': rtol, 'fraction_outside': above / count,
        'absolute_only_fraction_outside': {str(x): n / count for x, n in zip(ABSOLUTE_THRESHOLDS, mismatches, strict=True)},
    }
