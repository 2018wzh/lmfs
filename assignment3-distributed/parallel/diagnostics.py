import math

import numpy as np

ABSOLUTE_THRESHOLDS = (1e-3, 1e-2, 1e-1)


def _fp32_isclose(a, b, atol, rtol):
    with np.errstate(invalid='ignore', over='ignore'):
        return np.isclose(a, b, atol=np.float32(atol), rtol=np.float32(rtol))


def compare_arrays(actual, expected, *, atol=1e-3, rtol=1e-5, elements=1 << 20, diagnostic_rtol=None):
    if actual.shape != expected.shape or actual.dtype != np.float32 or expected.dtype != np.float32:
        raise ValueError(f'FP32 shape mismatch: {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}')
    if (not actual.size or type(elements) is not int or elements < 1
            or not math.isfinite(atol) or atol <= 0 or not math.isfinite(rtol) or rtol < 0
            or (diagnostic_rtol is not None and (not math.isfinite(diagnostic_rtol) or diagnostic_rtol < 0))):
        raise ValueError('Invalid diagnostic thresholds, chunk size, or empty arrays')
    count = actual.size
    nonfinite = reference_nonfinite = above = diagnostic_above = 0
    max_abs = max_normalized = error2 = expected2 = 0.0
    mismatches = [0] * len(ABSOLUTE_THRESHOLDS)
    actual = actual.reshape(-1) if actual.flags.c_contiguous else actual.flat
    expected = expected.reshape(-1) if expected.flags.c_contiguous else expected.flat
    for start in range(0, count, elements):
        a = actual[start:start + elements]
        b = expected[start:start + elements]
        af, bf = np.isfinite(a), np.isfinite(b)
        nonfinite += int(np.count_nonzero(~af))
        reference_nonfinite += int(np.count_nonzero(~bf))
        valid = af & bf
        above += valid.size - int(np.count_nonzero(_fp32_isclose(a, b, atol, rtol) & valid))
        invalid = valid.size - int(np.count_nonzero(valid))
        if invalid:
            a, b = a[valid], b[valid]
        a, b = a.astype(np.float64), b.astype(np.float64)
        diff = np.abs(a - b)
        max_abs = max(max_abs, float(diff.max(initial=0)))
        magnitude = np.abs(b)
        normalized = diff / (atol + rtol * magnitude)
        max_normalized = max(max_normalized, float(normalized.max(initial=0)))
        error2 += float(np.sum(diff * diff))
        expected2 += float(np.sum(b * b))
        if diagnostic_rtol is not None:
            diagnostic_above += int(np.count_nonzero(diff > atol + diagnostic_rtol * magnitude)) + invalid
        for i, threshold in enumerate(ABSOLUTE_THRESHOLDS):
            mismatches[i] += int(np.count_nonzero(diff > threshold)) + invalid
    clean = not (nonfinite or reference_nonfinite)
    rel_l2 = math.sqrt(error2 / expected2) if expected2 else (None if error2 else 0.0)
    result = {
        'count': count, 'nonfinite': nonfinite, 'reference_nonfinite': reference_nonfinite,
        'max_abs': max_abs if clean else None, 'relative_l2': rel_l2 if clean else None,
        'reference_is_zero': expected2 == 0 if clean else None,
        'max_normalized_error': max_normalized if clean else None,
        'atol': atol, 'rtol': rtol, 'fraction_outside': above / count,
        'absolute_only_fraction_outside': {str(x): n / count for x, n in zip(ABSOLUTE_THRESHOLDS, mismatches, strict=True)},
    }
    if diagnostic_rtol is not None:
        result['diagnostic_rtol'] = diagnostic_rtol
        result['diagnostic_fraction_outside'] = diagnostic_above / count
    return result
