"""Time one Linear shape in its real forward/dX/dW layouts, including encoding."""
import argparse
import json
import statistics
import time

import torch

from ..parallel.kernels import CPUProjectionOps, CUDAOps


@torch.no_grad()
def benchmark(policy, device, rows, ins, outs, repeats):
    if min(rows, ins, outs, repeats) < 1:
        raise ValueError('dimensions and repeats must be positive')
    cuda = device.type == 'cuda'
    ops = CUDAOps(policy) if cuda else CPUProjectionOps(policy)
    rng = torch.Generator(device=device).manual_seed(336)
    x, w, dz = (torch.randn(shape, device=device, dtype=torch.float32, generator=rng)
                for shape in ((rows, ins), (outs, ins), (rows, outs)))
    measurements = {}
    for role, a, b in [('forward', x, w.T), ('dx', dz, w), ('dw', dz.T, x)]:
        # Warm up compilation and allocation, but encode both operands on every call.
        result = ops.mm(a, b, role)
        sample = result[:16, :16].clone()
        del result
        ref = (a[:16].double() @ b[:, :16].double()).float()
        max_abs = (sample - ref).abs().max().item()
        samples = []
        for _ in range(repeats):
            if cuda:
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            ops.mm(a, b, role)
            if cuda:
                torch.cuda.synchronize(device)
            samples.append(time.perf_counter() - start)
        measurements[role] = {'seconds_median': statistics.median(samples), 'sample_max_abs': max_abs}
    return {'device': torch.cuda.get_device_name(device) if cuda else str(device), 'policy': policy,
            'rows_in_out': [rows, ins, outs], 'repeats': repeats, 'role': measurements}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', required=True, help='one GEMM or forward:dx:dw')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--shape', type=int, nargs=3, metavar=('ROWS', 'IN', 'OUT'), default=(64, 256, 256))
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.policy, torch.device(args.device), *args.shape, args.repeats), indent=2))


if __name__ == '__main__':
    main()
