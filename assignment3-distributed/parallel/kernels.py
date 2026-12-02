import torch

from .attention_kernels import flash_backward, flash_forward
from .gemm_kernels import (cuda_dgelu_transposed, cuda_gelu, cuda_gelu_backward, cuda_gemm,
                           cuda_gemm_with_preactivation)

FROZEN_POLICY = 'ieee'
FROZEN_ROW_CHUNKS = 1
FROZEN_OVERLAP = False
FROZEN_PP_SCHEDULE = '1f1b'
FROZEN_GELU_EPILOGUE = False
FROZEN_DGELU_LAYOUT = False
FROZEN_ROW_BACKEND = 'nccl'
FROZEN_GRAPH = False
POLICIES = ('ieee', 'tf32x3', 'fp16_acc32', 'fp16_compensated', 'tf32x3_ieee_dw')


class CUDAOps:
    def __init__(self, policy=FROZEN_POLICY, *, gelu_epilogue=FROZEN_GELU_EPILOGUE,
                 dgelu_layout=FROZEN_DGELU_LAYOUT, graph=FROZEN_GRAPH):
        if policy not in POLICIES:
            raise ValueError(f'Unknown precision policy: {policy}')
        self.policy = policy
        self.gelu_epilogue = gelu_epilogue
        self.dgelu_layout = dgelu_layout
        self._linear_graphs = {} if graph else None

    def _matmul_policy(self, role):
        if self.policy == 'tf32x3_ieee_dw':
            return 'ieee' if role == 'dw' else 'tf32x3'
        return self.policy

    def mm(self, a, b, role):
        return cuda_gemm(a, b, self._matmul_policy(role))

    def mm_into(self, out, a, b, role):
        return cuda_gemm(a, b, self._matmul_policy(role), out=out)

    def addmm(self, dst, a, b, role):
        cuda_gemm(a, b, self._matmul_policy(role), out=dst, accumulate=True)

    gelu = staticmethod(cuda_gelu)
    gelu_backward = staticmethod(cuda_gelu_backward)

    def _linear_gelu_eager(self, a, b):
        if self.gelu_epilogue:
            return cuda_gemm_with_preactivation(a, b, self._matmul_policy('forward'))
        z = self.mm(a, b, 'forward')
        return z, self.gelu(z)


    def linear_gelu(self, a, b):
        if self._linear_graphs is None:
            return self._linear_gelu_eager(a, b)
        key = (a.shape, a.stride(), b.data_ptr(), b.shape, b.stride())
        entry = self._linear_graphs.get(key)
        if entry is None:
            static_a = torch.empty_like(a, memory_format=torch.contiguous_format)
            static_a.copy_(a)
            # Compile and initialize allocator state before stream capture.
            side = torch.cuda.Stream(device=a.device)
            current = torch.cuda.current_stream(a.device)
            side.wait_stream(current)
            with torch.cuda.stream(side):
                self._linear_gelu_eager(static_a, b)
            current.wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                z, activated = self._linear_gelu_eager(static_a, b)
            entry = self._linear_graphs[key] = (static_a, b, graph, z, activated)
        static_a, _, graph, z, activated = entry
        static_a.copy_(a)
        graph.replay()
        # Outputs are retained by pipeline/FFN backward and must survive replay.
        return z.clone(), activated.clone()

    def gelu_backward_pair(self, z, dy):
        if self.dgelu_layout:
            dz_t = cuda_dgelu_transposed(z, dy)
            return dz_t.T, dz_t
        dz = self.gelu_backward(z, dy)
        return dz, dz.T

    def attention(self, q, k, v):
        # Attention remains IEEE FP32 for the submitted TP policies. The
        # selectable internal precisions govern the six projection GEMMs.
        return flash_forward(q, k, v, policy='ieee')

    attention_backward = staticmethod(flash_backward)
