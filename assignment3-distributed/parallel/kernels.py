import torch

from .attention_kernels import flash_backward, flash_forward
from .gemm_kernels import (cuda_dgelu_transposed, cuda_gelu, cuda_gelu_backward, cuda_gemm,
                           cuda_gemm_with_preactivation, cuda_ordered_dw)
from .int8_gemm import int8_apply_rhs, int8_encode_rhs, int8_slicing
from .math_ops import ReferenceOps, _projection_check_out
from .ozaki2 import ozaki2_gemm
from .precision import BLOCK_GEMMS, FLOAT_GEMMS, OZAKI_BITS, SLICING_TERMS, projection_roles

FROZEN_POLICY = 'ieee'
FROZEN_PP_POLICY = FROZEN_POLICY
FROZEN_ROW_CHUNKS = 1
FROZEN_OVERLAP = False
FROZEN_ROW_OVERLAP = False
FROZEN_PP_SCHEDULE = '1f1b'
FROZEN_GELU_EPILOGUE = False
FROZEN_DGELU_LAYOUT = False
FROZEN_ROW_BACKEND = 'nccl'
FROZEN_GRAPH = False
FROZEN_PP_DW_GROUP = 1
FROZEN_PP_DW_ORDERED = False
FROZEN_TP_PACK_QKV = False
FROZEN_TP_SUM_FFN_BACKWARD = False


class _SlicedRHS:
    """Scoped to one PP invocation and one orientation of an immutable weight."""
    def __init__(self, weight, terms):
        self.signature = (weight.shape, weight.device, weight.dtype)
        self.encoding = int8_encode_rhs(weight, terms)


class _BlockedRHS:
    def __init__(self, weight, terms, block):
        self.signature = (weight.shape, weight.device, weight.dtype)
        self.parts = tuple(_SlicedRHS(b, terms) for b in weight.split(block, 0))


class _ProjectionOps:
    def prepare_rhs(self, weight, role):
        mode = self.roles[role]
        if mode in BLOCK_GEMMS:
            base, block = BLOCK_GEMMS[mode]
            return _BlockedRHS(weight, SLICING_TERMS[base], block) if base in SLICING_TERMS else weight
        terms = SLICING_TERMS.get(mode)
        return _SlicedRHS(weight, terms) if terms is not None else weight

    @staticmethod
    def _integer_mm(a, b, mode):
        if isinstance(b, _SlicedRHS):
            return int8_apply_rhs(a, b.encoding)
        if mode in SLICING_TERMS:
            return int8_slicing(a, b, SLICING_TERMS[mode])
        return ozaki2_gemm(a, b, OZAKI_BITS[mode])

    def _gemm(self, a, b, role, out=None, accumulate=False):
        mode = self.roles[role]
        if out is not None:
            rhs_shape = b.signature[0] if isinstance(b, (_SlicedRHS, _BlockedRHS)) else b.shape
            dtype = a.dtype if mode in FLOAT_GEMMS else torch.float32
            _projection_check_out(out, (a.shape[0], rhs_shape[1]), a.device, dtype)
        if mode in FLOAT_GEMMS:
            return self._float_mm(a, b, mode, out, accumulate)
        if mode in BLOCK_GEMMS:
            base, block = BLOCK_GEMMS[mode]
            # Each K group owns its scales; combine dequantized products in FP32.
            parts = b.parts if isinstance(b, _BlockedRHS) else b.split(block, 0)
            products = (self._integer_mm(left, right, base) for left, right in zip(a.split(block, 1), parts, strict=True))
            result = next(products)
            for partial in products:
                result.add_(partial)
        else:
            result = self._integer_mm(a, b, mode)
        if out is None:
            return result
        return out.add_(result) if accumulate else out.copy_(result)

    def mm(self, a, b, role):
        return self._gemm(a, b, role)

    def mm_into(self, out, a, b, role):
        return self._gemm(a, b, role, out)

    def addmm(self, dst, a, b, role):
        self._gemm(a, b, role, dst, accumulate=True)


class CPUProjectionOps(_ProjectionOps, ReferenceOps):
    """Numerical oracle for integer policies; no emulation of CUDA float modes."""
    def __init__(self, policy):
        self.roles = projection_roles(policy)
        if any(mode in FLOAT_GEMMS and mode != 'ieee' for mode in self.roles.values()):
            raise ValueError(f'{policy} requires the CUDA route')

    @staticmethod
    def _float_mm(a, b, mode, out, accumulate):
        return out.addmm_(a, b) if accumulate else torch.mm(a, b, out=out)


class CUDAOps(_ProjectionOps):
    def __init__(self, policy=FROZEN_POLICY, *, gelu_epilogue=FROZEN_GELU_EPILOGUE,
                 dgelu_layout=FROZEN_DGELU_LAYOUT, graph=FROZEN_GRAPH):
        self.roles = projection_roles(policy)
        if gelu_epilogue and self.roles['forward'] not in FLOAT_GEMMS:
            raise ValueError('Fused GeLU epilogue requires a floating-point forward GEMM')
        self.gelu_epilogue = gelu_epilogue
        self.dgelu_layout = dgelu_layout
        self._linear_graphs = {} if graph else None

    @staticmethod
    def _float_mm(a, b, mode, out, accumulate):
        return cuda_gemm(a, b, mode, out=out, accumulate=accumulate)

    @staticmethod
    def accumulate_dw_window(dst, pairs):
        cuda_ordered_dw(dst, pairs)

    gelu = staticmethod(cuda_gelu)
    gelu_backward = staticmethod(cuda_gelu_backward)

    def _linear_gelu_eager(self, a, b):
        if self.gelu_epilogue:
            return cuda_gemm_with_preactivation(a, b, self.roles['forward'])
        z = self.mm(a, b, 'forward')
        return z, self.gelu(z)


    def linear_gelu(self, a, b):
        if self._linear_graphs is None:
            return self._linear_gelu_eager(a, b)
        with torch.cuda.device(a.device):
            return self._linear_gelu_graph(a, b)

    def _linear_gelu_graph(self, a, b):
        if isinstance(b, (_SlicedRHS, _BlockedRHS)):
            rhs = (id(b), b.signature)
        else:
            rhs = (b.data_ptr(), b.shape, b.stride(), b.device, b.dtype)
        key = (a.shape, a.stride(), a.device, a.dtype, rhs)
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
