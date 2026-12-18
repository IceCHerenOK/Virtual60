"""Inference-only Virtual60 scalar pair kernel. Build once using scalar21.cmd."""
import ctypes as ct
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent
import torch

_DLL = ct.CDLL(str(_ROOT / 'v21/scalar/scalar21.dll'))
_call = _DLL.scalar21
_call.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 4 + [ct.c_void_p]
_call.restype = ct.c_int


def pair(x, scales, codes, bits, layer, hidden):
    """Compute GELU(x @ up.T) @ down on the current stream, without autograd."""
    if type(layer) is not int or not 0 <= layer < 3:
        raise ValueError('layer must be an integer from 0 to 2')
    if type(hidden) is not int or not 1 <= hidden <= 4096:
        raise ValueError('hidden must be an integer in [1,4096]')
    if type(bits) is not int or bits not in (1, 2, 4):
        raise ValueError('bits must be 1, 2 or 4')
    for name, a, dtype in (('x', x, torch.float32), ('scales', scales, torch.float16),
                           ('codes', codes, torch.uint8)):
        if not isinstance(a, torch.Tensor) or a.dtype != dtype:
            raise TypeError(f'{name} must be a {dtype} tensor')
        if not a.is_cuda or a.device != x.device or a.layout != torch.strided:
            raise ValueError(f'{name} must be a dense tensor on the same CUDA device as x')
        if not a.is_contiguous() or a.is_neg():
            raise ValueError(f'{name} must be contiguous without lazy negation')
        if a.requires_grad and torch.is_grad_enabled():
            raise ValueError('pair is inference only, use torch.no_grad()')
    if x.ndim != 2 or x.shape[1] != 64 or x.shape[0] > 2147483647:
        raise ValueError('expected x of shape [N,64] within index range')
    if scales.shape != (6, hidden, 1):
        raise ValueError('expected scales of shape [6,hidden,1]')
    count = 6 * hidden * 8 * bits
    if codes.shape != (count,):
        raise ValueError(f'expected flat codes with {count} elements')
    with torch.cuda.device(x.device):
        y = torch.empty_like(x)
        if x.shape[0]:
            stream = torch.cuda.current_stream(x.device)
            for a in (x, scales, codes):
                a.record_stream(stream)
            error = _call(x.data_ptr(), scales.data_ptr(), codes.data_ptr(), y.data_ptr(),
                          x.shape[0], hidden, bits, layer, stream.cuda_stream)
            if error:
                raise RuntimeError(f'scalar21 launch failed with CUDA error {error}')
        return y
