"""Inference-only Virtual60 pair kernel. Build once using fused21.cmd."""
import ctypes as ct
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent
import torch

_LAYOUTS = ('direct', 'factor', 'tree')
_DLL = ct.CDLL(str(_ROOT / 'v21/fused/fused21.dll'))
_call = _DLL.pair21
_call.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 5 + [ct.c_void_p]
_call.restype = ct.c_int


def pair(x, book, codes, layout, layer, hidden):
    """Compute GELU(x @ up.T) @ down on the current stream, without autograd."""
    if type(layer) is not int or not 0 <= layer < 3:
        raise ValueError('layer must be an integer from 0 to 2')
    if type(hidden) is not int or not 0 < hidden <= 2147483647 // 96 or hidden % 16:
        raise ValueError('hidden must be a positive multiple of 16 within index range')
    if type(layout) is not str or layout not in _LAYOUTS:
        raise ValueError('expected direct, factor or tree')
    for name, a, dtype in (('x', x, torch.float32), ('book', book, torch.float16),
                           ('codes', codes, torch.uint8)):
        if not isinstance(a, torch.Tensor) or a.dtype != dtype:
            raise TypeError(f'{name} must be a {dtype} tensor')
        if not a.is_cuda or a.device != x.device or a.layout != torch.strided:
            raise ValueError(f'{name} must be a dense tensor on the same CUDA device as x')
        if not a.is_contiguous() or a.is_neg():
            raise ValueError(f'{name} must be contiguous without lazy negation')
        if a.requires_grad and torch.is_grad_enabled():
            raise ValueError('pair is inference only, use torch.no_grad()')
    if x.ndim != 2 or x.shape[1] != 64 or x.shape[0] > 2147483632:
        raise ValueError('expected x of shape [N,64] within index range')
    if book.ndim != 2 or book.shape[0] != 256 or book.shape[1] not in (4,8,16,32,64):
        raise ValueError('expected book of shape [256,G], G in (4,8,16,32,64)')
    g = book.shape[1]
    c = 64 // g
    mode = _LAYOUTS.index(layout)
    count = 6 * (hidden*c, hidden+c, hidden//16+16+c)[mode]
    if codes.shape != (count,):
        raise ValueError(f'expected flat codes with {count} elements')
    with torch.cuda.device(x.device):
        y = torch.empty_like(x)
        if x.shape[0]:
            stream = torch.cuda.current_stream(x.device)
            for a in (x, book, codes):
                a.record_stream(stream)
            error = _call(x.data_ptr(), book.data_ptr(), codes.data_ptr(), y.data_ptr(),
                          x.shape[0], hidden, g, mode, layer, stream.cuda_stream)
            if error:
                raise RuntimeError(f'pair21 launch failed with CUDA error {error}')
        return y
