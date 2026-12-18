"""Inference-only V22 operators. Build the local DLL with fused22.cmd."""
import ctypes as ct
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent
import torch

_KINDS = ('chain', 'dense64', 'gen', 'state', 'elman')
_DLL = ct.CDLL(str(_ROOT / 'v22/fused/fused22.dll'))
_call = _DLL.logits22
_call.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2 + [ct.c_void_p]
_call.restype = ct.c_int


def logits(x, params, kind):
    """Return [N,64] FP32 logits. Rows with an ID >=64 yield all NaNs on GPU."""
    if type(kind) is not str or kind not in _KINDS:
        raise ValueError(f'kind must be one of {_KINDS}')
    for name, a, dtype in (('x', x, torch.uint8), ('params', params, torch.float32)):
        if not isinstance(a, torch.Tensor) or a.dtype != dtype:
            raise TypeError(f'{name} must be a {dtype} tensor')
        if not a.is_cuda or a.device != x.device or a.layout != torch.strided:
            raise ValueError(f'{name} must be a dense tensor on the same CUDA device as x')
        if not a.is_contiguous() or a.is_neg():
            raise ValueError(f'{name} must be contiguous without lazy negation')
        if a.requires_grad and torch.is_grad_enabled():
            raise ValueError('logits is inference only, use torch.no_grad()')
    if x.ndim != 2 or x.shape[1] != 9 or x.shape[0] > 2147483647:
        raise ValueError('expected x of shape [N,9] within index range')
    if params.shape != (40960,):
        raise ValueError('expected flat params with 40960 floats')
    with torch.cuda.device(x.device):
        y = params.new_empty((x.shape[0], 64))
        if x.shape[0]:
            stream = torch.cuda.current_stream(x.device)
            x.record_stream(stream)
            params.record_stream(stream)
            error = _call(x.data_ptr(), params.data_ptr(), y.data_ptr(),
                          x.shape[0], _KINDS.index(kind), stream.cuda_stream)
            if error:
                raise RuntimeError(f'logits22 launch failed with CUDA error {error}')
        return y
