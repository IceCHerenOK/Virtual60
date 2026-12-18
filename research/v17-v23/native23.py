"""One-launch inference for V23 and the V22 GRU. Build with native23.cmd."""
import ctypes as ct
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent
import torch

_KINDS = ('kron', 'diag', 'gru')
_DLL = ct.CDLL(str(_ROOT / 'v23/native/native23.dll'))
_call = _DLL.native23
_call.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2 + [ct.c_void_p]
_call.restype = ct.c_int


def logits(x, weights, kind):
    """Return [N,64] FP32 logits. Rows with an ID >=64 yield all NaNs on GPU."""
    if type(kind) is not str or kind not in _KINDS:
        raise ValueError(f'kind must be one of {_KINDS}')
    for name, a, dtype in (('x', x, torch.uint8), ('weights', weights, torch.float32)):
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
    size = 40952 if kind == 'gru' else 40736
    if weights.shape != (size,):
        raise ValueError(f'expected flat weights with {size} floats for {kind}')
    with torch.cuda.device(x.device):
        y = weights.new_empty((x.shape[0], 64))
        if x.shape[0]:
            stream = torch.cuda.current_stream(x.device)
            x.record_stream(stream)
            weights.record_stream(stream)
            error = _call(x.data_ptr(), weights.data_ptr(), y.data_ptr(),
                          x.shape[0], _KINDS.index(kind), stream.cuda_stream)
            if error:
                raise RuntimeError(f'native23 launch failed with CUDA error {error}')
        return y
