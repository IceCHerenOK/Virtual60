"""Fused V23 inference. Build with fused23.cmd before importing this module."""
import ctypes as ct
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent
import torch

_DLL = ct.CDLL(str(_ROOT / 'v23/fused/fused23.dll'))
_call = _DLL.pool23
_call.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2 + [ct.c_void_p]
_call.restype = ct.c_int


def pool(h, M, kind='kron'):
    """Pool squared amplitudes into [B,80] FP32, on the current CUDA stream.

    'kron' includes all pair interactions. 'diag' keeps only self-products.
    A zero-norm output has no normalized marginal and yields NaNs.
    """
    if type(kind) is not str or kind not in ('kron', 'diag'):
        raise ValueError('kind must be kron or diag')
    for name, a in (('h', h), ('M', M)):
        if not isinstance(a, torch.Tensor) or a.dtype != torch.float32:
            raise TypeError(f'{name} must be a float32 tensor')
        if not a.is_cuda or a.device != h.device or a.layout != torch.strided:
            raise ValueError(f'{name} must be a dense tensor on the same CUDA device as h')
        if not a.is_contiguous() or a.is_neg():
            raise ValueError(f'{name} must be contiguous without lazy negation')
        if a.requires_grad and torch.is_grad_enabled():
            raise ValueError('pool is inference only, use torch.no_grad()')
    if h.ndim != 2 or h.shape[1] != 80 or h.shape[0] > 2147483647:
        raise ValueError('expected h of shape [B,80] within index range')
    if M.shape != (4,10,8,8):
        raise ValueError('expected M of shape [4,10,8,8]')
    with torch.cuda.device(h.device):
        y = torch.empty_like(h)
        if h.shape[0]:
            stream = torch.cuda.current_stream(h.device)
            h.record_stream(stream)
            M.record_stream(stream)
            error = _call(h.data_ptr(), M.data_ptr(), y.data_ptr(),
                          h.shape[0], int(kind == 'diag'), stream.cuda_stream)
            if error:
                raise RuntimeError(f'pool23 launch failed with CUDA error {error}')
        return y
