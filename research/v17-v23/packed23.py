"""V23.1 GPU runtime: read the stored bytes directly in the fused recurrent kernel."""
from model23 import OUT,t,np
from precision23 import MODES,SIZES_PACKED
import ctypes as ct

_lib=ct.CDLL(str(OUT/'packed'/'packed23.dll'))
_call=_lib.packed23
_call.argtypes=[ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]
_call.restype=ct.c_int

def logits(x,weights,mode):
    if mode not in MODES:raise ValueError('unsupported representation')
    for arr in (x,weights):
        if not isinstance(arr,t.Tensor) or arr.dtype!=t.uint8 or not arr.is_cuda or arr.device!=x.device:
            raise TypeError('expected uint8 tensors on one CUDA device')
        if arr.layout!=t.strided or not arr.is_contiguous() or arr.is_neg():
            raise ValueError('expected a contiguous tensor')
    if x.ndim!=2 or x.shape[1]!=9 or x.shape[0]>2147483647:raise ValueError('expected [N,9]')
    if weights.shape!=(SIZES_PACKED[mode],) or weights.data_ptr()%2:raise ValueError('bad weight buffer')
    with t.cuda.device(x.device):
        out=t.empty((x.shape[0],64),device=x.device,dtype=t.float32)
        if x.shape[0]:
            stream=t.cuda.current_stream(x.device)
            x.record_stream(stream)
            weights.record_stream(stream)
            rc=_call(x.data_ptr(),weights.data_ptr(),out.data_ptr(),len(x),MODES.index(mode),stream.cuda_stream)
            if rc:raise RuntimeError(f'packed23 failed with CUDA code {rc}')
        return out

def predictor(blob,mode):
    if len(blob)!=SIZES_PACKED[mode]:raise ValueError('weight length mismatch')
    weights=t.from_numpy(np.frombuffer(blob,'u1').copy()).cuda()
    return lambda x:logits(x,weights,mode)
