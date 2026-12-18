import numpy as np,zlib,json
from pathlib import Path
src=Path('v9/qwen.v9').read_bytes()
raw=src[59580672:-24*896*2]
layers=np.frombuffer(raw,'u1').reshape(24,-1)
def test(name,encoded):
    packed=zlib.compress(encoded.tobytes(),1)
    decoded=np.frombuffer(zlib.decompress(packed),'u1').reshape(layers.shape)
    if name=='subtract':decoded=np.cumsum(decoded,0,dtype=np.uint8)
    if name=='xor':decoded=np.bitwise_xor.accumulate(decoded,axis=0)
    assert np.array_equal(decoded,layers)
    print(name,len(raw),len(packed),flush=True)
test('direct',layers)
test('subtract',np.diff(layers,axis=0,prepend=np.zeros_like(layers[:1])))
test('xor',np.vstack([layers[:1],layers[1:]^layers[:-1]]))
