"""Specialize the supported Kron program and pack weights for a no-Python Windows build."""
from runtime23 import Model,BASE,SPEC,ALPHABET
import hashlib,json

def main(half=False):
    m=Model()
    p=m.plan
    if (p.n,p.d,p.r)!=(10,8,4):raise ValueError('unsupported CUDA specialization')
    raw=(BASE/'main'/'kron_0.bin').read_bytes()
    assert m.sha==hashlib.sha256(raw).hexdigest()
    if half:
        import numpy as np
        raw=np.frombuffer(raw,'<f4').astype('<f2').tobytes()
        assert raw==(BASE/'main'/'packed'/'kron_0.fp16').read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    manifest=dict(weights_sha256=sha,program_sha256=hashlib.sha256((SPEC/'kron.v60').read_bytes()).hexdigest(),
                  core_factors=p.r*p.n,rows=p.rows,entries=p.entries,raw_bytes=len(raw),operator_bytes=p.r*p.n*p.d*p.d*(2 if half else 4))
    dest=BASE/'native'
    dest.mkdir(exist_ok=True)
    name='half23' if half else 'packed23'
    (dest/(name+'.json')).write_text(json.dumps(manifest,indent=2))
    with (dest/(name+'.inc')).open('w',encoding='ascii') as f:
        print('// Generated from v23/specs/kron.v60 and v23/main/kron_0.bin.',file=f)
        print('constexpr char alphabet23[] = '+json.dumps(ALPHABET)+';',file=f)
        print('constexpr char sha23[] = "'+sha+'";',file=f)
        print('alignas(16) const unsigned char bytes23[] = {',file=f)
        for i in range(0,len(raw),32):
            print(','.join(map(str,raw[i:i+32]))+',',file=f)
        print('};',file=f)
if __name__=='__main__':
    import sys
    main('--half' in sys.argv)
