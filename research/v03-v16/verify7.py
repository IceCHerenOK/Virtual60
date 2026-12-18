from run7 import *
import gc
tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
body=Path('cities.txt').read_text(encoding='utf8').split('*** START OF')[1].split('***',1)[1]
ids=t.tensor(tok.encode(body[20000:40000])[:1025])
for bits,expected in [(4,3.9429760575294495),(8,3.788509964942932)]:
    m=load(f'v7/affine{bits}.gs')
    with t.inference_mode():
        loss=sum(t.nn.functional.cross_entropy(m(ids[None,i:i+256],use_cache=False).logits[0],ids[i+1:i+257]).item()/4 for i in range(0,1024,256))
    print(bits,loss,expected,flush=True)
    assert abs(loss-expected)<1e-5
    del m
    gc.collect()
