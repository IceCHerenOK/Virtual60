from run11 import *
import gc,hashlib
@t.inference_mode()
def holdout(m,tok):
    raw=Path('worlds.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='8417469e3ab664749f7b36ebb85799075818207b0380b54c27d07d592a44117d'
    text=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1]
    ids=t.tensor(tok.encode(text[20000:60000])[:2049],device='cuda')
    correct=loss=0
    for i in range(0,2048,256):
        y=ids[i+1:i+257]
        pred=m(ids[None,i:i+256],use_cache=False).logits[0].float()
        correct+=int((pred.argmax(1)==y).sum())
        loss+=F.cross_entropy(pred,y).item()/8
    print('worlds',correct,loss,math.exp(loss),flush=True)

tok=setup()
for mode,fn in [('v11',load),('v10',run10.load),('fp16',original),('direct',lambda:load(direct=True))]:
    print(mode,flush=True)
    m=fn()
    if mode=='v11':test(m)
    holdout(m,tok)
    if mode in ('v11','direct'):evaluate(m,tok)
    del m
    gc.collect()
    t.cuda.empty_cache()
