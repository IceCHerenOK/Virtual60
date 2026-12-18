from run9 import *
import run8,hashlib,gc
@t.inference_mode()
def holdout(m,tok):
    raw=Path('treasure.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='5bc08275eacea8640b1aa185c645283bb8c564d7b23df6b03437d229b4fc6ebd'
    text=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1]
    ids=t.tensor(tok.encode(text[20000:60000])[:2049],device='cuda')
    correct=loss=0
    for i in range(0,2048,256):
        y=ids[i+1:i+257]
        pred=m(ids[None,i:i+256],use_cache=False).logits[0].float()
        correct+=int((pred.argmax(1)==y).sum())
        loss+=F.cross_entropy(pred,y).item()/8
    print('treasure',correct,loss,math.exp(loss),flush=True)
tok=setup()
for name,fn in [('v9',load),('original',original),('v8',run8.load)]:
    print(name,flush=True)
    m=fn()
    if name=='v9':
        test(m)
        evaluate(m,tok)
    if name=='v8':correction(m)
    holdout(m,tok)
    del m
    gc.collect()
    t.cuda.empty_cache()
