from run10 import *
import gc,hashlib
@t.inference_mode()
def holdout(m,tok):
    raw=Path('timemachine.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='2892e919000e17c83e1dac51b30f4675db50536b644d7579fe8a89bb399a9bdc'
    text=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1]
    ids=t.tensor(tok.encode(text[20000:60000])[:2049],device='cuda')
    correct=loss=0
    for i in range(0,2048,256):
        y=ids[i+1:i+257]
        pred=m(ids[None,i:i+256],use_cache=False).logits[0].float()
        correct+=int((pred.argmax(1)==y).sum())
        loss+=F.cross_entropy(pred,y).item()/8
    print('wells',correct,loss,math.exp(loss),flush=True)
tok=setup()
for mode in ['original','v9','full','layers','book']:
    print(mode,flush=True)
    m=original() if mode=='original' else run9.load() if mode=='v9' else load(mode=mode)
    if mode=='full':test(m)
    holdout(m,tok)
    if mode in ('full','layers','book'):evaluate(m,tok)
    del m
    gc.collect()
    t.cuda.empty_cache()
