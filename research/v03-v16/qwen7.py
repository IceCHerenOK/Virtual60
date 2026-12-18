import torch as t,numpy as np,math,time,struct,hashlib
from pathlib import Path
from transformers import AutoTokenizer,AutoModelForCausalLM
from safetensors import safe_open
t.set_num_threads(4)
root=Path('v7/qwen')
src=root/'model.safetensors'
def pack(c,b):
    v=c.numpy().astype('u1').reshape(-1,8//b)
    return np.bitwise_or.reduce(v<<(np.arange(8//b,dtype='u1')*b),1).tobytes()
def unpack(data,b):
    codes=(np.frombuffer(data,'u1')[:,None]>>(np.arange(8//b,dtype='u1')*b))&((1<<b)-1)
    return t.from_numpy(codes.ravel()).float()
def write(f,w,b):
    if w.ndim!=2:
        f.write(w.view(t.int16).numpy().tobytes())
        return
    assert w.shape[1]%16==0
    d=(1<<b)-1
    sigma=w.float().std().item() if w.numel()<10000000 else w[:4096].float().std().item()
    f.write(struct.pack('<f',sigma))
    for chunk in w.split(1024):
        x=chunk.float().reshape(-1,16)
        m=x.abs().amax(1).clamp_min(1e-10)
        # Compare neighbouring logarithmic ranges by group reconstruction error.
        a=((m/sigma).log2()*3+5).round().clamp(0,15)
        err=t.full_like(m,float('inf'))
        for offset in (0,-1,-2,1) if b==4 else (0,-1,-2,-3):
            idx=(a+offset).clamp(0,15)
            s=(sigma*2**((idx-5)/3)*2/d)[:,None]
            c=(x/s+d/2).round().clamp(0,d)
            loss=(x-(c-d/2)*s).square().sum(1)
            mask=loss<err
            if offset==0:best,code=idx,c
            else:best,code=t.where(mask,idx,best),t.where(mask[:,None],c,code)
            err=t.minimum(err,loss)
        f.write(pack(best,4))
        f.write(pack(code,b))
def read(f,w,b):
    if w.ndim!=2:
        w.copy_(t.from_numpy(np.frombuffer(f.read(w.numel()*2),'<i2').copy()).view(t.bfloat16))
        return
    sigma=struct.unpack('<f',f.read(4))[0]
    d=(1<<b)-1
    for chunk in w.split(1024):
        a=unpack(f.read(chunk.numel()//32),4)
        c=unpack(f.read(chunk.numel()*b//8),b).view(-1,16)
        s=(sigma*2**((a-5)/3)*2/d)[:,None]
        chunk.copy_(((c-d/2)*s).reshape_as(chunk))
@t.inference_mode()
def run():
    with src.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342'
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,torch_dtype=t.float32).eval()
    assert m.lm_head.weight.data_ptr()==m.model.embed_tokens.weight.data_ptr()
    samples=[]
    for title in ('cities','moby','frankenstein'):
        text=Path(title+'.txt').read_text(encoding='utf8').split('*** START OF')[1].split('***',1)[1]
        ids=tok.encode(text[20000:40000])[:1025]
        samples.append((title,t.tensor(ids)))
    print('parameters',sum(w.numel() for w in m.parameters()),flush=True)
    for b in (16,4,2):
        start=time.time()
        path=src if b==16 else Path(f'v7/qwen{b}.gs')
        if b!=16:
            with safe_open(src,framework='pt') as ref,path.open('wb') as f:
                f.write(struct.pack('<4sI',b'Q7GS',b))
                for name,w in m.named_parameters():write(f,ref.get_tensor(name),b)
            with path.open('rb') as f:
                assert f.read(8)==struct.pack('<4sI',b'Q7GS',b)
                for name,w in m.named_parameters():read(f,w,b)
                assert not f.read(1)
        print('bits',b,'bytes',path.stat().st_size,'load seconds',time.time()-start,flush=True)
        for title,ids in samples:
            loss=acc=0
            for i in range(0,1024,256):
                pred=m(ids[None,i:i+256],use_cache=False).logits[0]
                y=ids[i+1:i+257]
                loss+=t.nn.functional.cross_entropy(pred,y).item()/4
                acc+=int((pred.argmax(1)==y).sum())
            print(b,title,'nll',loss,'ppl',math.exp(loss),'top1',acc/1024,flush=True)
if __name__=='__main__':run()
