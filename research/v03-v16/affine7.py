from qwen7 import *
def write(f,w,b):
    if w.ndim!=2:
        f.write(w.view(t.int16).numpy().tobytes())
        return
    for chunk in w.split(1024):
        x=chunk.float().reshape(-1,32)
        d=2**b-1
        lo=x.amin(1,True).half().float()
        step=((x.amax(1,True)-lo)/d).half().float().clamp_min(2**-24)
        c=((x-lo)/step).round().clamp(0,d)
        f.write(t.cat([lo,step],1).half().numpy().tobytes())
        f.write(pack(c,b))
def read(f,w,b):
    if w.ndim!=2:
        w.copy_(t.from_numpy(np.frombuffer(f.read(w.numel()*2),'<i2').copy()).view(t.bfloat16))
        return
    for chunk in w.split(1024):
        ranges=t.from_numpy(np.frombuffer(f.read(chunk.numel()//8),'<f2').astype('f')).reshape(-1,2)
        c=unpack(f.read(chunk.numel()*b//8),b).view(-1,32)
        chunk.copy_((ranges[:,:1]+ranges[:,1:]*c).reshape_as(chunk))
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
    for b in (4,8):
        start=time.time()
        path=src if b==16 else Path(f'v7/affine{b}.gs')
        if b!=16:
            with safe_open(src,framework='pt') as ref,path.open('wb') as f:
                f.write(struct.pack('<4sI',b'A7GS',b))
                for name,w in m.named_parameters():write(f,ref.get_tensor(name),b)
            with path.open('rb') as f:
                assert f.read(8)==struct.pack('<4sI',b'A7GS',b)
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

