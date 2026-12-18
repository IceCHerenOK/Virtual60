import sys,os,time,math,struct,json
from pathlib import Path
base=Path(__file__).resolve().parent
import torch as t
import torch.nn.functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM
root=Path('v7/qwen')
def setup():
    assert t.cuda.is_available(), 'CUDA torch required'
    print(t.__version__,t.cuda.get_device_name(),flush=True)
    t.set_num_threads(3)
    t.manual_seed(7)
    return AutoTokenizer.from_pretrained(root,local_files_only=True)
def original():
    return AutoModelForCausalLM.from_pretrained(root,local_files_only=True,torch_dtype=t.float16,attn_implementation='sdpa').eval().cuda()
def samples(tok):
    for name in ['cities','moby','frankenstein','pride','holmes']:
        body=Path(name+'.txt').read_text(encoding='utf8').split('*** START OF')[1].split('***',1)[1]
        yield name,t.tensor(tok.encode(body[20000:40000])[:1025],device='cuda')
@t.inference_mode()
def evaluate(m,tok):
    t.cuda.reset_peak_memory_stats()
    for name,ids in samples(tok):
        loss=correct=0
        for i in range(0,1024,256):
            pred=m(ids[None,i:i+256],use_cache=False).logits[0].float()
            y=ids[i+1:i+257]
            loss+=F.cross_entropy(pred,y).item()/4
            correct+=int((pred.argmax(1)==y).sum())
            del pred
        print(name,correct,loss,math.exp(loss),flush=True)
    print('peak allocated/reserved',t.cuda.max_memory_allocated(),t.cuda.max_memory_reserved(),flush=True)
def calibration(tok):
    text=Path('input.txt').read_text(encoding='utf8')
    return t.tensor([tok.encode(text[j:j+4000])[:256] for j in range(0,800000,100000)],device='cuda')
if __name__=='__main__':
    tok=setup()
    m=original()
    print('devices',set(str(p.device) for p in m.parameters()),'allocated',t.cuda.memory_allocated(),flush=True)
    evaluate(m,tok)
