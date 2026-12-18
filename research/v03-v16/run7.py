import argparse
from affine7 import read,root,AutoTokenizer,AutoModelForCausalLM,t,struct,Path
from transformers import AutoConfig
from transformers.modeling_utils import no_init_weights
@t.inference_mode()
def load(path):
    cfg=AutoConfig.from_pretrained(root,local_files_only=True)
    with no_init_weights():
        m=AutoModelForCausalLM.from_config(cfg,torch_dtype=t.float32)
    m.tie_weights()
    with Path(path).open('rb') as f:
        magic,b=struct.unpack('<4sI',f.read(8))
        if magic!=b'A7GS' or b not in (4,8):raise ValueError('bad format')
        for _,w in m.named_parameters():read(f,w,b)
        assert not f.read(1)
    return m.eval()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--bits',type=int,choices=[4,8],default=4)
    p.add_argument('--prompt',default='The capital of France is')
    a=p.parse_args()
    m=load(f'v7/affine{a.bits}.gs')
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    encoded=tok(a.prompt,return_tensors='pt')
    out=m.generate(**encoded,max_new_tokens=16,do_sample=False,pad_token_id=tok.eos_token_id)
    print(tok.decode(out[0]))
