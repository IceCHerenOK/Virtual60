import sys
from run10 import *
from transformers import StaticCache
import numpy as np
def build(name):
    if name=='v10':return load()
    path='v18/large' if name.startswith('large') else root
    m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=t.float16,attn_implementation='sdpa').eval()
    if name.endswith('4'):
        import bitsandbytes as b
        for parent in list(m.model.modules()):
            for k,mod in list(parent.named_children()):
                if isinstance(mod,nn.Linear):
                    layer=b.nn.Linear4bit(mod.in_features,mod.out_features,mod.bias is not None,compute_dtype=t.float16,quant_type='nf4',compress_statistics=True).half()
                    layer.load_state_dict(mod.state_dict())
                    setattr(parent,k,layer.cuda())
    return m.cuda().eval()
@t.inference_mode()
def bench(name,reps):
    tok=setup()
    m=build(name)
    assert all(x.is_cuda for x in list(m.parameters())+list(m.buffers()))
    ids=t.tensor(tok.encode(Path('cities.txt').read_text(encoding='utf8')[50000:70000])[:1920],device='cuda')[None]
    assert ids.size(1)==1920
    cache=StaticCache(config=m.config,max_batch_size=1,max_cache_len=2048,device='cuda',dtype=t.float16)
    pos=t.zeros(1,device='cuda',dtype=t.long)
    current=t.zeros((1,1),device='cuda',dtype=t.long)
    out=t.empty(2048,device='cuda',dtype=t.long)
    loc=t.arange(1920,device='cuda')
    def forward(x,i):
        logits=m(x,past_key_values=cache,use_cache=True,cache_position=i,logits_to_keep=1).logits
        current.copy_(logits[:,-1].argmax(-1,keepdim=True))
    def step():
        forward(current,pos)
        out.index_copy_(0,pos,current.flatten())
        pos.add_(1)
    def start():
        cache.reset()
        forward(ids,loc)
        pos.fill_(1920)
        out[1919].copy_(current[0,0])
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        start()
        for _ in range(8):step()
        expected=out[1919:1928].clone()
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph,stream=stream):step()
        events=[t.cuda.Event(enable_timing=True,blocking=True) for _ in range(129)]
        delays=[];first=[]
        for j in range(reps+1):
            if j==1:cpu=time.process_time();wall=time.perf_counter()
            events[0].record()
            start()
            events[1].record()
            for i in range(127):
                graph.replay()
                events[i+2].record()
            events[-1].synchronize()
            if j==0:
                assert t.equal(expected,out[1919:1928])
            else:
                first.append(events[0].elapsed_time(events[1]))
                delays.extend(a.elapsed_time(b) for a,b in zip(events[1:],events[2:]))
            if j in (0,1,10,20,reps):print(name,j,t.cuda.max_memory_reserved(),flush=True)
        result=dict(name=name,reps=reps,cpu_pct=100*(time.process_time()-cpu)/(time.perf_counter()-wall)/os.cpu_count(),first_ms=first,interval_ms=delays,p95=float(np.percentile(delays,95)),ttft=float(np.median(first)),allocated=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved(),tokens=out[1919:2047].tolist())
        print(result['p95'],result['ttft'],flush=True)
        Path('v18/'+name+'.json').write_text(json.dumps(result))
if __name__=='__main__':bench(sys.argv[1],int(sys.argv[2]))

