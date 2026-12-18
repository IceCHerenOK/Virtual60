"""Profile a steady single-token CUDA Graph replay on the V18 input."""
from bench18 import *
from collections import Counter
@t.inference_mode()
def profile():
    tok=setup()
    m=build('large4')
    ids=t.tensor(tok.encode(Path('cities.txt').read_text(encoding='utf8')[50000:70000])[:1920],device='cuda')[None]
    cache=StaticCache(config=m.config,max_batch_size=1,max_cache_len=2048,device='cuda',dtype=t.float16)
    pos=t.tensor([1920],device='cuda')
    current=t.zeros((1,1),device='cuda',dtype=t.long)
    def forward(x,i):
        logits=m(x,past_key_values=cache,use_cache=True,cache_position=i,logits_to_keep=1).logits
        current.copy_(logits[:,-1].argmax(-1,keepdim=True))
    def step():
        forward(current,pos)
        pos.add_(1)
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        forward(ids,t.arange(1920,device='cuda'))
        for _ in range(5):step()
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph,stream=stream):step()
        for _ in range(10):graph.replay()
        t.cuda.synchronize()
        def timing(fn,n):
            start=t.cuda.Event(enable_timing=True)
            stop=t.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(n):fn()
            stop.record()
            stop.synchronize()
            return start.elapsed_time(stop)/n
        times=dict(graph_ms=timing(graph.replay,30),eager_ms=timing(step,12))
        print(times,flush=True)
        Path('v20/timing.json').write_text(json.dumps(times))
        with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,t.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(4):graph.replay()
            t.cuda.synchronize()
        kernels=Counter()
        launches=Counter()
        for e in prof.events():
            if e.device_type==t.autograd.DeviceType.CUDA:
                kernels[e.name]+=e.time_range.elapsed_us()/4000
                launches[e.name]+=1
        data=[dict(name=k,ms=v,count=launches[k]/4) for k,v in kernels.most_common()]
        Path('v20/kernels.json').write_text(json.dumps(data,indent=2))
        print('kernels',len(data),'sum',sum(kernels.values()))
        for r in data[:16]: print(round(r['ms'],4),r['count'],r['name'][:120])
if __name__=='__main__':profile()
