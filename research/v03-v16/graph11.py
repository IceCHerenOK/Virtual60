from run11 import *
from transformers import StaticCache
@t.inference_mode()
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--prompt',default='The capital of France is')
    p.add_argument('--tokens',type=int,default=48)
    p.add_argument('--original',action='store_true')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    tok=setup()
    m=original() if args.original else load()
    ids=tok(args.prompt,return_tensors='pt').input_ids.cuda()
    length=ids.size(1)
    if not length or not 1<=args.tokens<=512 or length+args.tokens>1024:raise ValueError('prompt + tokens must fit 1024')
    cache=StaticCache(config=m.config,max_batch_size=1,max_cache_len=max(128,length+args.tokens),device='cuda',dtype=t.float16)
    pos=t.zeros(1,device='cuda',dtype=t.long)
    current=t.zeros((1,1),device='cuda',dtype=t.long)
    output=t.empty(length+args.tokens,device='cuda',dtype=t.long)
    def step():
        logits=m(current,past_key_values=cache,use_cache=True,cache_position=pos).logits
        current.copy_(logits[:,-1].argmax(-1,keepdim=True))
        pos.add_(1)
        output.index_copy_(0,pos-1,current.flatten())
    def start():
        cache.reset()
        logits=m(ids,past_key_values=cache,use_cache=True,cache_position=t.arange(length,device='cuda')).logits
        current.copy_(logits[:,-1].argmax(-1,keepdim=True))
        pos.fill_(length)
        output[length-1:length].copy_(current.flatten())
    def generate(func):
        start()
        for _ in range(args.tokens-1):func()
        return output[length-1:length-1+args.tokens]
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        start()
        for _ in range(3):
            pos.fill_(length)
            step()
        pos.fill_(length)
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph,stream=stream):step()
        done=t.cuda.Event(blocking=True)
        if args.check:
            done.record()
            done.synchronize()
            c0=time.process_time()
            w0=time.perf_counter()
            for _ in range(3):expected=generate(step).clone()
            done.record()
            done.synchronize()
            dt=time.perf_counter()-w0
            print("same cache eager tokens/s",3*args.tokens/dt,"CPU % total",100*(time.process_time()-c0)/dt/os.cpu_count(),flush=True)
            actual=generate(graph.replay).clone()
            t.testing.assert_close(actual,expected,rtol=0,atol=0)
            print('identical',args.tokens,flush=True)
        generate(graph.replay)
        done.record()
        done.synchronize()
        t.cuda.reset_peak_memory_stats()
        cpu=time.process_time()
        begin=time.perf_counter()
        reps=3 if args.check else 1
        for _ in range(reps):result=generate(graph.replay)
        done.record()
        done.synchronize()
        wall=time.perf_counter()-begin
        print('tokens/s',reps*args.tokens/wall,'CPU % total',100*(time.process_time()-cpu)/wall/os.cpu_count(),'peak bytes',t.cuda.max_memory_allocated())
        print(args.prompt+tok.decode(result.tolist()))
if __name__=='__main__':run()



