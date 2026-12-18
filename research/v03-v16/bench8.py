from run8 import *
import gc
@t.inference_mode()
def bench(m,tok):
    x=tok('The capital of France is',return_tensors='pt').to('cuda')
    def generate(n):
        return m.generate(**x,min_new_tokens=n,max_new_tokens=n,do_sample=False,pad_token_id=tok.eos_token_id)
    generate(4)
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    cpu=time.process_time()
    start=time.perf_counter()
    for _ in range(3):out=generate(48)
    t.cuda.synchronize()
    wall=time.perf_counter()-start
    print('tokens/s',144/wall,'CPU % total',100*(time.process_time()-cpu)/wall/os.cpu_count(),'peak bytes',t.cuda.max_memory_allocated(),flush=True)
    print(tok.decode(out[0]),flush=True)
tok=setup()
print('GPU FP16')
bench(original(),tok)
gc.collect()
t.cuda.empty_cache()
print('GPU packed')
m=load()
correction(m)
bench(m,tok)
