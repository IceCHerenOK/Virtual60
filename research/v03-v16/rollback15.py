from critic15 import *
@t.inference_mode()
def run():
    data=study().cuda().unfold(0,L+1,L)
    for seed in range(3):
        m,net,th=load15(seed)
        sums=t.zeros(6,device='cuda',dtype=t.float64)
        for v in data.split(256):
            y=v[:,1:]
            early,late=m.passes(v[:,:-1],4)
            back=net(features(late,early,1))[...,2]>0
            final=t.where(back[...,None],early,late)
            ok=late.argmax(-1)==y
            end=final.argmax(-1)==y
            sums+=t.stack([back.sum(),ok.sum(),end.sum(),(~ok&end).sum(),(ok&~end).sum(),F.cross_entropy(final.flatten(0,1),y.flatten(),reduction='sum')])
        print(seed,len(data)*L,*sums.tolist(),flush=True)
run()
