from evaluate import *
Path('v3').mkdir(exist_ok=True)
for seed in range(5):
    best=100
    for lr in (.005,.015):
        t.manual_seed(seed)
        m=Dense()
        m.net[1]=nn.Softplus()
        opt=t.optim.Adam(m.parameters(),lr=lr)
        g=t.Generator().manual_seed(seed)
        x,y=train
        for e in range(4):
            for i in t.randperm(len(x),generator=g).split(2048):
                loss=nn.functional.cross_entropy(m(x[i]),y[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
            v=score(m,val)[0]
            if v<best:
                best=v
                t.save(m.state_dict(),f'v3/soft{seed}.pt')
        print(seed,lr,best,flush=True)
