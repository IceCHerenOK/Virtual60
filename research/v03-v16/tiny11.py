from common8 import *
from train import train,val,test,alphabet,windows
import numpy as np,hashlib,re,csv
nn=t.nn
class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        h=64 if kind=='dense64' else 128
        if kind=='gen':
            self.shared=nn.Parameter(t.randn(64,26)*.2)
            self.map=nn.Parameter(t.randn(9,26,h)*.08)
            self.scale=nn.Parameter(t.ones(9,1,h))
        else:self.table=nn.Parameter(t.randn(576,h)*.08)
        self.head=nn.Linear(h,64,bias=False)
    def forward(self,x):
        if self.kind=='gen':
            # Evaluate the generator per position, using shared symbol coordinates.
            table=(t.tanh(self.shared@self.map)*self.scale).flatten(0,1)
        else:table=self.table
        return self.head(F.relu(F.embedding_bag(x,table,mode='sum')))
def world():
    raw=Path('worlds.txt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='8417469e3ab664749f7b36ebb85799075818207b0380b54c27d07d592a44117d'
    text=raw.decode('utf8').split('*** START OF')[1].split('***',1)[1].split('*** END OF')[0]
    text=re.sub(r'\s+',' ',text.translate({8216:39,8217:39,8220:34,8221:34,8212:45}))
    return windows(t.tensor([alphabet.index(c) for c in text if c in alphabet]))
def prepare(d):return (d[0]+64*t.arange(9)).cuda(),d[1].cuda()
@t.no_grad()
def score(m,data):
    x,y=data
    p=t.cat([m(z) for z in x.split(8192)])
    return F.cross_entropy(p,y).item()/math.log(2),float((p.argmax(1)==y).float().mean())
if __name__=='__main__':
    x,y=prepare(train)
    dev=prepare(val)
    tests=[prepare(d) for d in (test,world())]
    print('samples',*[len(d[0]) for d in tests])
    with open('v11/tiny.csv','w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['seed','kind','bytes','lr','epoch','val_bpc','shakespeare_bpc','shakespeare_acc','worlds_bpc','worlds_acc'])
        for seed in range(5):
            for kind in ('gen','dense64','dense128'):
                best=100
                for lr in (.005,.015):
                    t.manual_seed(seed)
                    m=Net(kind).cuda()
                    opt=t.optim.Adam(m.parameters(),lr=lr,fused=True)
                    g=t.Generator(device='cuda').manual_seed(seed)
                    for e in range(5):
                        for i in t.randperm(len(x),generator=g,device='cuda').split(4096):
                            loss=F.cross_entropy(m(x[i]),y[i])
                            opt.zero_grad()
                            loss.backward()
                            opt.step()
                        v=score(m,dev)[0]
                        if v<best:
                            best=v
                            param=t.nn.utils.parameters_to_vector(m.parameters()).detach().clone()
                            chosen=lr,e+1
                path=Path(f'v11/{kind}-{seed}.bin')
                param.cpu().numpy().tofile(path)
                t.nn.utils.vector_to_parameters(t.from_numpy(np.fromfile(path,dtype='f')).cuda(),m.parameters())
                assert score(m,dev)[0]-best<1e-5
                row=[seed,kind,path.stat().st_size,*chosen,best,*score(m,tests[0]),*score(m,tests[1])]
                print(*row,flush=True)
                out.writerow(row)
                f.flush()
