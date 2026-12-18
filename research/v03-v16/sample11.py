from tiny11 import *
import argparse
@t.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prompt',default='ROMEO:\nI ')
    parser.add_argument('--length',type=int,default=150)
    parser.add_argument('--seed',type=int,choices=range(5),default=0)
    args=parser.parse_args()
    if any(c not in alphabet for c in args.prompt):parser.error('Alphabet: '+repr(''.join(alphabet)))
    t.manual_seed(42)
    m=Net('gen').eval()
    raw=np.fromfile(f'v11/gen-{args.seed}.bin',dtype='f')
    assert raw.size==40960
    t.nn.utils.vector_to_parameters(t.from_numpy(raw),m.parameters())
    def compute(x):
        selected=m.shared[x]
        rows=t.tanh(t.einsum('bpr,prh->bph',selected,m.map))*m.scale.transpose(0,1)
        return m.head(F.relu(rows.sum(1)))
    x=test[0][:1024]
    expected=m(x+64*t.arange(9))
    actual=compute(x)
    print('max error',float((actual-expected).abs().max()))
    t.testing.assert_close(actual,expected,rtol=1e-5,atol=2e-5)
    text=args.prompt
    for _ in range(args.length):
        x=t.tensor([[alphabet.index(c) for c in text[-9:].rjust(9)]])
        text+=alphabet[t.multinomial((compute(x)/.85).softmax(-1),1).item()]
    print(text)
if __name__=='__main__':main()
