from qat import *
import argparse
p=argparse.ArgumentParser()
p.add_argument('prompt',nargs='?',default='ROMEO:\nI ')
p.add_argument('--model',choices=['kron','dense'],default='kron')
p.add_argument('--length',type=int,default=200)
p.add_argument('--temperature',type=float,default=.85)
args=p.parse_args()
if args.temperature<=0 or args.length<0 or any(c not in alphabet for c in args.prompt):
    p.error('Use a positive temperature, nonnegative length and characters from '+repr(''.join(alphabet)))
t.set_num_threads(1)
m=restore(Kron() if args.model=='kron' else Dense(),(root/(args.model+'0.bin')).read_bytes(),4)
t.manual_seed(42)
text=args.prompt
with t.no_grad():
    for _ in range(args.length):
        x=t.tensor([[alphabet.index(c) for c in text[-9:].rjust(9)]])
        logits=m(keys(x) if args.model=='kron' else x)
        text+=alphabet[t.multinomial((logits/args.temperature).softmax(-1),1).item()]
print(text)

