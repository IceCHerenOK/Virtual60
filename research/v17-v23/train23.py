from model23 import *
from train22 import fit,SEEDS,EPOCHS,RATES
import argparse,random

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='main')
    p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS))
    p.add_argument('--models',nargs='+',choices=NAMES,default=NAMES)
    p.add_argument('--epochs',type=int,default=EPOCHS)
    p.add_argument('--rates',nargs='+',type=float,default=RATES)
    args=p.parse_args()
    if not args.tag.isidentifier():raise ValueError('bad tag')
    folder=OUT/args.tag
    folder.mkdir(exist_ok=True)
    t.set_num_threads(3)
    train,dev=map(device_data,make_train())
    print(t.__version__,t.cuda.get_device_name(),len(train[0]),len(dev[0]),args,flush=True)
    for seed in args.seeds:
        order=list(args.models)
        random.Random(seed+23).shuffle(order)
        for k in order:
            fit(k,seed,train,dev,folder,args.rates,args.epochs,factory=Net,restore=load)
if __name__=='__main__':main()
