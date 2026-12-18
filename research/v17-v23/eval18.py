from bench18 import *
import hashlib
@t.inference_mode()
def evaluate18(name):
    tok=setup()
    m=build(name)
    data=Path('v18/tasks.json').read_bytes()
    tasks=json.loads(data)
    scores=[None]*len(tasks)
    choices=[tok.encode(' '+k) for k in 'ABCD']
    assert all(len(c)==1 for c in choices)
    labels=t.tensor(choices,device='cuda').flatten()
    seq=[tok.encode(r['p']) for r in tasks]
    order=sorted(range(len(seq)),key=lambda i:len(seq[i]))
    for j in range(0,len(order),8):
        batch=order[j:j+8]
        ids=t.nn.utils.rnn.pad_sequence([t.tensor(seq[i]) for i in batch],batch_first=True,padding_value=tok.eos_token_id).cuda()
        h=m.model(ids,use_cache=False).last_hidden_state
        final=h[t.arange(len(batch),device='cuda'),t.tensor([len(seq[i])-1 for i in batch],device='cuda')]
        logits=m.lm_head(final.contiguous()).float().index_select(1,labels)
        assert t.isfinite(logits).all()
        for i,v in zip(batch,logits.tolist()):scores[i]=v
    novel=Path('v18/novel.txt').read_bytes()
    ids=t.tensor(tok.encode(novel.decode('utf8')[30000:60000])[:2049],device='cuda')
    assert ids.numel()==2049
    losses=[]
    for i in range(0,2048,256):
        h=m.model(ids[None,i:i+256],use_cache=False).last_hidden_state
        for k in range(0,256,32):
            logits=m.lm_head(h[0,k:k+32].contiguous()).float()
            losses.append(F.cross_entropy(logits,ids[i+k+1:i+k+33]).item())
    result=dict(tasks=hashlib.sha256(data).hexdigest(),novel=hashlib.sha256(novel).hexdigest(),scores=scores,ppl=math.exp(np.mean(losses)),correct=sum(int(np.argmax(s)==r['label']) for r,s in zip(tasks,scores)))
    print(name,result['correct'],result['ppl'],flush=True)
    Path('v18/'+name+'.eval.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':evaluate18(sys.argv[1])
