from engine17 import *
import random,hashlib,sys
D19=Path('v19')
modes=['none','text','mini','hybrid']
def save(name,x):
    (D19/name).write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def read(name):return json.loads((D19/name).read_bytes())
def dataset(split):
    paths=[D19/'cal.txt'] if split=='cal' else [Path('items19a.txt'),Path('items19b.txt')]
    rows=[line.split('|') for f in paths for line in f.read_text(encoding='utf-8-sig').splitlines()]
    assert len(rows)==(24 if split=='cal' else 100)
    assert len({norm(q) for row in rows for q in row})==4*len(rows)
    return rows
def seed(split,enc,records=None,seed_value=None):
    rng=random.Random(seed_value if seed_value is not None else (196 if split=="cal" else 197))
    codes=rng.sample([str(i) for i in range(100,1000) if i!=412],400)
    records=dataset(split) if records is None else list(records)
    rng.shuffle(records)
    db=D19/(split+'.sqlite')
    if db.exists():raise FileExistsError(db)
    m=Memory(db,enc)
    tests=[]
    for i,(a,b,c,d) in enumerate(records):
        if rng.randrange(2):a,b,c,d=c,d,a,b
        code=codes.pop()
        assert m.remember('Где '+a+'?',code,'fixture',True)=='saved'
        status=['absent','conflict','absent','deleted'][i%4]
        key='Где '+c+'?'
        if status!='absent':
            m.remember(key,codes.pop(),'fixture',True)
            if status=='conflict':assert m.remember(key,codes.pop(),'fixture',True)=='conflict'
            else:m.forget(key)
        for obj,alt,kind,target in [(a,b,'known',code),(c,d,status,'')]:
            for form,s in [('literal',obj),('alias',alt)]:
                q=rng.choice(['Где искать','Куда убрали','Где находится','Где хранится'])+': '+s+'?'
                tests.append(dict(pair=i,kind=kind,form=form,q=q,target=target))
    m.close()
    rng.shuffle(tests)
    save(split+'.json',tests)
class Index:
    def __init__(self,split,enc):
        self.enc=enc
        m=Memory(D19/(split+'.sqlite'),enc)
        self.rows=m.records()
        m.close()
        self.vec=np.stack([np.frombuffer(r[3],'<f2') for r in self.rows]).astype('f')
        self.g=[grams(r[0]) for r in self.rows]
    def scores(self,q,mode):
        if mode!='mini':
            x=grams(q)
            lex=np.array([len(x&y)/max(1,(len(x)*len(y))**.5) for y in self.g])
            if mode=='text':return lex
        sem=self.vec@self.enc.encode([q])[0].astype('f')
        return sem if mode=='mini' else .85*sem+.15*lex
    def best(self,q,mode):
        s=self.scores(q,mode)
        i,j=np.argsort(-s)[:2]
        return self.rows[i],float(s[i]),float(s[i]-s[j])
    def lookup(self,q,mode,gate):
        if mode=='none':return None
        row,s,g=self.best(q,mode)
        a,b=gate[mode]
        return row[:2] if not row[4] and s>=a and g>=b else None
def calibrate(enc):
    ix=Index('cal',enc)
    gates={}
    for mode in modes[1:]:
        data=[(t0['target'],*ix.best(t0['q'],mode)) for t0 in read('cal.json')]
        def score(a,b):
            accepted=[(y,r[1]) for y,r,s,g in data if not r[4] and s>=a and g>=b]
            bad=sum(not y for y,_ in accepted)
            right=sum(y==z for y,z in accepted)
            return (-bad,right,-len(accepted),a,b)
        result=max(score(i/100,j/100) for i in range(0,101,2) for j in range(0,51,2))
        gates[mode]=result[-2:]
        print(mode,result,flush=True)
    save('gates.json',gates)
if __name__=='__main__':
    enc=Retriever()
    if sys.argv[1]=='cal':
        seed('cal',enc)
        calibrate(enc)
    else:
        assert read('gates.json')
        assert not ({norm(x) for r in dataset('cal') for x in r}&{norm(x) for r in dataset('test') for x in r})
        seed('test',enc)
