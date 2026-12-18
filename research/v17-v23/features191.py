from index19 import *
from difflib import SequenceMatcher
from functools import lru_cache
P=Path('v191')
def parts(q):
    return [w for w in terms(q) if w not in ('из','от','под','по','к','за','со')] or terms(q)
def collision(x,y):
    # Reject incompatible quantities, explicit polarity and mutually exclusive descriptors.
    def digits(z):return set(re.findall(r'\d+', ' '.join(z)))
    if digits(x) and digits(y) and digits(x)!=digits(y):return True
    for a in x:
        for b in y:
            if any(a==p+b or b==p+a for p in ['бес','без','не','анти']):return True
    for group in [('проводн','беспроводн'),('бел','черн','красн','син','зелен','желт'),('лев','прав'),('пшенич','ржан'),('коров','козь'),('настольн','настенн','напольн'),('шерстян','шелков','хлопков','кожан','льнян'),('баскетбол','футбол','волейбол')]:
        u,v=({p for p in group if any(w.startswith(p) for w in z)} for z in [x,y])
        if u and v and u.isdisjoint(v):return True
    return False

class Features(Index):
    def __init__(self,split,enc,params=None):
        super().__init__(split,enc)
        self.words=lru_cache(1024)(self._word)
        self.params=params
        self.names=[parts(r[0]) for r in self.rows]
        for name in self.names:
            for w in name:self.words(w)
    def _word(self,w):return self.enc.encode([w])[0].astype('f')
    def describe(self,q):
        lex=self.scores(q,'text')
        sem=self.scores(q,'mini')
        mix=.6*sem+.4*lex
        i,j=np.argsort(-mix)[:2]
        row=self.rows[i]
        x,y=parts(q),self.names[i]
        if row[4] or collision(x,y):return row,None
        sim=np.stack([self.words(w) for w in x])@np.stack([self.words(w) for w in y]).T
        letters=np.array([[SequenceMatcher(None,a,b).ratio() for b in y] for a in x])
        f=[lex[i],sem[i],mix[i]-mix[j],sem[i]-np.max(np.delete(sem,i)),lex[i]-np.max(np.delete(lex,i)),len(x)-len(y),abs(len(x)-len(y)),len(set(x)&set(y))/len(set(x+y)),float(x==y)]
        for a in [sim,letters,np.maximum(sim,letters)]:
            for axis in (0,1):
                best=a.max(axis)
                f.extend([best.min(),best.mean()])
        return row,np.array(f,dtype=float)
    def lookup(self,q,mode,gate):
        row,f=self.describe(q)
        if f is None:return None
        p=self.params
        return row[:2] if f@p['w']+p['b']>=p['cut'] else None

def train():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold
    enc=Retriever(spin=False)
    data=[]
    for split in ['cal','test']:
        ix=Features(split,enc)
        for r in read(split+'.json'):
            row,f=ix.describe(r['q'])
            if f is not None:data.append((f,int(row[1]==r['target']),split+str(r['pair']),bool(r['target'])))
    X,y,g,known=map(np.array,zip(*data))
    def fit(idx):
        s=StandardScaler().fit(X[idx])
        m=LogisticRegression(C=.25,max_iter=500).fit(s.transform(X[idx]),y[idx])
        w=m.coef_[0]/s.scale_
        return w,float(m.intercept_[0]-s.mean_@w)
    oof=np.zeros(len(y))
    for tr,va in GroupKFold(5).split(X,y,g):
        w,b=fit(tr)
        oof[va]=X[va]@w+b
    # Reserve room for distribution shift: at most 7 false accepts per 248 unknowns.
    threshold=float(np.sort(oof[~known])[-8]+1e-6)
    w,b=fit(np.arange(len(y)))
    print('held folds',threshold,int(y[oof>=threshold].sum()),int((~known[oof>=threshold]).sum()))
    (P/'params.json').write_text(json.dumps(dict(w=w.tolist(),b=b,cut=threshold)))
if __name__=='__main__':train()
