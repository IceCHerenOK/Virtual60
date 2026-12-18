from run10 import *
import numpy as np,re,sqlite3,unicodedata
from collections import OrderedDict
root17=Path('v17')
def norm(s):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold().replace('ё','е')))
stop=set('как где искать куда лежат лежит находится находятся положили убрали хранятся хранится сложили дели для какой ящике котором нужно нужны мой в на с у и а'.split())
def terms(s):
    return [w for w in norm(s).split() if w not in stop] or norm(s).split()
def grams(s):
    return {w[j:j+3] for w in ('^'+x+'$' for x in terms(s)) for j in range(len(w)-2)}
def lexical(a,b):
    x,y=grams(a),grams(b)
    return len(x&y)/max(1,(len(x)*len(y))**.5)
class Engine:
    def __init__(self):
        self.tok=setup()
        self.m=load()
        self.tok.pad_token=self.tok.eos_token
    @t.inference_mode()
    def hidden(self,texts,semantic=False):
        result=[]
        for i in range(0,len(texts),16):
            tokens=self.tok(texts[i:i+16],padding=True,return_tensors='pt',truncation=True,max_length=256).to('cuda')
            valid=tokens.attention_mask
            h=self.m.model(input_ids=tokens.input_ids,output_hidden_states=semantic,use_cache=False)
            # Right padding never precedes a real token in causal attention.
            if semantic:
                x=h.hidden_states[14].float()
                result.append((x*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True))
            else:
                x=h.last_hidden_state[t.arange(len(valid),device='cuda'),valid.sum(1)-1]
                result.append(self.m.lm_head(x.contiguous()).float().argmax(-1))
        return t.cat(result).cpu()
    def encode(self,questions):
        x=self.hidden([' '.join(terms(q)) for q in questions],True)
        return F.normalize(x).numpy().astype('<f2')
    def codes(self,prompts):
        return [self.tok.decode([int(i)]) for i in self.hidden(prompts)]
def rank(query,vec,keys,dbvec):
    lex=np.array([lexical(query,k) for k in keys])
    a=dbvec.astype('f')
    if vec.size==384:
        sem=a@vec.astype("f")
        return lex,sem,.85*sem+.15*lex
    center=a.mean(0)
    a-=center
    b=vec.astype('f')-center
    sem=(a@b)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b)+1e-8)
    return lex,sem,.55*sem+.45*lex
def prompt(q,record=None):
    text='Номер ящика из записи.\nЗапись: Где соль? 412\nВопрос: Где искать соль?\nНомер: 412\n'
    if record:text+=f'Запись: {record[0]} {record[1]}\n'
    return text+f'Вопрос: {q}\nНомер: '
class Memory:
    def __init__(self,path,engine,limit=8):
        self.engine=engine
        self.limit=limit
        self.recent=OrderedDict()
        self.db=sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS facts (k TEXT PRIMARY KEY, question TEXT, answer TEXT, source TEXT, vector BLOB, confirmations INTEGER, conflict TEXT)')
    def close(self):self.db.close()
    def remember(self,q,answer,source,confirmed=False,resolve=False):
        k=norm(q)
        if not k or not answer.strip() or not source.strip():raise ValueError('empty record')
        if not confirmed:
            self.recent[k]=(q,answer,source)
            self.recent.move_to_end(k)
            if len(self.recent)>self.limit:self.recent.popitem(last=False)
            return 'pending'
        if source not in ('user','fixture'):raise ValueError('untrusted source')
        with self.db:
            r=self.db.execute('SELECT answer,conflict FROM facts WHERE k=?',(k,)).fetchone()
            if r and not resolve:
                if r[0]!=answer:
                    self.db.execute('UPDATE facts SET conflict=? WHERE k=?',(answer,k))
                    return 'conflict'
                if r[1] is not None:return 'conflict'
                self.db.execute('UPDATE facts SET confirmations=confirmations+1 WHERE k=?',(k,))
                status='merged'
            else:
                if resolve and (not r or r[1] is None or source!='user'):raise ValueError('no conflict to resolve')
                vec=self.engine.encode([q])[0].tobytes()
                self.db.execute('INSERT OR REPLACE INTO facts VALUES (?,?,?,?,?,1,NULL)',(k,q,answer,source,vec))
                status='resolved' if resolve else 'saved'
        self.recent.pop(k,None)
        return status
    def confirm(self,q):
        question,answer,_=self.recent[norm(q)]
        return self.remember(question,answer,'user',True)
    def forget(self,q):
        self.recent.pop(norm(q),None)
        with self.db:self.db.execute('DELETE FROM facts WHERE k=?',(norm(q),))
    def records(self):
        return self.db.execute('SELECT question,answer,source,vector,conflict FROM facts ORDER BY k').fetchall()
    def lookup(self,q,vec=None):
        rows=self.records()
        if not rows:return None
        for row in rows:
            if norm(q)==norm(row[0]):return None if row[4] else row[:3]
        if len(rows)<3:return None
        if vec is None:vec=self.engine.encode([q])[0]
        scores=rank(q,vec,[r[0] for r in rows],np.stack([np.frombuffer(r[3],'<f2') for r in rows]))[2]
        i,j=np.argsort(-scores)[:2]
        threshold,gap=(.50,.08) if vec.size==384 else (.30,.10)
        if scores[i]<threshold or scores[i]-scores[j]<gap or rows[i][4]:return None
        return rows[i][:3]
class Retriever:
    def __init__(self, *, spin=True):
        import sys
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tk=Tokenizer.from_file(str(root17/'tokenizer.json'))
        self.tk.enable_padding(pad_id=self.tk.token_to_id('<pad>'),pad_token='<pad>')
        self.tk.enable_truncation(max_length=128)
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=2
        if not spin:
            opts.add_session_config_entry("session.intra_op.allow_spinning","0")
        self.session=ort.InferenceSession(str(root17/'encoder.onnx'),opts,providers=['CPUExecutionProvider'])
    def encode(self,questions):
        batch=self.tk.encode_batch([' '.join(terms(q)) for q in questions])
        mask=np.array([x.attention_mask for x in batch],dtype=np.int64)
        data=dict(input_ids=np.array([x.ids for x in batch],dtype=np.int64),attention_mask=mask,token_type_ids=np.zeros_like(mask))
        h=self.session.run(None,{x.name:data[x.name] for x in self.session.get_inputs()})[0]
        x=(h*mask[:,:,None]).sum(1) if h.ndim==3 else h
        return (x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)).astype('<f2')

class Combined(Engine,Retriever):
    def __init__(self):
        Retriever.__init__(self)
        Engine.__init__(self)
    encode=Retriever.encode
