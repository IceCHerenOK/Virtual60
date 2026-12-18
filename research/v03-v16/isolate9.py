from run8 import *
from common8 import original
@t.inference_mode()
def run():
    tok=setup()
    m=original()
    q=load()
    print('embedding only')
    m.model.embed_tokens,q.model.embed_tokens=q.model.embed_tokens,m.model.embed_tokens
    m.lm_head,q.lm_head=q.lm_head,m.lm_head
    evaluate(m,tok)
    print('layers only')
    evaluate(q,tok)
run()
