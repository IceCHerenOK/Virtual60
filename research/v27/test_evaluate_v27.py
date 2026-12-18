"""Entirely synthetic CPU tests; no Transformers, CUDA, public data, or model weights."""
import copy
import json
import math
import unittest
from types import SimpleNamespace

import torch
try:
    from . import evaluate as ev
except ImportError:
    import evaluate as ev


class ByteTokenizer:
    eos_token_id=256
    all_special_ids=[256]
    def encode(self,text,add_special_tokens=False):
        assert not add_special_tokens
        return list(text.encode('utf-8'))
    def decode(self,ids,**_):
        return bytes(ids).decode('utf-8')


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=torch.nn.Embedding(257,4)
        self.p=torch.nn.Linear(4,4,bias=False)
        self.head=torch.nn.Linear(4,257,bias=False)
    def forward(self,input_ids,use_cache=False):
        assert not use_cache
        x=self.emb(input_ids)
        h=self.p(x)
        return SimpleNamespace(logits=self.head(h))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
    def setUp(self):
        torch.manual_seed(2701)
        self.model=Toy().eval()
        self.documents=[dict(id='r',text='я!',lang='ru'),dict(id='e',text='abc!',lang='en')]
        self.docs=ev.prepare_records(ByteTokenizer(),self.documents)

    def test_denominators(self):
        for p in self.model.parameters():
            p.data.zero_()
        r=ev.score_reference(self.model,self.docs,rare_ids=[ord('!')])
        self.assertAlmostEqual(r['all']['bpt'],math.log2(257),places=5)
        self.assertEqual(r['all']['n_tokens'],7)
        self.assertEqual(r['all']['rare']['n_tokens'],2)
        self.assertEqual(r['all']['other']['n_tokens'],5)
        self.assertEqual(r['by_lang']['ru']['utf8_bytes'],3)
        self.assertEqual(r['by_lang']['en']['utf8_bytes'],4)
        # A tokenizer whose single atomic token encodes multiple UTF-8 bytes.
        class WordTokenizer(ByteTokenizer):
            def encode(self,text,**_): return [7]
            def decode(self,ids,**_): return 'яя'
        word=ev.prepare_records(WordTokenizer(),[dict(id='w',text='яя',lang='ru')])
        result=ev.score_reference(self.model,word)['all']
        self.assertEqual(result['n_tokens'],1)
        self.assertEqual(result['utf8_bytes'],4)
        self.assertAlmostEqual(result['bpb'],result['bpt']/4,places=9)
        self.assertIsNone(result['rare']['bpt'])

    def test_projection_and_capture(self):
        caps=ev.capture_inputs(self.model,['p'],self.docs)['p']
        self.assertEqual(set(caps),{'r','e'})
        self.assertFalse(self.model.p._forward_pre_hooks)
        self.assertTrue(torch.equal(caps['r'],self.model.emb(torch.tensor(self.docs[0]['ids'][:-1]))))
        w=self.model.p.weight
        exact=ev.projection_scores(w,w,caps,self.docs,row_chunk=1)
        self.assertEqual(exact['all']['ex'],0.)
        zero=ev.projection_scores(w,torch.zeros_like(w),caps,self.docs,row_chunk=3)
        self.assertAlmostEqual(zero['all']['ex'],1.)
        self.assertEqual(zero['all']['n_positions'],7)
        self.assertEqual(zero['by_doc']['r']['n_positions'],3)

    def test_cancellation_across_width(self):
        caps={r['id']:torch.ones(len(r['ids'])-1,2) for r in self.docs}
        w=torch.tensor([[0.,2.],[0.,3.],[0.,4.]])
        h=w+torch.tensor([1.,-1.]) # projections are equal despite per-column errors
        q=ev.projection_scores(w,h,caps,self.docs,row_chunk=2)
        self.assertEqual(q['all']['ex'],0.)
        self.assertEqual(q['all']['energy'],7.*29.)
        allzero=ev.projection_scores(w*0,h,caps,self.docs)
        self.assertIsNone(allzero['all']['ex'])

    def test_calibration_only_rarity(self):
        cal=ev.prepare_records(ByteTokenizer(),[dict(id='cr',lang='ru',text='!!!?',split='calibration'),
                                               dict(id='ce',lang='en',text='aaab',split='calibration')])
        g=ev.calibration_rarity(cal)
        self.assertEqual(g,{'ru':{'rare':[63],'frequent':[33]},'en':{'rare':[98],'frequent':[97]}})
        with self.assertRaises(ValueError): ev.calibration_rarity(cal+self.docs)
        b=ev.score_reference(self.model,self.docs,rare_ids=g)
        z=ev.patched_lm_scores(self.model,{'p':self.model.p.weight},self.docs,b,rare_ids=g)
        self.assertEqual(z['all']['rare']['n_tokens'],1)
        self.assertEqual(z['all']['frequent']['n_tokens'],2)
        self.assertEqual(z['all']['unseen']['n_tokens'],4)
        self.assertEqual(z['by_lang']['ru']['rare']['n_tokens'],0)
        self.assertIsNone(z['by_lang']['ru']['rare']['agreement'])

    def test_paired_conditions_and_restore(self):
        m=self.model
        base=ev.score_reference(m,self.docs,rare_ids=[ord('!')])
        ptr=m.p.weight.data_ptr()
        z=ev.patched_lm_scores(m,{'p':m.p.weight},self.docs,base,rare_ids=[ord('!')])
        self.assertEqual(z['all']['agreement'],1.)
        self.assertEqual(z['by_doc']['r']['agreement'],1.)
        self.assertEqual(z['all']['delta_bpt'],0.)
        self.assertTrue(z['restored_original_parameters'])
        self.assertEqual(m.p.weight.data_ptr(),ptr)
        self.assertEqual(ev.score_reference(m,self.docs)['by_doc']['e']['pred_ids'],base['by_doc']['e']['pred_ids'])
        ref_input=copy.deepcopy(self.docs); ref_input[0]['ids'][1]=55
        with self.assertRaises(ValueError):
            ev.patched_lm_scores(m,{'p':torch.zeros_like(m.p.weight)},ref_input,base,rare_ids=[ord('!')])
        self.assertEqual(m.p.weight.data_ptr(),ptr)
        with self.assertRaises(ValueError):
            ev.patched_lm_scores(m,{'p':m.p.weight},self.docs,base,rare_ids=())
        # Raw outputs have no non-JSON scalar, NaN, or Infinity when rare counts are absent.
        json.dumps(z,allow_nan=False)

    def test_fail_closed_and_partial_swap_rollback(self):
        with self.assertRaises(ValueError):
            ev.prepare_records(ByteTokenizer(),self.documents,max_input_tokens=2)
        with self.assertRaises(ValueError):
            ev.prepare_records(ByteTokenizer(),self.documents+self.documents)
        p,h=self.model.p.weight,self.model.head.weight
        with self.assertRaises(ValueError):
            with ev.patched_weights(self.model,{'p':p*0,'head':torch.zeros(2)}):
                self.fail("body must not execute")
        self.assertIs(self.model.p.weight,p); self.assertIs(self.model.head.weight,h)
        self.model.train()
        with self.assertRaises(ValueError): ev.capture_inputs(self.model,['p'],self.docs)


if __name__ == '__main__':
    unittest.main()
