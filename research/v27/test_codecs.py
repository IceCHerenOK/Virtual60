"""Run from virtual60: python -B -m unittest -v v27.test_codecs"""
import hashlib
import struct
import unittest
import numpy as np
from v27 import codecs as c


class CodecTest(unittest.TestCase):
    def test_budget_examples(self):
        for sh,tiles in [((1,1),1),((1,65),1),((1024,64),1),((1025,64),2),
                         ((1536,1536),36),((256,1536),6),((8960,1536),210)]:
            self.assertEqual(c.byte_budget(sh),32+10784*tiles)
        for sh in ((0,1),(3,-1),(4.5,2)):
            with self.assertRaises(ValueError):c.byte_budget(sh)

    def test_noncontiguous_layout_inverse(self):
        # Distinct exact labels across tiles/slabs. Detect col/row swaps or dropped tails.
        src=np.arange(1027*263,dtype="f4").reshape(1027,263)[:,::2]
        out=np.zeros_like(src)
        for i,t in enumerate(c._tiles(src)):c._untile(out,i,t)
        np.testing.assert_array_equal(src,out)

    def test_not_signed_overflow(self):
        src=np.array([[0, -0.5, 0.75],[-0.5,1.0,-0.75]])
        blobs=c.fit_methods(src)
        self.assertEqual(set(blobs),{"group_scalar","best_no_route","safe_route"})
        for b in blobs.values():
            self.assertEqual(len(b),10816)
            out=c.decode(b); self.assertEqual(out.dtype,np.dtype("f4"))
            self.assertEqual(out.shape,src.shape);self.assertTrue(np.all(np.isfinite(out)))
        self.assertLessEqual(np.linalg.norm(c.decode(blobs["safe_route"])-src),
                             np.linalg.norm(c.decode(blobs["best_no_route"])-src)+1.e-6)

    def test_safe_and_tie(self):
        x=np.zeros((3,71));b=c.fit_methods(x)
        self.assertEqual(b["best_no_route"],b["safe_route"])
        for blob in b.values():np.testing.assert_array_equal(c.decode(blob),x)

    def test_packed_scalar_control(self):
        x=np.random.default_rng(1409).standard_normal((1024,64))*.026
        choices=c._scalar_candidates(x);self.assertEqual(len(choices),3)
        self.assertTrue(all(len(b)==10784 for b in choices))
        scores=[np.square(c.dense(b)-x).sum() for b in choices]
        self.assertEqual(c._scalar_fit(x),choices[int(np.argmin(scores))])
        for b in choices:
            vals=c.dense(b);self.assertEqual(vals.shape,x.shape)
            self.assertTrue(np.isfinite(vals).all())
            self.assertLess(np.linalg.norm(vals-x),.7*np.linalg.norm(x))
        # Verify the upgraded mixed high bit plane is not padding.
        mix=bytearray(choices[2]); j=mix[9248]; off=9248+5*41
        pre=c.dense(bytes(mix)).ravel();mix[off]^=1;post=c.dense(bytes(mix)).ravel()
        np.testing.assert_array_equal(np.flatnonzero(pre!=post),[int(j)*256])
        with self.assertRaises(ValueError):c.dense(bytes(mix[:-1]+b"\x01"))

    def test_manual_ordinary_dequant(self):
        # A two-valued block must reconstruct EXACTLY from the affine scalar wire.
        x=np.tile(np.array([1.5,-.5],dtype="f8"),32768).reshape(1024,64)
        affine,sym,mix=c._scalar_candidates(x)
        self.assertEqual(affine[32:36],struct.pack("<ee",-.5,1.5))
        self.assertEqual(affine[2592],0x55)
        np.testing.assert_array_equal(c.dense(affine),x)
        np.testing.assert_array_equal(c.dense(mix),x)
        self.assertGreater(np.linalg.norm(c.dense(sym)-x),0.)

    def test_refuse_bad_inputs_and_corruption(self):
        for x in (np.ones(3),np.ones((0,2)),np.array([[np.inf]]),np.array([[float('nan')]]),np.array([[2+.3j]]),np.array([['x']])):
            with self.assertRaises(ValueError):c.fit_methods(x)
        b=c.fit_methods(np.zeros((1,1)))["safe_route"]
        for bad in (b[:-1],b+b'0',b[:31]+b"\xff"+b[32:],b[:32]+b'FAIL'+b[36:]):
            with self.assertRaises(ValueError):c.decode(bad)



if __name__=="__main__":unittest.main()
