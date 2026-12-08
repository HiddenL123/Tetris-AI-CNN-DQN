import os, tempfile, unittest, copy
from pathlib import Path
import torch
from .context_spatial_v2 import *

def inputs(n=52,b=4):
    x=torch.randint(0,2,(b,1,20,10)).float(); s=torch.randn(b,n); a=torch.randn(b,5)
    s[:,:7]=torch.randint(-1,7,(b,7)).float(); a[:,3]=torch.randint(0,7,(b,)).float()
    return x,s,a

class Tests(unittest.TestCase):
    def setUp(self): torch.manual_seed(42)
    def test_variants(self):
        for enc,cross,sa in [('onehot',False,False),('flat',False,False),('mask',False,False),('mask',True,False),('mask',True,True),('hybrid',True,False)]:
            m=ContextSpatialV2(encoding=enc,cross_attention=cross,self_attention=sa)
            y=m(*inputs()); self.assertEqual(y.shape,(4,1)); self.assertTrue(torch.isfinite(y).all()); y.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
            print(enc,cross,sa,sum(p.numel() for p in m.parameters()))
    def test_attention_identity_and_learning(self):
        m=SpatialAttention(64,4); x=torch.randn(2,64,20,10); p=torch.randn(2,8,64)
        self.assertTrue(torch.equal(m(x,p),x)); m(x,p).square().mean().backward(); self.assertGreater(m.attn.out_proj.weight.grad.abs().sum().item(),0)
    def test_mask_status_and_external(self):
        x,s,a=inputs(); s[:,1]=-1; s[:,2]=-1; t=piece_tokens(s,a)
        self.assertTrue((t[:,1]==7).all()); self.assertTrue((t[:,2]==8).all())
        m=ContextSpatialV2(); hot=F.one_hot(t,9).float(); g=m.masks[t]; flags=hot[:,:,7:9]
        self.assertTrue(torch.equal(m(x,s,a),m.forward_geometry(x,s,a,g,flags)))
        g=g.clone(); g[:,0]=0; g[:,0,1:4,2]=1; g[:,0,2,1:4]=1
        self.assertTrue(torch.isfinite(m.forward_geometry(x,s,a,g,flags)).all())
        self.assertTrue((standard_masks()[:7].sum((1,2))==4).all())
    def test_aux_and_roundtrip(self):
        m=ContextSpatialV2(width=32,compression=8,encoding='hybrid',self_attention=True,auxiliary=True); x=inputs()
        q,z=m.forward_aux(*x); self.assertEqual(z.shape,(4,len(AUX_NAMES))); self.assertTrue(torch.equal(q,m(*x)))
        (q.square().mean()+z.square().mean()).backward()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.pth'; save_weights(m,p); n=load_weights(p); self.assertEqual(n.config,m.config); torch.testing.assert_close(n(*x),m(*x))
            with self.assertRaises(FileExistsError): save_weights(m,p)
    def test_champions(self):
        for name in ('CHAMPION_1','CHAMPION_2'):
            path=os.environ.get(name)
            if not path: self.skipTest('Set both CHAMPION_1 and CHAMPION_2 paths')
            m=ChampionResidualV2.from_checkpoint(path); x=inputs(m.scalar_feature_dim)
            self.assertTrue(torch.equal(m(*x),m.base(*x))); self.assertTrue(torch.equal(m(*x).argmax(),m.base(*x).argmax()))
            before={k:v.clone() for k,v in m.base.state_dict().items()}; m.train(); self.assertFalse(m.base.training)
            for _ in range(2):
                m.optimizer.zero_grad(); (m(*x)-1).square().mean().backward(); m.optimizer.step()
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in m.base.parameters()))
            self.assertTrue(all(torch.equal(v,before[k]) for k,v in m.base.state_dict().items()))
            self.assertGreater(m.delta(*x).abs().sum().item(),0)
            target=copy.deepcopy(m).eval().requires_grad_(False); torch.testing.assert_close(target(*x),m(*x))
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'m.pth'; save_weights(m,p); n=load_weights(p); torch.testing.assert_close(m(*x),n(*x)); self.assertTrue(all(not p.requires_grad for p in n.base.parameters()))
            print(name,'passed')
if __name__=='__main__': torch.set_num_threads(2); unittest.main()
