import importlib.util
import unittest
import numpy as np

@unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch not installed')
class ModelTests(unittest.TestCase):
    def test_real_architecture_forward_backward_and_state_roundtrip(self):
        import torch
        from model import build_model
        from engine import loss_fn
        torch.set_num_threads(min(4,torch.get_num_threads()));torch.manual_seed(9)
        m=build_model();m.outside_block_checkpointing=False;m.train()
        x=torch.randn(1,2,32,32,32);target=torch.zeros(1,32,32,32,dtype=torch.long);target[:,8:15,10:16,12:20]=1
        out=m(x)
        self.assertEqual([list(t.shape[-3:]) for t in out],[[32]*3,[16]*3,[8]*3,[4]*3,[2]*3])
        loss=loss_fn(out,target);self.assertTrue(torch.isfinite(loss));loss.backward()
        gradients=[p.grad for p in m.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertTrue(any(g.abs().sum()>0 for g in gradients))
        import io
        stream=io.BytesIO();torch.save(m.state_dict(),stream);stream.seek(0)
        other=build_model();other.outside_block_checkpointing=False;other.load_state_dict(torch.load(stream,weights_only=True));other.eval();m.eval()
        with torch.no_grad():torch.testing.assert_close(m(x)[0],other(x)[0])
        # Exercise the actual outside-block checkpoint path used during training.
        m.train();m.zero_grad(set_to_none=True);m.outside_block_checkpointing=True
        checkpoint_loss=loss_fn(m(x),target);checkpoint_loss.backward()
        self.assertTrue(torch.isfinite(checkpoint_loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))

if __name__=='__main__':unittest.main()
