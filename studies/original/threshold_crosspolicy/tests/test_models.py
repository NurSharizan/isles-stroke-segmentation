import unittest,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

class ActualCheckpointTests(unittest.TestCase):
    def test_both_actual_bundled_checkpoints_and_architecture(self):
        from study_protocol import validate_models
        from finetune_model import load_inference
        import torch
        torch.set_num_threads(2);models=validate_models()
        for role in ['N','C']:
            model=load_inference(ROOT/models[role]['filename'],models[role]['dropout'],'cpu')
            self.assertEqual(sum(p.numel()for p in model.parameters()),2193675)
            self.assertFalse(model.training)
            for layer in model.modules():
                if isinstance(layer,torch.nn.Dropout3d):self.assertFalse(layer.training)
            with torch.no_grad():out=model(torch.zeros((1,2,32,32,32)))
            values=out if isinstance(out,(list,tuple))else[out]
            self.assertTrue(all(torch.isfinite(x).all()for x in values));self.assertEqual(tuple(values[0].shape),(1,2,32,32,32))

if __name__=='__main__':unittest.main()
