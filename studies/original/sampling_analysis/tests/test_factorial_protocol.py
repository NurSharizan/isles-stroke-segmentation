"""Inspect all four full-budget policies and their actual shared initialization."""
import unittest,tempfile,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'gpu_core'));sys.path.insert(0,str(ROOT))
from result_io import read
import worker

class FactorialProtocolTests(unittest.TestCase):
    def test_same_checkpoint_reference_drift_guard(self):
        import shutil
        import pandas as pd
        split=read(ROOT/'reference_split.json');p=dict(val_ids=split['val'])
        with tempfile.TemporaryDirectory()as t:
            out=Path(t);dest=out/'evaluations/val/baseline';dest.mkdir(parents=True)
            for grid in ['native','prepared']:
                shutil.copyfile(ROOT/'gpu_core/baseline_reference/val'/f'L_DWI_ADC_{grid}.csv',dest/f'{grid}_per_case.csv')
            worker.baseline_reproduction(out,p,'val')
            self.assertFalse(read(out/'evaluations/val/baseline_reproduction.json')['review_required'])
            f=dest/'native_per_case.csv';df=pd.read_csv(f);df['dice']+=.01;df.to_csv(f,index=False)
            with self.assertRaises(ValueError):worker.baseline_reproduction(out,p,'val')

    def test_four_cells_share_actual_initial_weights_and_fixed_precision(self):
        split=read(ROOT/'reference_split.json');protocols=[]
        with tempfile.TemporaryDirectory()as t,patch('data_checks.metadata',return_value=({},split,{})),patch.object(worker,'configure'),patch.object(worker,'environment',return_value={'test':'CPU protocol construction only'}):
            for cell in worker.FACTORIAL:
                p=worker.create_factorial('unused',Path(t)/cell,2026,cell)
                protocols.append(p);self.assertEqual(p['config']['precision'],'bf16');self.assertEqual(p['config']['optimizer_steps'],45000)
                self.assertFalse(p['config']['numerical']['forward_fp32_retry']);self.assertEqual(p['val_ids'],split['val']);self.assertEqual(p['test_ids'],split['test'])
                policy=worker.FACTORIAL[cell];self.assertEqual(len(p['train_ids']),175 if policy['keep_duplicates']else 173)
                self.assertEqual(p['config']['sampling']['augmentation_enabled'],policy['augmentation'])
                if policy['keep_duplicates']:
                    self.assertEqual(p['resolved_sampling_weights']['sub-strokecase0090'],.5);self.assertEqual(sum(p['resolved_sampling_weights'].values()),174)
                else:self.assertNotIn('sub-strokecase0090',p['train_ids'])
            self.assertEqual(len({p['initial_state_sha256']for p in protocols}),1)

if __name__=='__main__':unittest.main()
