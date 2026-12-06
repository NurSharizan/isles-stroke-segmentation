"""Synthetic report integration check. These fixtures are never study results."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from common import conditions,write_json,write_csv,METRICS

class AnalysisTests(unittest.TestCase):
    def test_complete_factorial_report(self):
        from analyze import analyze
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            identity=dict(smoke=False,steps=2000,seeds=[2026,2027],precision='fp16',gpu='SYNTHETIC_TEST',code_hashes={},data_fingerprint='synthetic',versions={})
            write_json(root/'study_config.json',identity)
            ids=[f'synthetic{i:02}' for i in range(25)]
            for c in conditions():
                for seed in identity['seeds']:
                    run=root/'runs'/f'{c["condition"]}_seed{seed}'
                    write_json(run/'config.json',dict(identity,condition=c,seed=seed,milestones=[1000,1500,2000],validation_ids=ids))
                    score=.5+.01*c['remove_duplicates']+.02*c['augmentation']-.005*c['remove_empty']+.001*(seed-2026)
                    write_json(run/'completed.json',dict(smoke=False,successful_optimizer_steps=2000,attempted_updates=2000,best_step=2000,screening_dice=score,total_logged_update_seconds=4000))
                    write_csv(run/'training_loss.csv',[dict(step=1,loss=1.,seconds=2.),dict(step=2000,loss=.5,seconds=2.)])
                    write_csv(run/'validation_history.csv',[dict(step=s,prepared_dice=score) for s in [1000,1500,2000]])
                    for grid in ['prepared','native']:
                        rows=[]
                        for index,cid in enumerate(ids):
                            row={m:score for m in METRICS}
                            row.update(case_id=cid,step=2000,grid=grid,empty_target=False,target_voxels=10,predicted_voxels=12,
                                hd95_status='both_nonempty',small_lesions=2,small_lesions_detected=1,reference_volume_ml=.01,predicted_volume_ml=.012,
                                inference_seconds=2.,gpu_peak_allocated_gib=1.,gpu_peak_reserved_gib=1.2)
                            rows.append(row)
                        for step in [1000,1500,2000]:write_csv(run/f'evaluation_step_{step}'/f'{grid}_per_case.csv',[dict(r,step=step) for r in rows])
                        write_csv(run/'best_evaluation'/f'{grid}_per_case.csv',rows)
                    write_json(run/'best_evaluation/COMPLETE.json',{'synthetic_test':True})
            analyze(root)
            report=(root/'analysis/REPORT.md').read_text()
            self.assertIn('16/16',report)
            self.assertEqual(len(pd.read_csv(root/'analysis/condition_summary.csv')),48)
            self.assertEqual(len(pd.read_csv(root/'analysis/paired_comparisons.csv')),560)
            effects=pd.read_csv(root/'analysis/factorial_effects_summary.csv')
            e=effects[(effects.grid=='prepared')&(effects.factors=='augmentation')&(effects.metric=='dice')]
            self.assertAlmostEqual(e.iloc[0]['mean'],.02)
            self.assertTrue((root/'analysis/patient_heatmap.png').is_file())

if __name__=='__main__':unittest.main()
