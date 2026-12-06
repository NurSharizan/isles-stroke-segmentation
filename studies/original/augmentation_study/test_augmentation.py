"""Synthetic tests: never substitute these fixtures for patient results."""
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from profiles import profiles,ROOT
from augmentation_study import POLICY,create_implementation,compatible_baseline,expected_core_hashes
from common import write_json,write_csv,read_json,METRICS

class AugmentationTests(unittest.TestCase):
    def test_only_declared_ranges_change(self):
        p=profiles();a=p['A0_current']
        changed=lambda b:{k for k in a if a[k]!=b[k]}
        self.assertEqual(changed(p['A1_milder_spatial']),{'rotation_degrees_per_axis','spatial_scale_range'})
        self.assertEqual(changed(p['A2_stronger_intensity']),{'intensity_multiplier_range','intensity_offset_range','noise_std'})
        self.assertEqual(POLICY['n_train'],173);self.assertFalse(POLICY['remove_empty'])
        self.assertEqual(set(POLICY['exclude']),{'sub-strokecase0090','sub-strokecase0169'})

    def test_separate_profile_sources_and_no_silent_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            for profile,cfg in profiles().items():
                path=create_implementation(t,profile)
                self.assertEqual(read_json(path/'augmentation_config.json'),cfg)
                self.assertEqual(path,create_implementation(t,profile))
            bad=Path(t)/'implementations/A1_milder_spatial/train.py';bad.write_text('# changed')
            with self.assertRaises(ValueError):create_implementation(t,'A1_milder_spatial')

    def test_old_baseline_rejects_changed_hardware_before_reading_metrics(self):
        with tempfile.TemporaryDirectory() as t:
            cfg=dict(condition=POLICY,seed=2026,steps=2000,smoke=False,
                augmentation_config=profiles()['A0_current'],data_fingerprint='same',versions={'torch':'same'},
                gpu='different GPU',precision='fp16',validation_ids=['case'],milestones=[1000,1500,2000],
                code_hashes=read_json(ROOT/'LEGACY_CORE_HASHES.json'))
            folder=Path(t)/'runs/C04_seed2026';write_json(folder/'config.json',cfg)
            write_json(folder/'completed.json',dict(successful_optimizer_steps=2000,smoke=False))
            identity=dict(data_fingerprint='same',versions={'torch':'same'},gpu='expected GPU',precision='fp16')
            with self.assertRaisesRegex(ValueError,'gpu'):compatible_baseline(t,identity,2026,['case'])

    def test_complete_three_package_comparison(self):
        from compare_augmentation import compare
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);ids=[f'synthetic{i:02}' for i in range(25)]
            identity=dict(smoke=False,seeds=[2026,2027],precision='fp16',gpu='SYNTHETIC',versions={},data_fingerprint='fake',policy=POLICY)
            write_json(root/'augmentation_study.json',identity)
            for profile in profiles():
                delta={'A0_current':0.,'A1_milder_spatial':.01,'A2_stronger_intensity':-.01}[profile]
                for seed in identity['seeds']:
                    run=root/'runs'/profile/f'seed{seed}'
                    cfg=dict(identity,condition=POLICY,seed=seed,steps=2000,parameters=2193675,
                        validation_ids=ids,augmentation_config=dict(profiles()[profile],seed=seed),code_hashes=expected_core_hashes(profile))
                    write_json(run/'config.json',cfg)
                    write_json(run/'completed.json',dict(successful_optimizer_steps=2000,smoke=False,best_step=2000,total_logged_update_seconds=10))
                    write_csv(run/'validation_history.csv',[dict(step=s,prepared_dice=.5+delta) for s in [1000,1500,2000]])
                    for grid in ['prepared','native']:
                        rows=[]
                        for cid in ids:
                            row={m:.5+delta for m in METRICS}
                            row.update(case_id=cid,step=2000,grid=grid,empty_target=False,target_voxels=10,predicted_voxels=11,
                                hd95_status='both_nonempty',small_lesions=1,small_lesions_detected=1,
                                inference_seconds=1.,gpu_peak_allocated_gib=1.,gpu_peak_reserved_gib=1.2)
                            rows.append(row)
                        for step in [1000,1500,2000]:write_csv(run/f'evaluation_step_{step}'/f'{grid}_per_case.csv',[dict(r,step=step) for r in rows])
                        write_csv(run/'best_evaluation'/f'{grid}_per_case.csv',rows)
                    write_json(run/'best_evaluation/COMPLETE.json',dict(synthetic=True))
            compare(root)
            self.assertIn('6/6',(root/'comparison/REPORT.md').read_text())
            self.assertEqual(len(pd.read_csv(root/'comparison/package_summary.csv')),18)
            pairs=pd.read_csv(root/'comparison/paired_changes_by_seed.csv')
            values=pairs[(pairs.profile=='A1_milder_spatial')&(pairs.metric=='dice')&(pairs.grid=='prepared')].candidate_minus_current
            np.testing.assert_allclose(values,.01)
            self.assertTrue((root/'comparison/augmentation_comparison.png').is_file())

if __name__=='__main__':unittest.main()
