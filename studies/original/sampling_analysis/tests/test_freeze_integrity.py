"""Exercise a complete two-seed freeze and reject subsequent artifact mutation."""
import unittest,tempfile,json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from result_io import read,write,sha
from study_summary import SCREEN,freeze_study

def fixture(root):
    cfg=read(ROOT/'gpu_core/configs/common.json');cfg.update(optimizer_steps=3000,validation_interval=1000,checkpoint_interval=100)
    split=read(ROOT/'reference_split.json')
    for seed in [2026,2027]:
        folder=root/f'seed_{seed}';folder.mkdir()
        p=dict(smoke=False,config=cfg,arms={x:{}for x in SCREEN},seed=seed,environment={},metadata_hashes={},source_hashes={})
        p['signature']=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest();write(folder/'STUDY_PROTOCOL.json',p)
        for arm in ['baseline']+SCREEN:
            cp=folder/('inputs/runs/L_DWI_ADC/best.pt'if arm=='baseline'else f'runs/{arm}/best.pt');cp.parent.mkdir(parents=True,exist_ok=True);cp.write_bytes(b'identical-start'if arm=='baseline'else arm.encode())
            if arm!='baseline':
                run=cp.parent;(run/'last.pt').write_bytes(b'last');(run/'sample_log.csv').write_text('fixture')
                write(run/'completed.json',dict(steps=3000,study_signature=p['signature'],best_sha256=sha(cp),last_sha256=sha(run/'last.pt'),sample_log_sha256=sha(run/'sample_log.csv')))
            val=folder/'evaluations/val'/arm;val.mkdir(parents=True)
            write(val/'COMPLETE.json',dict(identity=dict(study_signature=p['signature'],ids=split['val'],checkpoint_sha256=sha(cp)),files={},summary=dict(native=dict(dice=.8 if arm=='baseline'else .79))))

class FreezeIntegrityTests(unittest.TestCase):
    def test_complete_study_freezes_without_test_data(self):
        with tempfile.TemporaryDirectory()as t:
            t=Path(t);fixture(t);r=freeze_study(t);self.assertEqual(r['validation_selected_condition'],'baseline');self.assertEqual(r['deployment_seed'],2026)
            self.assertEqual(r,freeze_study(t,write=False))
            self.assertFalse((t/'evaluations/test').exists())
    def test_changed_checkpoint_blocks_test(self):
        with tempfile.TemporaryDirectory()as t:
            t=Path(t);fixture(t);freeze_study(t);(t/'seed_2026/runs/S1_components/best.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):freeze_study(t,write=False)
    def test_incomplete_other_seed_blocks_freeze(self):
        with tempfile.TemporaryDirectory()as t:
            t=Path(t);fixture(t);(t/'seed_2027/runs/S3_combination/completed.json').unlink()
            with self.assertRaises(FileNotFoundError):freeze_study(t)

    def test_export_contains_baseline_winner_as_portable_deployment_weights(self):
        import zipfile
        from run_all import export
        with tempfile.TemporaryDirectory()as t:
            t=Path(t);study=t/'sampling_loss_study';study.mkdir();fixture(study);freeze_study(study)
            export(dict(output=str(t)))
            with zipfile.ZipFile(t/'ISLES_FINAL_STUDY_RESULTS.zip')as z:
                self.assertIn('deployment/screen_selected.pt',z.namelist())
                self.assertEqual(z.read('deployment/screen_selected.pt'),b'identical-start')
                self.assertFalse(any('/inputs/'in n for n in z.namelist()))

if __name__=='__main__':unittest.main()
