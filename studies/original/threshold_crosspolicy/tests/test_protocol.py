import unittest,tempfile,sys,copy
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from common import read_json
import study_protocol

class ProtocolTests(unittest.TestCase):
    def test_identical_protocol_reopens_and_source_is_frozen(self):
        ref=read_json(ROOT/'checkpoint_reference.json');split=read_json(ROOT/'reference_split.json')
        with tempfile.TemporaryDirectory()as t,patch.object(study_protocol,'metadata',return_value=(ref['metadata_hashes'],split,{})),patch.object(study_protocol,'configure'),patch.object(study_protocol,'environment',return_value=dict(gpu='CPU protocol fixture',torch='fixture')):
            data=Path(t)/'data';out=Path(t)/'out';data.mkdir()
            p,cfg=study_protocol.create(data,out)
            p2,_=study_protocol.create(data,out);self.assertEqual(p,p2);self.assertEqual(study_protocol.load(out),p)
            self.assertEqual(p['precision'],'bf16');self.assertFalse(cfg['numerical']['forward_fp32_retry']);self.assertTrue(cfg['evaluation']['test_time_augmentation'])
            self.assertEqual(len(p['methods']),10);self.assertFalse(p['training_performed'])
            with self.assertRaises(ValueError):study_protocol.create(data,out,memory_gib=6.)
    def test_wrong_prepared_export_rejected(self):
        split=read_json(ROOT/'reference_split.json')
        with tempfile.TemporaryDirectory()as t,patch.object(study_protocol,'metadata',return_value=({'wrong':'hash'},split,{})):
            with self.assertRaises(ValueError):study_protocol.create(Path(t)/'data',Path(t)/'out')
    def test_checkpoint_identity_checked_before_loading(self):
        with patch.object(study_protocol,'sha',return_value='incorrect'):
            with self.assertRaises(ValueError):study_protocol.validate_models(False)

if __name__=='__main__':unittest.main()
