from pathlib import Path
import tempfile
import unittest
from workbench import make_command


class WorkbenchTests(unittest.TestCase):
    def test_paths_with_spaces_and_workflow_specific_flags(self):
        with tempfile.TemporaryDirectory(prefix='isles with spaces ') as tmp:
            root=Path(tmp)
            for name in ['portable.py','python','split.json','best.pt','case.npz','frozen.json']:(root/name).touch()
            v=dict(root=str(root),python=str(root/'python'),data=str(root),out=str(root/'new output'),
                device='mps',patch='32',variant='L_DWI_ADC',steps='10',smoke=True,resume=True,
                checkpoint=str(root/'best.pt'),input=str(root/'case.npz'),split='test',freeze=str(root/'frozen.json'),predictions=True)
            for action in ['train','predict','evaluate','freeze']:
                v['action']=action;cmd=make_command(v)
                self.assertEqual(cmd[3],action)
                self.assertEqual(Path(cmd[cmd.index('--out')+1]), (root/'new output').resolve())
                self.assertEqual('--resume' in cmd,action=='train')
                self.assertEqual('--checkpoint' in cmd,action!='train')
                self.assertEqual('--freeze' in cmd,action=='evaluate')

    def test_missing_interpreter_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'portable.py').touch()
            with self.assertRaises(ValueError):make_command(dict(root=str(root),python=str(root/'absent')))
