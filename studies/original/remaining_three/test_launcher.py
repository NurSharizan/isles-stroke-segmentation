import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from run_remaining import command

class LauncherTests(unittest.TestCase):
    def test_full_budget_precision_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(stage='full',precision=None,runs=Path(d),data=Path(d),repo=Path(d))
            for v,precision in [('M_DWI_ADC','fp16'),('SegResNet_DWI_ADC','fp32'),('L_DWI','fp16')]:
                cmd,folder=command(args,v)
                self.assertEqual(cmd[cmd.index('--steps')+1],'45000')
                self.assertEqual(cmd[cmd.index('--precision')+1],precision)
                self.assertNotIn('--resume',cmd)
                folder.mkdir();(folder/'last.pt').touch()
                self.assertIn('--resume',command(args,v)[0])
    def test_pilot_is_separate(self):
        args=SimpleNamespace(stage='pilot',precision=None,runs=Path('runs'),data=Path('data'),repo=Path('repo'))
        cmd,pilot=command(args,'SegResNet_DWI_ADC')
        self.assertEqual(cmd[cmd.index('--steps')+1],'1000')
        args.stage='full'
        self.assertNotEqual(pilot,command(args,'SegResNet_DWI_ADC')[1])
if __name__=='__main__':unittest.main()
