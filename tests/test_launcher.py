import tempfile
import unittest
from pathlib import Path
from launcher import command


class LauncherTests(unittest.TestCase):
    def test_paths_with_spaces_are_separate_arguments(self):
        with tempfile.TemporaryDirectory(prefix='isles spaces ') as tmp:
            root=Path(tmp)
            (root/'device_check.py').touch()
            interpreter=root/'python executable';interpreter.touch()
            argv=command(interpreter,root,'cpu','L_DWI_ADC','32',root/'new output.json')
            self.assertEqual(argv[0],str(interpreter))
            self.assertEqual(Path(argv[2]), (root/'device_check.py').resolve())
            self.assertEqual(argv[-1],str(root/'new output.json'))

    def test_existing_report_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'device_check.py').touch();(root/'python').touch()
            report=root/'result.json';report.write_text('original')
            with self.assertRaises(ValueError):
                command(root/'python',root,'cpu','L_DWI_ADC',32,report)
            self.assertEqual(report.read_text(),'original')
