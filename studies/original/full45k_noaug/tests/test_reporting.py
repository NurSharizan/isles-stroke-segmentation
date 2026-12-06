"""Exercise full comparison, cohort analysis, IEEE compilation, slides and video on synthetic fixtures."""
import shutil
import os
import contextlib
import io
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
import pandas as pd
from pypdf import PdfReader
from common import read_json
from fixture_results import make_fixture
from compare_models import compare
from cohorts import analyze
from learning_curves import plot
import make_report
import make_presentation
from make_demo import make
from audit_submission import audit

class ReportingTests(unittest.TestCase):
    def test_comparison_cohorts_and_final_materials_without_real_scores(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);work,doc_source=make_fixture(root);rows=compare(work);self.assertEqual(len(rows),8)
            analyze(work);plot(root)
            pairs=pd.read_csv(work/'comparison/paired_differences.csv');self.assertEqual(len(pairs),120)
            cohorts=read_json(work/'comparison/reference_cohorts.json')['cohorts'];self.assertTrue(cohorts['small_infarct_total_le_1ml']);self.assertTrue(cohorts['multifocal']);self.assertTrue(cohorts['large_total_gt10ml'])
            with patch.object(make_report,'ROOT',doc_source),patch.object(make_presentation,'ROOT',doc_source):
                report=make_report.build(root,compile_pdf=os.environ.get('PROJECT1_TEST_COMPILE_PDF')=='1')
                if (report/'report.pdf').exists():self.assertEqual(len(PdfReader(report/'report.pdf').pages),8)
                source=(report/'report.tex').read_text()
                self.assertIn('173 active training',source);self.assertIn('All transform augmentation is disabled',source)
                self.assertNotIn('half sampling weight per record',source)
                deck=make_presentation.build(root);self.assertGreater(deck.stat().st_size,10000)
            video=make(root);self.assertGreater(video.stat().st_size,10000)
            # These deliberately incomplete fixtures must be rejected; suppress the
            # expected missing-artifact list so it is not mistaken for a real run.
            with contextlib.redirect_stdout(io.StringIO()):result=audit(root)
            self.assertFalse(result['submission_ready'],'A synthetic fixture must never pass as a real completed project.')
            print('PASS: final auditor rejected the synthetic/incomplete fixture as expected.')

if __name__=='__main__':unittest.main()
