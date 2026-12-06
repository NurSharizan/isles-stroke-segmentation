"""Recompile a human-edited generated report.tex without overwriting the edits."""
import argparse
from pathlib import Path
from common import ROOT,read_json,sha
from report_compile import compile_report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();folder=a.out/'submission_materials/report'
    metadata=read_json(folder/'REPORT_STATUS.json')
    if metadata['team']!=read_json(ROOT/'team.json'):raise ValueError('Team metadata changed. Regenerate the report with updated authors before editing.')
    if metadata['comparison_sha256']!=sha(a.out/'evaluations/test/comparison/model_summary.csv'):raise ValueError('Test results changed. Regenerate the data tables instead of finalizing stale content.')
    print(compile_report(folder,metadata))
