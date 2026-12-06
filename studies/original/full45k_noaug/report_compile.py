"""Compile the actual IEEE source; reject stale/failed PDFs and non-eight-page output."""
import shutil
import os
import subprocess
from pathlib import Path
from common import write_json,sha

def compile_report(folder,metadata):
    folder=Path(folder);metadata=dict(metadata,compiled=False);write_json(folder/'REPORT_STATUS.json',metadata)
    compilers=[]
    if shutil.which('pdflatex'):compilers.append(([shutil.which('pdflatex'),'-no-shell-escape','-interaction=nonstopmode','-halt-on-error','-file-line-error','report.tex'],2,'pdflatex'))
    if not compilers:raise RuntimeError('IEEE report.tex is generated. Install complete MiKTeX/TeX Live (pdflatex) with all required packages/fonts, then rerun the report stage.')
    logs=[];success=None
    for command,passes,name in compilers:
        ok=True
        for _ in range(passes):
            result=subprocess.run(command,cwd=folder,capture_output=True,text=True,timeout=60,env=dict(os.environ,MKTEXFMT='0',MKTEXPK='0',MKTEXTFM='0'))
            logs.append('COMPILER '+name+'\n'+result.stdout+result.stderr)
            if result.returncode:ok=False;break
        if ok:success=name;break
    (folder/'compile_output.txt').write_text('\n\n'.join(logs),encoding='utf-8')
    if not success:raise RuntimeError('IEEE compilation failed. Inspect '+str(folder/'compile_output.txt')+'. Install missing LaTeX packages/cache first; the package does not fetch a remote TeX bundle. No completed PDF is claimed.')
    from pypdf import PdfReader
    pages=len(PdfReader(folder/'report.pdf').pages)
    metadata.update(compiler=success,pages=pages,source_tex_sha256=sha(folder/'report.tex'))
    if pages!=8:
        write_json(folder/'REPORT_STATUS.json',metadata);raise RuntimeError(f'IEEE report has {pages} pages, expected8. Adjust the editable report.tex and run finalize_report.py; no submission-ready status is granted.')
    metadata.update(compiled=True,pdf_sha256=sha(folder/'report.pdf'));write_json(folder/'REPORT_STATUS.json',metadata);return metadata
