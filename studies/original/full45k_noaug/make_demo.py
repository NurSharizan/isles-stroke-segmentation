"""Generate an MP4 results demonstration from actual metrics and same-case overlays."""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image,ImageOps,ImageDraw,ImageFont
from common import VARIANTS,read_json,write_json,sha
from make_report import LABELS

def make(out):
    import imageio.v2 as imageio
    import imageio_ffmpeg
    out=Path(out);comp=out/'evaluations/test/comparison';protocol=read_json(out/'evaluations/test/protocol.json')
    if protocol['smoke'] or len(protocol['ids'])!=50:raise ValueError('Demo requires the final 50-patient evaluation.')
    summary=pd.read_csv(comp/'model_summary.csv');summary=summary[summary.grid=='native'];gallery=read_json(comp/'reference_cohorts.json')['selected_gallery_cases']
    folder=out/'submission_materials';folder.mkdir(exist_ok=True);path=folder/'demonstration.mp4'
    candidates=[Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/arial.ttf']
    font=next((ImageFont.truetype(str(p),25) for p in candidates if p.exists()),ImageFont.load_default())
    def frame(title,subtitle='',image=None,lines=None):
        canvas=Image.new('RGB',(1280,720),'white');d=ImageDraw.Draw(canvas);d.text((28,15),title,fill='#17374b',font=font)
        d.text((28,55),subtitle,fill='#35586c',font=font)
        if image:
            with Image.open(image) as source_image:content=ImageOps.contain(source_image.convert('RGB'),(1220,590))
            canvas.paste(content,((1280-content.width)//2,110+(590-content.height)//2))
        for i,text in enumerate(lines or []):d.text((35,140+i*65),text,fill='#18394d',font=font)
        return np.asarray(canvas)
    frames=[(frame('Project 1: EfficientMedNeXt stroke segmentation','Four full-budget checkpoints; same 50 held-out patients',lines=[
        'Input: DWI + ADC (DWI-only ablation also included)','Prepare 1 mm volumes > 96-cubed GPU windows > binary lesion mask',
        'Compare with supplied reference; report case-level accuracy and efficiency','Green: overlap | Blue: missed reference | Red: extra prediction']),4)]
    for _,row in summary.iterrows():
        frames.append((frame(LABELS[row.model]+' | final native-grid metrics',lines=[f'Dice {row.dice:.3f} | lesion F1 {row.lesion_f1:.3f}',
            f'HD95 {row.hd95_mm:.2f} mm | defined {int(row.hd95_mm_n_defined)}/50',
            f'{row.inference_seconds:.2f} seconds/case | peak allocated {row.peak_allocated_max_gib:.2f} GiB',
            'Single training seed; local test evaluation, not an official challenge submission']),3))
    for group in ['small_infarct_total_le_1ml','multifocal','large_total_gt10ml']:
        if group not in gallery:continue
        cid=gallery[group]
        for variant in VARIANTS:
            frames.append((frame(LABELS[variant]+' | '+group,cid+' | same reference-selected patient across models',
                out/'evaluations/test'/variant/'overlays'/f'{cid}.png'),3))
    fps=2;writer=imageio.get_writer(str(path),fps=fps,codec='libx264',quality=8,macro_block_size=16)
    try:
        for array,seconds in frames:
            for _ in range(seconds*fps):writer.append_data(array)
    finally:writer.close()
    write_json(folder/'demo_status.json',dict(sha256=sha(path),fps=fps,duration_seconds=sum(s for _,s in frames),
        source='Actual held-out outputs and reference-selected overlays',note='Results demonstration; add a live screen recording if specifically requested by the instructor.'))
    print('Saved:',path);return path

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);make(p.parse_args().out)
