"""Create a concise final-results presentation with speaker notes from actual test outputs."""
import argparse
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from PIL import Image
from common import ROOT,VARIANTS,read_json,write_json,sha
from make_report import LABELS

def build(out):
    out=Path(out);folder=out/'submission_materials';folder.mkdir(exist_ok=True);comp=out/'evaluations/test/comparison'
    protocol=read_json(out/'evaluations/test/protocol.json')
    if protocol['smoke'] or len(protocol['ids'])!=50:raise ValueError('Final presentation requires the real 50-case evaluation.')
    team=read_json(ROOT/'team.json');df=pd.read_csv(comp/'model_summary.csv');native=df[df.grid=='native'];gallery=read_json(comp/'reference_cohorts.json')['selected_gallery_cases']
    prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
    def add(title,body,notes):
        slide=prs.slides.add_slide(prs.slide_layouts[6]);box=slide.shapes.add_textbox(Inches(.55),Inches(.35),Inches(12.2),Inches(.95));box.text_frame.word_wrap=True
        p=box.text_frame.paragraphs[0];p.text=title;p.font.size=Pt(26 if len(title)>55 else 28);p.font.bold=True;p.font.color.rgb=RGBColor(21,49,70)
        if body:
            frame=slide.shapes.add_textbox(Inches(.65),Inches(1.6),Inches(12),Inches(5.2)).text_frame;frame.word_wrap=True
            for i,line in enumerate(body):
                p=frame.paragraphs[0] if i==0 else frame.add_paragraph();p.text=line;p.font.size=Pt(22);p.space_after=Pt(18)
        slide.notes_slide.notes_text_frame.text=notes;return slide
    def picture(slide,path,left,top,width,height):
        path=Path(path)
        if not path.exists():return
        with Image.open(path) as source_image:w,h=source_image.size
        scale=min(width/w,height/h);ww=w*scale;hh=h*scale
        slide.shapes.add_picture(str(path),Inches(left+(width-ww)/2),Inches(top+(height-hh)/2),width=Inches(ww),height=Inches(hh))
    def table(slide,headers,rows):
        shape=slide.shapes.add_table(len(rows)+1,len(headers),Inches(.65),Inches(1.6),Inches(12),Inches(3.2));t=shape.table
        for i,row in enumerate([headers]+rows):
            for j,value in enumerate(row):
                cell=t.cell(i,j);cell.text=str(value)
                for p in cell.text_frame.paragraphs:
                    p.font.size=Pt(17);p.font.bold=i==0
                if i==0:cell.fill.solid();cell.fill.fore_color.rgb=RGBColor(220,235,240)
    add(team['title'],[', '.join(team['authors']),team['affiliation'],team['course']],
        'We compare four models that mark stroke lesions in three-dimensional MRI. These are final held-out results, not pilot scores.')
    add('Data and preparation',['250 archived records; active split: 173 training / 25 validation / 50 test','DWI and ADC; 1 mm grid; separate nonzero-voxel normalization','0090 and 0169 excluded from training; supplied empty masks retained','Lesion-aware 96-cubed patches; all transform augmentation OFF'],
        'The masks are the supplied training reference. Both duplicates are excluded; the other supplied masks remain. This policy is not medical verification. No augmentation and 173 active training cases deviate from the assignment baseline. All patient patches stay in one split.')
    precision=protocol['precision']
    add('Four models, one fixed training protocol',['EfficientMedNeXt-L DWI+ADC; M DWI+ADC; L DWI-only; 3D SegResNet','45,000 successful updates each; effective batch size 2',f'AdamW: learning rate 0.001, weight decay 0.08; {precision} mixed precision','Dice + cross-entropy; best checkpoint selected using validation Dice'],
        'The L-versus-M comparison tests the full-resolution decoder. The DWI-only comparison tests ADC contribution. The test set is evaluated after these choices are fixed.')
    slide=add('Final test accuracy: original annotation grid',[], 'Higher Dice and lesion F1 are better. Lower volume error, lesion-count error and HD95 are better. Read HD95 with its defined-case count; one-empty masks cannot have a standard boundary distance.')
    rows=[]
    for variant in VARIANTS:
        r=native[native.model==variant].iloc[0];rows.append([LABELS[variant],f'{r.dice:.3f}',f'{r.lesion_f1:.3f}',f'{r.avd_ml:.2f}',f'{r.ald:.2f}',f'{r.hd95_mm:.2f}',f'{int(r.hd95_mm_n_defined)}/50'])
    table(slide,['Model','Dice','F1','AVD mL','ALD','HD95 mm','HD95 n'],rows)
    slide=add('Small infarcts and decoder comparison',[], 'Small-infarct cases have total original reference volume at most one mL. The case-level F1 analysis is separate from the recall of individual small components. One seed does not establish statistical significance.')
    cohorts=pd.read_csv(comp/'cohort_metrics.csv');rows=[]
    for variant in VARIANTS:
        r=cohorts[(cohorts.model==variant)&(cohorts.grid=='native')&(cohorts.cohort=='small_infarct_total_le_1ml')].iloc[0]
        t=native[native.model==variant].iloc[0];rows.append([LABELS[variant],int(r.n_cases),f'{r.lesion_f1:.3f}',f'{t.small_lesion_micro_recall:.3f}'])
    table(slide,['Model','Small-infarct cases','Small-case F1','Small-component recall'],rows)
    slide=add('Inference efficiency',[], 'These are measured inference times and peak allocated GPU memory, in fresh processes without optimizer states. FLOPs use a declared analytic convention. Small model size does not guarantee faster execution.')
    table(slide,['Model','M parameters','Analytic GFLOPs','Seconds/case','Peak GiB'],[[LABELS[r.model],f'{r.parameters/1e6:.3f}',f'{r.arithmetic_gflops_fma2:.1f}',f'{r.inference_seconds:.2f}',f'{r.peak_allocated_max_gib:.2f}'] for _,r in native.iterrows()])
    slide=add('Training and validation',[], 'Each run completed the full budget. Validation selected a best checkpoint that may occur before the last step. Validation and test results have different roles.')
    picture(slide,out/'training_summary/learning_curves.png',.5,1.3,12.3,5.7)
    slide=add('Small lesion: L versus M',[], 'Green is overlap, blue is missed reference and red is extra prediction. The same patient was selected using reference size, not whichever model looked best.')
    if 'small_infarct_total_le_1ml' in gallery:
        cid=gallery['small_infarct_total_le_1ml']
        for variant,left in [('L_DWI_ADC',.5),('M_DWI_ADC',6.8)]:picture(slide,out/'evaluations/test'/variant/'overlays'/f'{cid}.png',left,1.25,6.,5.8)
    slide=add('Multifocal and large lesions',[], 'These examples were selected by reference lesion count and volume. The full package includes every test case, so conclusions need not rely on these examples.')
    for group,left in [('multifocal',.5),('large_total_gt10ml',6.8)]:
        if group in gallery:picture(slide,out/'evaluations/test/L_DWI_ADC/overlays'/f'{gallery[group]}.png',left,1.25,6.,5.8)
    add('Conclusions and limits',['Assess Dice, lesion F1, small-lesion detection and efficiency together','No automatic claim that the full-resolution decoder or ADC wins every endpoint','One full training seed; supplied-label uncertainty; explicit empty-mask policy','Source, split, configurations, checkpoints, per-case results and inference command included'],
        'State the measured differences from the tables. Do not claim clinical readiness or compare stroke Dice directly with another dataset in the paper. These runs change augmentation and duplicate inclusion together, so do not attribute a difference to only one factor or claim this is the original augmentation-required protocol.')
    path=folder/'final_presentation.pptx';prs.save(path);write_json(folder/'presentation_status.json',dict(slides=len(prs.slides),speaker_notes=True,sha256=sha(path),team=team));print('Saved:',path)
    return path

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);build(p.parse_args().out)
