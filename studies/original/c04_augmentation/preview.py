"""Training-only paired unaugmented/augmented previews; supplied masks, not predictions."""
import argparse
from pathlib import Path
import numpy as np
from common import settings,write_json,write_csv,DUPLICATES
from augment import PatchSampler
from training_policy import TrainingSampler

def preview(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c=settings();on=TrainingSampler(data,c['augmentation'],c['seed']);off=PatchSampler(data,c['augmentation'],c['seed'],False,DUPLICATES)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for i in range(12):
        x,y,m=on.sample();a,b,n=off.sample()
        if m['case_id']!=n['case_id']:raise ValueError('Draw patient mismatch.')
        fig,axs=plt.subplots(2,3,figsize=(9,6))
        for row,(image,mask,name,meta)in enumerate([(a,b,'No augmentation',n),(x,y,'Original augmentation',m)]):
            z=int(np.argmax(mask.sum((0,1))))if mask.any()else 48
            for col in range(3):
                axs[row,col].imshow(image[min(col,1),:,:,z].T,cmap='gray',origin='lower',vmin=-2,vmax=3)
                if col==2:
                    rgba=np.zeros(mask[:,:,z].T.shape+(4,));rgba[mask[:,:,z].T.astype(bool)]=[1,0,0,.7];axs[row,col].imshow(rgba,origin='lower')
                axs[row,col].axis('off');axs[row,col].set_title(name+' '+['DWI','ADC','supplied mask'][col],fontsize=9)
        fig.suptitle(m['case_id']+' | paired patient draw; accepted crop/slice may differ after augmentation\nSupplied-label previews, not accuracy results.',fontsize=9);fig.tight_layout();fig.savefig(out/f'{i:02d}_{m["case_id"]}.png',dpi=130);plt.close(fig)
        rows.append(dict(index=i,case_id=m['case_id'],parameters=str(m['parameters']),aug_lesion_voxels=int(y.sum()),plain_lesion_voxels=int(b.sum()),fallback=m['fallback']))
    write_csv(out/'preview_log.csv',rows);write_json(out/'POLICY.json',dict(training_only=True,original_recipe=c['augmentation'],excluded=DUPLICATES,reference_labels_not_predictions=True))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args();preview(args.data,args.out)
