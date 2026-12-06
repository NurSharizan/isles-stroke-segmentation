"""Export matched before/after patches from training only, without training a model."""
import argparse
from pathlib import Path
import numpy as np
from common import ROOT,read_json,write_csv,metadata,DUPLICATES
from augment import PatchSampler,draw_parameters,resample_patch

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--count',type=int,default=24);a=p.parse_args()
    if a.out.resolve().is_relative_to(a.data.resolve()):raise ValueError('Output must be outside the data directory.')
    metadata(a.data);config=read_json(ROOT/'augmentation_config.json')
    sampler=PatchSampler(a.data,config,2026,False,exclude=DUPLICATES);rng=np.random.default_rng(735)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    a.out.mkdir(parents=True,exist_ok=True);rows=[]
    for i in range(a.count):
        x,y,meta=sampler.sample();cid=meta['case_id'];image,mask,_=sampler.load(cid)
        params=draw_parameters(rng,config);xa,ya,ma=resample_patch(image,mask,meta['center_input_voxels'],params,rng,config)
        z=int(np.argmax(y.sum((0,1)))) if y.any() else 48
        fig,axs=plt.subplots(2,3,figsize=(9,6))
        for row,(im,gt,label) in enumerate([(x,y,'Before'),(xa,ya,'After')]):
            for col in range(3):
                axs[row,col].imshow(im[min(col,1),:,:,z].T,cmap='gray',origin='lower',vmin=-2,vmax=3)
                if col==2:axs[row,col].imshow(np.ma.masked_where(~gt[:,:,z].T.astype(bool),gt[:,:,z].T),cmap='autumn',alpha=.6,origin='lower',vmin=0,vmax=1)
                axs[row,col].set_title(f'{label}: {["DWI","ADC","ADC+reference"][col]}');axs[row,col].axis('off')
        fig.suptitle(f'{cid}: same source centre; fixed output slice {z}\nSpatial transformation moves anatomy within this slice; array view only',fontsize=10)
        fig.tight_layout();fig.savefig(a.out/f'patch_{i:03}_{cid}.png',dpi=130);plt.close(fig)
        rows.append(dict(index=i,case_id=cid,original_lesion_voxels=int(y.sum()),augmented_lesion_voxels=int(ya.sum()),parameters=str(params)))
    write_csv(a.out/'preview_details.csv',rows)
