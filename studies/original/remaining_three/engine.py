import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from models import output_list,primary_logits,channels
from metrics import dice_score


def ds_weights(count):
    weights=[.5**i for i in range(count)]
    total=sum(weights)
    return [x/total for x in weights]


def loss_fn(out,target):
    outputs=output_list(out);loss=0
    for weight,logits in zip(ds_weights(len(outputs)),outputs):
        logits=logits.float()
        truth=F.interpolate(target[:,None].float(),size=logits.shape[2:],mode='nearest')[:,0].long()
        p=logits.softmax(1)[:,1];y=(truth==1).float()
        dice=(2*(p*y).sum((1,2,3))+1e-5)/(p.sum((1,2,3))+y.sum((1,2,3))+1e-5)
        loss=loss+weight*(F.cross_entropy(logits,truth)+1-dice.mean())
    return loss


@torch.no_grad()
def predict_margin(model,image,variant):
    old=model.training
    has=hasattr(model,'outside_block_checkpointing')
    previous=getattr(model,'outside_block_checkpointing',None)
    model.eval()
    if has:model.outside_block_checkpointing=False
    try:
        volume=torch.from_numpy(np.ascontiguousarray(image[:channels(variant)])).float()[None]
        def predictor(patch):
            with torch.autocast('cuda',dtype=torch.float16,enabled=(getattr(model,'inference_precision','fp16')=='fp16')):
                return primary_logits(model(patch),patch.shape[2:])
        logits=sliding_window_inference(volume,(96,96,96),1,predictor,overlap=.5,
            mode='gaussian',sw_device='cuda',device='cpu')
        if not torch.isfinite(logits).all():raise RuntimeError('Nonfinite inference logits.')
        return (logits[0,1]-logits[0,0]).numpy()
    finally:
        if has:model.outside_block_checkpointing=previous
        model.train(old)


def validate(model,root,ids,variant):
    rows=[]
    for i,cid in enumerate(ids,1):
        with np.load(root/'cases'/(cid+'.npz'),allow_pickle=False) as d:
            image,mask=d['image'].copy(),d['mask'].copy()
        pred=predict_margin(model,image,variant)>0
        score=dice_score(pred,mask)
        rows.append(dict(case_id=cid,dice=score,target_voxels=int(mask.sum()),
            predicted_voxels=int(pred.sum()),empty_target=not bool(mask.any())))
        print(f'Validation {i}/{len(ids)}: {cid}, Dice={score:.4f}',flush=True)
    return float(np.mean([r['dice'] for r in rows])),rows
