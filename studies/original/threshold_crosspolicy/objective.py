"""Equal Dice + CE terms, explicit native-resolution deep supervision."""
import torch
import torch.nn.functional as F
from models import output_list

def loss_fn(outputs,target,variant,config):
    values=output_list(outputs);c=config['loss']
    expected=1 if variant=='SegResNet_DWI_ADC' else (4 if variant=='M_DWI_ADC' else 5)
    if len(values)!=expected:raise ValueError('Unexpected deep-supervision head count.')
    weights=[1.] if expected==1 else c['deep_supervision_weights_M' if expected==4 else 'deep_supervision_weights_L']
    loss=0.
    for weight,logits in zip(weights,values):
        logits=logits.float();y=F.interpolate(target[:,None].float(),size=logits.shape[2:],mode='nearest')[:,0].long()
        p=logits.softmax(1)[:,1];truth=(y==1).float();smooth=c['dice_smoothing']
        if c.get('kind', 'dice_ce') == 'tversky_ce':
            tp=(p*truth).sum((1,2,3));fp=(p*(1-truth)).sum((1,2,3));fn=((1-p)*truth).sum((1,2,3))
            dice=(tp+smooth)/(tp+c['alpha_fp']*fp+c['beta_fn']*fn+smooth)
        elif c.get('kind', 'dice_ce') == 'dice_ce':
            dice=(2*(p*truth).sum((1,2,3))+smooth)/(p.sum((1,2,3))+truth.sum((1,2,3))+smooth)
        else:raise ValueError('Unknown loss; no implicit replacement.')
        loss=loss+float(weight)*(c['cross_entropy_weight']*F.cross_entropy(logits,y)+c['dice_weight']*(1-dice.mean()))
    return loss
