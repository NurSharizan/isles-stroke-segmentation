"""Compare adapted primary logits against upstream's shortened forward path."""
import argparse
import torch
from models import build_model, verify_repo

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);a=p.parse_args()
    verify_repo(a.repo)
    from networks.MedNeXt.mednextv1.EfficientMedNext import EfficientMedNeXt
    torch.manual_seed(2026)
    model,info=build_model('M_DWI_ADC',a.repo)
    reference=EfficientMedNeXt(**info['constructor'],mode='train')
    state=reference.state_dict()
    model.load_state_dict({k:state[k] for k in model.state_dict()},strict=True)
    assert info['parameters']==2167273, info['parameters']
    assert all(not hasattr(model,n) for n in ('crrb0','up_0','dec_block_0','out_0'))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=model.to(device).eval();reference=reference.to(device).eval()
    model.outside_block_checkpointing=False;reference.outside_block_checkpointing=False
    x=torch.randn(1,2,32,32,32,device=device)
    with torch.no_grad():
        outputs=model(x);expected=reference(x,mode='test')[0]
    assert [tuple(y.shape[2:]) for y in outputs]==[(16,)*3,(8,)*3,(4,)*3,(2,)*3]
    torch.testing.assert_close(outputs[0],expected,rtol=1e-5,atol=1e-5)
    print('PASS: adapted primary logits match upstream shortened path; four heads; 2,167,273 parameters.')
