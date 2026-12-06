"""Isolated best-checkpoint validation, predictions and inference efficiency. No test access."""
import argparse
from pathlib import Path
import torch
from common import read_json,write_json,validate_manifest,digest,code_hashes
from model import build_model
from engine import evaluate

def run(args):
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required.')
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    # This script accepts only checkpoints produced by this package, never untrusted downloads.
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    config=checkpoint['config'];fingerprint=validate_manifest(args.data,args.manifest)
    if config['data_fingerprint']!=fingerprint or config['code_hashes']!=code_hashes():
        raise ValueError('Checkpoint code/data do not match this package and verified dataset.')
    ids=read_json(Path(args.data)/'split.json')['val']
    if config['smoke']:ids=ids[:2]
    precision=config['precision'];model=build_model().cuda();model.load_state_dict(checkpoint['model'])
    model.eval();model.outside_block_checkpointing=False
    # No optimizer or gradients are allocated in this fresh process.
    summary=evaluate(model,args.data,ids,args.out,precision,checkpoint['step'],visuals=True,save_predictions=True)
    write_json(Path(args.out)/'COMPLETE.json',dict(checkpoint_step=checkpoint['step'],signature=checkpoint['signature'],
        selection_prepared_dice=checkpoint['dice'],recomputed_prepared_dice=summary['prepared']['dice'],
        code_hashes=code_hashes(),gpu=torch.cuda.get_device_name(0),precision=precision,
        efficiency_scope='Fresh process; whole-case sliding-window inference, CPU stitching and transfers; excludes disk loading, metrics and native resampling. Warmup excluded.',
        memory_scope='Allocated/reserved CUDA memory during whole-case inference; no optimizer states.',
        test_evaluated=False,summary=summary))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['data','checkpoint','manifest','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
