"""Synthetic export test: checksum validation and rejection of a changed cache."""
import contextlib
import csv
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import numpy as np
from verify_data import verify, sha

class DataVerifierChecks(unittest.TestCase):
    def test_good_export_and_changed_cache(self):
        source=Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'cases').mkdir()
            shutil.copyfile(source/'reference_split.json',root/'split.json')
            shutil.copyfile(source/'reference_weights.json',root/'training_sampling_weights.json')
            split=json.loads((root/'split.json').read_text())
            rows=[]
            for part in ('train','val','test'):
                for cid in split[part]:
                    image=np.array([-1,1,-1,1,-1,1,-1,1]*2,dtype=np.float32).reshape(2,2,2,2)
                    mask=np.zeros((2,2,2),dtype=np.uint8)
                    if cid not in ('sub-strokecase0150','sub-strokecase0151','sub-strokecase0170'):mask[0,0,0]=1
                    path=root/'cases'/(cid+'.npz')
                    np.savez(path,image=image,mask=mask,affine=np.eye(4),original_mask=mask,original_mask_affine=np.eye(4))
                    rows.append(dict(id=cid,partition=part,cache_sha256=sha(path),
                        resampled_lesion_voxels=int(mask.sum()),native_lesion_voxels=int(mask.sum())))
            with (root/'quality_summary.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            (root/'summary.json').write_text('{}')
            (root/'COMPLETE.json').write_text(json.dumps(dict(records=250,
                split_sha256=sha(root/'split.json'),quality_summary_sha256=sha(root/'quality_summary.csv'),
                summary_sha256=sha(root/'summary.json'))))
            with contextlib.redirect_stdout(io.StringIO()):result=verify(root)
            self.assertEqual(result['status'],'PASS')
            path=root/'cases'/'sub-strokecase0001.npz'
            path.write_bytes(path.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError,'Changed cache'):
                with contextlib.redirect_stdout(io.StringIO()):verify(root,False)

if __name__=='__main__':unittest.main()
