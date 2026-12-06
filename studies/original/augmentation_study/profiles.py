"""Three predeclared packages, all retaining required augmentation families."""
import copy
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DESCRIPTIONS={
 'A0_current':'Current package: rotations +/-10 deg, scale 0.90-1.10, gain 0.90-1.10, shift +/-0.10, noise SD 0.025.',
 'A1_milder_spatial':'Only spatial ranges change: rotations +/-5 deg and scale 0.95-1.05.',
 'A2_stronger_intensity':'Only photometric ranges change: gain 0.85-1.15, shift +/-0.15, noise SD 0.05.'}

def profiles():
    current=json.loads((ROOT/'core/augmentation_config.json').read_text())
    mild=copy.deepcopy(current);mild.update(rotation_degrees_per_axis=[-5.,5.],spatial_scale_range=[.95,1.05])
    intensity=copy.deepcopy(current);intensity.update(intensity_multiplier_range=[.85,1.15],intensity_offset_range=[-.15,.15],noise_std=.05)
    return dict(A0_current=current,A1_milder_spatial=mild,A2_stronger_intensity=intensity)
