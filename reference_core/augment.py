"""NumPy/SciPy training-only 3D patch augmentation for prepared ISLES data.

No PyTorch dependency. PatchSampler is synchronous and resumable by draw counter. sample() returns
image float32 (2,96,96,96), mask uint8 (96,96,96), and metadata. Preserve the provided case weights in every model arm.
Returned augmented patches are training coordinates, not native-space volumes.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import affine_transform

DEFAULT_CONFIG = {
    "patch_size": [96, 96, 96],
    "seed": 2026,
    "sampling_probabilities": {"lesion": 0.5, "nonlesion_foreground": 0.4, "background": 0.1},
    "empty_target_sampling": "nonzero image foreground only",
    "lesion_center_jitter_voxels": 12,
    "flip_probability": 0.5,
    "flip_axis": 0,
    "flip_description": "First acquisition axis, closest to left-right in all supplied scans; obliquity means this is not an exact anatomical reflection.",
    "rotation_probability": 0.3,
    "rotation_degrees_per_axis": [-10.0, 10.0],
    "spatial_scale_probability": 0.3,
    "spatial_scale_range": [0.9, 1.1],
    "intensity_probability": 0.3,
    "intensity_multiplier_range": [0.9, 1.1],
    "intensity_offset_range": [-0.1, 0.1],
    "noise_probability": 0.15,
    "noise_std": 0.025,
    "minimum_patch_foreground_fraction": 0.01,
    "maximum_sampling_attempts": 8,
    "image_interpolation_order": 1,
    "mask_interpolation_order": 0,
    "padding_value": 0,
    "renormalize_patches": False,
}


def identity_parameters():
    return {"flip": False, "angles_deg": [0.0, 0.0, 0.0], "scale": 1.0,
            "gain": [1.0, 1.0], "shift": [0.0, 0.0], "noise_std": 0.0}


def draw_parameters(rng, config):
    p = identity_parameters()
    p["flip"] = bool(rng.random() < config["flip_probability"])
    if rng.random() < config["rotation_probability"]:
        p["angles_deg"] = rng.uniform(*config["rotation_degrees_per_axis"], size=3).tolist()
    if rng.random() < config["spatial_scale_probability"]:
        p["scale"] = float(rng.uniform(*config["spatial_scale_range"]))
    if rng.random() < config["intensity_probability"]:
        p["gain"] = rng.uniform(*config["intensity_multiplier_range"], size=2).tolist()
        p["shift"] = rng.uniform(*config["intensity_offset_range"], size=2).tolist()
    if rng.random() < config["noise_probability"]:
        p["noise_std"] = config["noise_std"]
    return p


def resample_patch(image, mask, center, parameters, rng, config):
    """One composed spatial resampling, shared by both channels and mask.

    A scale >1 enlarges anatomy. Transform is in the patient's 1 mm voxel
    axes. source = matrix @ output + offset; never reuse full-volume affine
    as a native-space affine for this augmented patch.
    """
    if image.ndim != 4 or image.shape[0] != 2 or image.shape[1:] != mask.shape:
        raise ValueError("Expected aligned (2,X,Y,Z) image and (X,Y,Z) mask.")
    if not np.isfinite(image).all() or not np.isin(mask, [0, 1]).all():
        raise ValueError("Image must be finite and mask binary.")
    shape = tuple(config["patch_size"])
    x, y, z = np.deg2rad(parameters["angles_deg"])
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    flip = np.eye(3)
    if parameters["flip"]:
        flip[config["flip_axis"], config["flip_axis"]] = -1
    forward = (rz @ ry @ rx) @ flip * parameters["scale"]
    matrix = np.linalg.inv(forward)
    offset = np.asarray(center, dtype=float) - matrix @ ((np.asarray(shape) - 1) / 2)
    # No-augmentation crops copy integer-grid voxels; no affine interpolation.
    if parameters == identity_parameters() and np.array_equal(offset, np.rint(offset)):
        patch = np.zeros((2,) + shape, np.float32)
        target = np.zeros(shape, np.uint8)
        start = offset.astype(int)
        source = tuple(slice(max(0, int(v)), min(int(n), int(v + m))) for v, n, m in zip(start, mask.shape, shape))
        destination = tuple(slice(max(0, int(-v)), min(int(m), int(n - v))) for v, n, m in zip(start, mask.shape, shape))
        if all(a.stop > a.start and b.stop > b.start for a, b in zip(source, destination)):
            patch[(slice(None),) + destination] = image[(slice(None),) + source]
            target[destination] = mask[source]
        meta = dict(parameters=copy.deepcopy(parameters), center_input_voxels=np.asarray(center).tolist(),
                    output_to_input_matrix=matrix.tolist(), output_to_input_offset=offset.tolist(),
                    lesion_voxels=int(target.sum()), foreground_fraction=float(np.any(patch != 0, axis=0).mean()))
        return np.ascontiguousarray(patch), np.ascontiguousarray(target), meta
    kwargs = dict(matrix=matrix, offset=offset, output_shape=shape,
                  mode="constant", cval=0, prefilter=False)
    target = affine_transform(mask, order=0, output=np.uint8, **kwargs)
    patch = np.empty((2,) + shape, dtype=np.float32)
    for channel in range(2):
        values = affine_transform(image[channel], order=1, output=np.float32, **kwargs)
        # Support is tracked separately, preserving zero-valued background.
        support = affine_transform((image[channel] != 0).astype(np.uint8), order=0, **kwargs) != 0
        values[support] = values[support] * parameters["gain"][channel] + parameters["shift"][channel]
        if parameters["noise_std"] > 0:
            values[support] += rng.normal(0, parameters["noise_std"], int(support.sum())).astype(np.float32)
        values[~support] = 0
        patch[channel] = values
    if not np.isfinite(patch).all() or not np.isin(target, [0, 1]).all():
        raise ValueError("Invalid output patch.")
    meta = {"parameters": copy.deepcopy(parameters), "center_input_voxels": np.asarray(center).tolist(),
            "output_to_input_matrix": matrix.tolist(), "output_to_input_offset": offset.tolist(),
            "lesion_voxels": int(target.sum()),
            "foreground_fraction": float(np.any(patch != 0, axis=0).mean())}
    return np.ascontiguousarray(patch), np.ascontiguousarray(target), meta


class PatchSampler:
    """Version 1: synchronous, bounded cache; independent per-draw RNG streams.

    Geometry uses the teammate's composed transform. Case selection and centers
    are independent of augmentation randomness. Rejection can still change the
    accepted crop; attempts and fallback are logged. Counter is resumable.
    """
    def __init__(self, root, config, seed=2026, augment=True, exclude=()):
        from collections import OrderedDict
        self.root = Path(root)
        self.config = copy.deepcopy(config)
        self.seed, self.counter, self.enabled = int(seed), 0, bool(augment)
        self.cache = OrderedDict()
        self.validate_config()
        split = json.loads((self.root / 'split.json').read_text(encoding='utf-8-sig'))
        weights = json.loads((self.root / 'training_sampling_weights.json').read_text(encoding='utf-8-sig'))
        groups = [split[k] for k in ('train', 'val', 'test')]
        flat = sum(groups, [])
        if len(flat) != len(set(flat)):
            raise ValueError('Duplicate IDs within/across partitions.')
        if not set(exclude) <= set(split['train']):
            raise ValueError('Exclusions must belong to training only.')
        self.ids = [i for i in split['train'] if i not in exclude]
        if not self.ids or set(weights) != set(split['train']):
            raise ValueError('Invalid training IDs or sampling weights.')
        self.allowed = set(self.ids)
        self.weights = np.array([weights[i] for i in self.ids], dtype=float)
        if not np.isfinite(self.weights).all() or (self.weights <= 0).any():
            raise ValueError('Weights must be finite and positive.')
        self.weights /= self.weights.sum()

    def validate_config(self):
        c = self.config
        if set(c) != set(DEFAULT_CONFIG):
            raise ValueError('Config keys must match DEFAULT_CONFIG; unknown/missing key.')
        if c['patch_size'] != [96, 96, 96]:
            raise ValueError('This experiment uses 96-cubed patches.')
        for key in ('flip_probability', 'rotation_probability', 'spatial_scale_probability',
                    'intensity_probability', 'noise_probability'):
            if not 0 <= c[key] <= 1: raise ValueError(key)
        probs = c['sampling_probabilities']
        if set(probs) != {'lesion', 'nonlesion_foreground', 'background'} or any(v < 0 for v in probs.values()) or not np.isclose(sum(probs.values()), 1):
            raise ValueError('Sampling probabilities must sum to 1.')
        for key in ('rotation_degrees_per_axis', 'spatial_scale_range', 'intensity_multiplier_range', 'intensity_offset_range'):
            v = c[key]
            if len(v) != 2 or not np.isfinite(v).all() or v[0] > v[1]: raise ValueError(key)
        if c['spatial_scale_range'][0] <= 0 or c['noise_std'] < 0:
            raise ValueError('Invalid scale/noise.')
        if c['maximum_sampling_attempts'] < 1 or c['lesion_center_jitter_voxels'] < 0:
            raise ValueError('Invalid attempts/jitter.')
        if not 0 < c['minimum_patch_foreground_fraction'] <= 1:
            raise ValueError('Invalid foreground threshold.')
        # These are fixed contracts, not silently ignored configurable options.
        for key in ('flip_axis', 'image_interpolation_order', 'mask_interpolation_order',
                    'padding_value', 'renormalize_patches', 'empty_target_sampling'):
            if c[key] != DEFAULT_CONFIG[key]: raise ValueError(f'Unsupported change: {key}')

    def load(self, cid):
        if cid not in self.allowed: raise ValueError('TRAINING IDs only.')
        if cid in self.cache:
            self.cache.move_to_end(cid)
            return self.cache[cid]
        with np.load(self.root / 'cases' / (cid + '.npz'), allow_pickle=False) as d:
            image, mask, affine = d['image'].copy(), d['mask'].copy(), d['affine'].copy()
        if image.shape != (2,) + mask.shape or not np.isfinite(image).all() or not np.isin(mask, [0, 1]).all():
            raise ValueError('Invalid prepared arrays.')
        basis = affine[:3, :3]
        if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-3, rtol=0):
            raise ValueError('Expected orthonormal 1 mm axes.')
        if int(np.argmax(np.abs(basis[0]))) != 0 or abs(basis[0, 0]) < 0.9:
            raise ValueError('Review acquisition-axis flip policy.')
        fg = np.any(image != 0, axis=0)
        pools = {'lesion': np.flatnonzero(mask), 'foreground': np.flatnonzero(fg),
                 'nonlesion_foreground': np.flatnonzero(fg & (mask == 0)),
                 'background': np.flatnonzero(~fg)}
        if not len(pools['foreground']): raise ValueError('No image foreground.')
        self.cache[cid] = image, mask, pools
        while len(self.cache) > 2: self.cache.popitem(last=False)
        return self.cache[cid]

    def sample(self):
        index = self.counter
        self.counter += 1
        case_rng, crop_rng, transform_rng = [np.random.default_rng(s) for s in
            np.random.SeedSequence([self.seed, index]).spawn(3)]
        cid = str(case_rng.choice(self.ids, p=self.weights))
        image, mask, pools = self.load(cid)
        probs = self.config['sampling_probabilities']
        mode = ('empty_target_foreground' if not len(pools['lesion']) else
                str(crop_rng.choice(['lesion', 'nonlesion_foreground', 'background'],
                    p=[probs['lesion'], probs['nonlesion_foreground'], probs['background']])))
        candidates = pools['foreground'] if mode == 'empty_target_foreground' else pools[mode]
        if not len(candidates): candidates = pools['foreground']
        attempts = self.config['maximum_sampling_attempts']
        for attempt in range(attempts * 2):
            fallback = attempt >= attempts
            current = (pools['lesion'] if mode == 'lesion' else pools['foreground']) if fallback else candidates
            center = np.array(np.unravel_index(int(crop_rng.choice(current)), mask.shape), dtype=float) + 0.5
            if mode == 'lesion' and not fallback:
                jitter = self.config['lesion_center_jitter_voxels']
                center += crop_rng.integers(-jitter, jitter + 1, size=3)
            params = draw_parameters(transform_rng, self.config) if self.enabled and not fallback else identity_parameters()
            x, y, meta = resample_patch(image, mask, center, params, transform_rng, self.config)
            if meta['foreground_fraction'] < self.config['minimum_patch_foreground_fraction']: continue
            if mode == 'lesion' and not y.any(): continue
            meta.update(case_id=cid, draw_index=index, sampling_mode=mode,
                        attempts=attempt + 1, fallback=fallback)
            return x, y, meta
        raise RuntimeError(f'Cannot satisfy crop constraints for {cid}; inspect case/config.')
