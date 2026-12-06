"""Matched patient/mode RNG; component balancing changes only lesion-centre draws."""
from collections import OrderedDict
import numpy as np
from scipy import ndimage as ndi
from augment import PatchSampler, identity_parameters, draw_parameters, resample_patch


class StudySampler(PatchSampler):
    def __init__(self, root, config, seed, augment=False, exclude=(), component_first=False):
        super().__init__(root, config, seed, augment, exclude)
        self.component_first = bool(component_first)
        self.component_cache = OrderedDict()

    def components(self, cid, mask):
        if cid in self.component_cache:
            self.component_cache.move_to_end(cid)
            return self.component_cache[cid]
        labels, count = ndi.label(mask, np.ones((3, 3, 3), bool))
        # Sort foreground indices by component once; avoid one full-volume comparison per lesion.
        flat = np.flatnonzero(labels)
        lab = labels.ravel()[flat]
        order = np.argsort(lab, kind='stable')
        counts = np.bincount(lab, minlength=count + 1)[1:]
        groups = np.split(flat[order], np.cumsum(counts)[:-1]) if count else []
        self.component_cache[cid] = groups
        while len(self.component_cache) > 2:
            self.component_cache.popitem(last=False)
        return groups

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
        if not len(candidates):
            candidates = pools['foreground']
        groups = self.components(cid, mask) if self.component_first and mode == 'lesion' else None
        # Choose once per draw; keep this component during retries/fallback so large lesions
        # do not regain a sampling advantage through fallback-to-all-lesion-voxels.
        selected = int(crop_rng.integers(len(groups))) if groups else -1
        component_pool = groups[selected] if groups else None
        attempts = self.config['maximum_sampling_attempts']
        for attempt in range(attempts * 2):
            fallback = attempt >= attempts
            current = (pools['lesion'] if mode == 'lesion' else pools['foreground']) if fallback else candidates
            if component_pool is not None:
                current = component_pool
            center = np.array(np.unravel_index(int(crop_rng.choice(current)), mask.shape), float) + .5
            if mode == 'lesion' and not fallback:
                jitter = self.config['lesion_center_jitter_voxels']
                center += crop_rng.integers(-jitter, jitter + 1, size=3)
            params = draw_parameters(transform_rng, self.config) if self.enabled and not fallback else identity_parameters()
            x, y, meta = resample_patch(image, mask, center, params, transform_rng, self.config)
            if meta['foreground_fraction'] < self.config['minimum_patch_foreground_fraction']:
                continue
            if mode == 'lesion' and not y.any():
                continue
            meta.update(case_id=cid, draw_index=index, sampling_mode=mode, attempts=attempt + 1,
                        fallback=fallback, component_id=selected + 1 if groups else 0,
                        component_voxels=len(component_pool) if component_pool is not None else 0,
                        component_first=self.component_first)
            return x, y, meta
        raise RuntimeError(f'Cannot sample {cid}, component {selected + 1}; no silent case dropping.')
