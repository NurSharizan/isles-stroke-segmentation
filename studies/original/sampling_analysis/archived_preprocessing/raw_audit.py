"""Read-only raw-data checks and reproducible ISLES preprocessing.

Run with --help. Raw scans are never modified, moved, deleted or relabeled.
Only technical problems are checked automatically; clinical annotation quality
and anatomical alignment still require visual/expert review.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

KINDS = ("dwi", "adc", "mask")
VERSION = 1


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                           for k, v in row.items() if k in fields} for row in rows])


def new_output(path, raw=None):
    path = Path(path).resolve()
    if raw is not None and path.is_relative_to(Path(raw).resolve()):
        raise ValueError("Put outputs outside the raw dataset folder, so derived files cannot be mistaken for original scans.")
    if path.exists():
        raise FileExistsError(f"Output exists: {path}. Choose a new output name to preserve previous evidence.")
    path.mkdir(parents=True)
    return path


def read_centers(path):
    if not path:
        return {}
    from openpyxl import load_workbook
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        result = {}
        found = False
        for sheet in workbook:
            iterator = iter(sheet.values)
            header = next(iterator, ())
            names = [str(x).strip().lower() if x is not None else "" for x in header]
            if "case" not in names or "center" not in names:
                continue
            found = True
            ci, si = names.index("case"), names.index("center")
            for row in iterator:
                case_id = row[ci] if len(row) > ci else None
                center = row[si] if len(row) > si else None
                if case_id is None:
                    continue  # The supplied workbook contains trailing blank rows.
                case_id = str(case_id).strip()
                if center is None:
                    raise ValueError(f"Missing center metadata for {case_id}")
                center = str(int(center)) if isinstance(center, (int, float)) and float(center).is_integer() else str(center).strip()
                if case_id in result:
                    raise ValueError(f"Duplicate metadata row for {case_id}")
                result[case_id] = center
        if not found:
            raise ValueError("Expected workbook columns named 'case' and 'center'")
        return result
    finally:
        workbook.close()


def discover(root):
    grouped = defaultdict(lambda: defaultdict(list))
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file() or not (path.name.lower().endswith(".nii.gz") or path.name.lower().endswith(".nii")):
            continue
        # Skip macOS archive metadata, but inspect repeated extracted copies.
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        match = re.search(r"sub-strokecase\d{4}", path.name, re.I)
        if not match:
            continue
        tokens = re.sub(r"\.nii(\.gz)?$", "", path.name.lower()).split("_")
        if any(t in tokens for t in ["msk", "mask", "seg"]):
            kind = "mask"
        elif "dwi" in tokens:
            kind = "dwi"
        elif "adc" in tokens:
            kind = "adc"
        else:
            continue  # FLAIR is deliberately excluded by the project.
        grouped[match.group(0).lower()][kind].append(path.resolve())
    if not grouped:
        raise ValueError("No ISLES DWI/ADC/mask files found. Unzip the archive and choose the folder containing rawdata AND derivatives.")
    return grouped


def load_volume(path):
    original = nib.load(str(path))
    data = original.get_fdata(dtype=np.float32)  # Forces a complete read, not just a header check.
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3 or min(data.shape) < 2:
        raise ValueError(f"Expected a 3D scan, got shape {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError("NaN or infinity in voxel intensities")
    affine = np.asarray(original.affine, dtype=np.float64)
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError("Invalid or singular NIfTI affine")
    units = original.header.get_xyzt_units()[0]
    if units not in {"unknown", "mm"}:
        raise ValueError(f"Spatial units are {units}, not mm. Inspect and convert units explicitly before using this workflow.")
    if not np.allclose(affine[3], [0, 0, 0, 1]):
        raise ValueError("Invalid affine bottom row")
    # Returned spatial image retains the original physical grid, including obliquity.
    return nib.Nifti1Image(data, affine), data, original


def volume_info(path, kind):
    image, data, original = load_volume(path)
    if kind == "dwi":
        target_shape, _ = dwi_target(image)
        if np.prod(target_shape, dtype=np.int64) > 100_000_000:
            raise ValueError("Unexpectedly large 1 mm DWI grid; check units and spacing")
    nonzero = data[data != 0]
    if kind == "mask":
        values = np.unique(data)
        if not np.isin(values, [0, 1]).all():
            raise ValueError(f"Mask is not binary 0/1; observed values include {values[:12].tolist()}. No labels were changed.")
    else:
        if nonzero.size < 10 or float(np.std(nonzero, dtype=np.float64)) < 1e-8:
            raise ValueError("Image is empty, constant, or has too few nonzero voxels")
    digest = hashlib.sha256()
    digest.update(np.asarray(data.shape, dtype="<i8").tobytes())
    digest.update(np.round(image.affine, 6).astype("<f8").tobytes())
    digest.update(np.ascontiguousarray(data, dtype="<f4").tobytes())
    qform, qcode = original.header.get_qform(coded=True)
    sform, scode = original.header.get_sform(coded=True)
    meta = {
        "shape": list(data.shape), "spacing_mm": nib.affines.voxel_sizes(image.affine).tolist(),
        "orientation": list(nib.aff2axcodes(image.affine)), "affine": image.affine.tolist(),
        "nonzero_voxels": int(nonzero.size), "minimum": float(data.min()), "maximum": float(data.max()),
        "fingerprint": digest.hexdigest(), "units": original.header.get_xyzt_units()[0],
        "qform_sform_disagree": bool(qcode and scode and not np.allclose(qform, sform, atol=1e-3)),
    }
    return meta


def box_overlap(a, b):
    def bounds(meta):
        shape = np.asarray(meta["shape"])
        corners = np.array([[x, y, z] for x in [0, shape[0]-1] for y in [0, shape[1]-1] for z in [0, shape[2]-1]])
        world = nib.affines.apply_affine(np.asarray(meta["affine"]), corners)
        return world.min(0), world.max(0)
    alo, ahi = bounds(a)
    blo, bhi = bounds(b)
    return bool(np.all(np.minimum(ahi, bhi) > np.maximum(alo, blo)))


def audit_dataset(raw, output, centers=None, expected=250):
    raw = Path(raw).resolve()
    grouped = discover(raw)
    output = new_output(output, raw)
    centers = read_centers(centers)
    issues, inventory, manifest = [], [], []
    fingerprints = defaultdict(list)

    def issue(severity, case_id, kind, message, paths=None):
        issues.append({"severity": severity, "id": case_id, "kind": kind, "message": message,
                       "paths": paths or []})

    if len(grouped) != expected:
        issue("ERROR", "DATASET", "count", f"Expected {expected} distinct patients; found {len(grouped)}")
    if centers:
        if len(centers) != expected:
            issue("ERROR", "DATASET", "metadata", f"Expected {expected} center rows; found {len(centers)}")
        for case_id in sorted(set(centers) - set(grouped)):
            issue("ERROR", case_id, "patient", "Patient listed in center metadata is missing from the scans")
        for case_id in sorted(set(grouped) - set(centers)):
            issue("ERROR", case_id, "metadata", "Scan ID is absent from center metadata")
    for number, (case_id, files) in enumerate(sorted(grouped.items()), 1):
        record = {"id": case_id, "center": centers.get(case_id), "images": {}, "metadata": {}}
        for kind in KINDS:
            candidates = files.get(kind, [])
            if not candidates:
                issue("ERROR", case_id, kind, "Required file is missing")
                continue
            valid = []
            for path in candidates:
                row = {"id": case_id, "kind": kind, "path": str(path), "checks_passed": False}
                try:
                    meta = volume_info(path, kind)
                    row.update({"checks_passed": True, **meta})
                    valid.append((path, meta))
                    if meta["qform_sform_disagree"]:
                        issue("REVIEW", case_id, kind, "qform and sform disagree; verify the intended spatial transform", [str(path)])
                    if kind == "mask" and meta["nonzero_voxels"] == 0:
                        issue("REVIEW", case_id, kind, "Empty lesion mask; verify against the official data, do not delete automatically", [str(path)])
                except Exception as error:
                    row["error"] = f"{type(error).__name__}: {error}"
                    issue("ERROR", case_id, kind, row["error"], [str(path)])
                inventory.append(row)
            if not valid:
                continue
            if len({meta["fingerprint"] for _, meta in valid}) > 1:
                issue("ERROR", case_id, kind, "Conflicting versions for the same patient and modality; choose the official source after review", [str(p) for p, _ in valid])
                continue
            path, meta = valid[0]
            if len(valid) > 1:
                issue("INFO", case_id, kind, "Identical extra copies found; one path used in the manifest, no files deleted", [str(p) for p, _ in valid])
            record["images"][kind] = str(path)
            record["metadata"][kind] = meta
            if kind != "mask":
                fingerprints[(kind, meta["fingerprint"])].append(case_id)
        if all(k in record["images"] for k in KINDS):
            for kind in ["adc", "mask"]:
                if not box_overlap(record["metadata"]["dwi"], record["metadata"][kind]):
                    issue("ERROR", case_id, kind, "Physical field of view does not overlap DWI; inspect affines and patient pairing")
            if record["metadata"]["dwi"]["fingerprint"] == record["metadata"]["adc"]["fingerprint"]:
                issue("ERROR", case_id, "pair", "DWI and ADC have identical voxel data and geometry; verify the modality files")
            record["grid_matches_dwi"] = {k: bool(record["metadata"][k]["shape"] == record["metadata"]["dwi"]["shape"] and
                                                          np.allclose(record["metadata"][k]["affine"], record["metadata"]["dwi"]["affine"], atol=1e-3)) for k in ["adc", "mask"]}
        manifest.append(record)
        print(f"Checked {number}/{len(grouped)}: {case_id}", flush=True)
    for (kind, _), ids in fingerprints.items():
        if len(ids) > 1:
            issue("ERROR", ", ".join(sorted(ids)), kind, "Exactly identical image content and geometry under different patient IDs; resolve before splitting to prevent leakage")
    counts = Counter(i["severity"] for i in issues)
    summary = {"patients_found": len(grouped), "expected_patients": expected,
               "complete_triplets": sum(all(k in r["images"] for k in KINDS) for r in manifest),
               "errors": counts["ERROR"], "requires_review": counts["REVIEW"], "information": counts["INFO"],
               "center_counts": dict(Counter(r["center"] for r in manifest if r["center"] is not None)),
               "raw_root": str(raw), "version": VERSION,
               "limits": "Technical checks do not prove correct clinical annotations, registration, patient identity or absence of near-duplicates. Visual review is still required."}
    save_json(output / "manifest.json", manifest)
    save_json(output / "summary.json", summary)
    write_csv(output / "issues.csv", issues, ["severity", "id", "kind", "message", "paths"])
    write_csv(output / "inventory.csv", inventory, ["id", "kind", "path", "checks_passed", "shape", "spacing_mm", "orientation", "nonzero_voxels", "minimum", "maximum", "qform_sform_disagree", "error", "fingerprint"])
    print(json.dumps(summary, indent=2))
    print(f"Open {output / 'issues.csv'} in Excel. Raw data were not changed.")
    return summary


def make_split(audit, output, seed=2026):
    summary = read_json(Path(audit) / "summary.json")
    if summary["errors"] or summary["requires_review"]:
        raise ValueError("Audit contains ERROR or REVIEW items. Resolve these with the official source/instructor and rerun the audit. No patients are silently dropped.")
    records = read_json(Path(audit) / "manifest.json")
    ids = sorted(r["id"] for r in records)
    if len(ids) != 250 or len(ids) != len(set(ids)) or not all(all(k in r["images"] for k in KINDS) for r in records):
        raise ValueError("The course split requires 250 unique, complete patients")
    destination = Path(output)
    if destination.exists():
        raise FileExistsError("Split exists. Keep it fixed; do not keep regenerating different splits.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    random.Random(seed).shuffle(ids)
    split = {"seed": seed, "train": sorted(ids[:175]), "val": sorted(ids[175:200]), "test": sorted(ids[200:]),
             "audit_manifest_sha256": file_hash(Path(audit) / "manifest.json")}
    save_json(destination, split)
    lookup = {r["id"]: r["center"] for r in records}
    save_json(destination.with_name(destination.stem + "_centers.json"),
              {k: dict(Counter(lookup[i] for i in split[k] if lookup[i] is not None)) for k in ["train", "val", "test"]})
    print(f"Saved fixed patient split: 175 train / 25 validation / 50 test -> {destination}")
    return split


def validate_inputs(audit, split):
    audit, split = Path(audit), Path(split)
    summary, records, partitions = read_json(audit / "summary.json"), read_json(audit / "manifest.json"), read_json(split)
    if summary["errors"] or summary["requires_review"]:
        raise ValueError("Resolve ERROR/REVIEW audit findings before preprocessing")
    ids = [i for k in ["train", "val", "test"] for i in partitions[k]]
    if len(ids) != len(set(ids)) or set(ids) != {r["id"] for r in records}:
        raise ValueError("Split contains duplicates, overlap or unmatched patient IDs")
    if partitions.get("audit_manifest_sha256") != file_hash(audit / "manifest.json"):
        raise ValueError("Split was created from a different audit manifest")
    return records, partitions


def dwi_target(image):
    sizes = nib.affines.voxel_sizes(image.affine)
    directions = image.affine[:3, :3] / sizes
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-3):
        raise ValueError("Sheared DWI affine. Verify the intended geometry before resampling.")
    affine = image.affine.copy()
    affine[:3, :3] = directions  # 1 mm spacing in the original DWI directions.
    shape = tuple((np.ceil((np.array(image.shape) - 1) * sizes).astype(int) + 1).tolist())
    return shape, affine


def zscore(array):
    foreground = np.isfinite(array) & (array != 0)
    values = array[foreground].astype(np.float64)
    if len(values) < 10 or values.std() < 1e-8:
        raise ValueError("Cannot normalize empty/constant image")
    result = np.zeros(array.shape, dtype=np.float32)
    result[foreground] = ((values - values.mean()) / values.std()).astype(np.float32)
    normalized = result[foreground].astype(np.float64)
    return result, {"raw_nonzero_mean": float(values.mean()), "raw_nonzero_std": float(values.std()),
                    "normalized_foreground_mean": float(normalized.mean()), "normalized_foreground_std": float(normalized.std()),
                    "nonzero_voxels": int(foreground.sum())}


def preprocess(record):
    # Recheck raw content against audit so changed files cannot pass unnoticed.
    volumes = {}
    for kind in KINDS:
        path = record["images"][kind]
        actual = volume_info(path, kind)
        if actual["fingerprint"] != record["metadata"][kind]["fingerprint"]:
            raise ValueError(f"{record['id']} {kind} changed after the audit. Re-audit the official data.")
        volumes[kind] = load_volume(path)[0]
    target = dwi_target(volumes["dwi"])
    if np.prod(target[0], dtype=np.int64) > 100_000_000:
        raise ValueError("Unexpectedly large 1 mm grid; check spacing/units")
    images, statistics = [], {}
    supports = []
    for kind in ["dwi", "adc"]:
        array = resample_from_to(volumes[kind], target, order=1).get_fdata(dtype=np.float32)
        supports.append(array != 0)
        normalized, statistics[kind] = zscore(array)
        images.append(normalized)
    original_mask = volumes["mask"].get_fdata().astype(np.uint8)
    label = resample_from_to(volumes["mask"], target, order=0).get_fdata().astype(np.uint8)
    if not np.isin(np.unique(label), [0, 1]).all():
        raise ValueError("Nonbinary mask after nearest-neighbor resampling")
    if original_mask.any() and not label.any():
        raise ValueError("All lesion voxels disappeared on the DWI grid; verify geometry, do not continue")
    denominator = int(supports[0].sum()) + int(supports[1].sum())
    support_dice = float(2 * np.logical_and(*supports).sum() / denominator) if denominator else 0.0
    metadata = {"id": record["id"], "center": record["center"], "modalities": ["dwi", "adc"], "spacing_mm": [1, 1, 1],
                "shape": list(target[0]), "affine": target[1].tolist(), "normalization": statistics,
                "original_geometry": {k: {f: record["metadata"][k][f] for f in ["shape", "spacing_mm", "orientation", "affine"]} for k in KINDS},
                "dwi_adc_nonzero_support_dice": support_dice,
                "alignment_note": "Shared output grid establishes coordinate consistency, not proof of anatomical registration. Inspect overlays.",
                "original_label_voxels": int(original_mask.sum()), "resampled_label_voxels": int(label.sum()),
                "original_label_volume_ml": float(original_mask.sum() * abs(np.linalg.det(volumes['mask'].affine[:3, :3])) / 1000),
                "resampled_label_volume_ml": float(label.sum() / 1000), "version": VERSION}
    return np.stack(images), label, np.asarray(target[1]), original_mask, volumes["mask"].affine, metadata


def extract_patch(image, label, size=96, seed=2026):
    padding = [(0, max(0, size - n)) for n in label.shape]
    padded_image = np.pad(image, [(0, 0), *padding])
    padded_label = np.pad(label, padding)
    rng = np.random.default_rng(seed)
    candidates = np.argwhere(padded_label != 0)
    if len(candidates):
        center = candidates[int(rng.integers(len(candidates)))]
    else:
        brain = np.argwhere(np.any(padded_image != 0, axis=0))
        if not len(brain):
            raise ValueError("Cannot extract a patch from an empty case")
        center = brain[int(rng.integers(len(brain)))]
    starts = [int(np.clip(c - size // 2, 0, n - size)) for c, n in zip(center, padded_label.shape)]
    slices = tuple(slice(s, s + size) for s in starts)
    x, y = padded_image[(slice(None), *slices)].copy(), padded_label[slices].copy()
    if x.shape != (2, size, size, size) or y.shape != (size, size, size):
        raise ValueError("Unexpected patch shape")
    return x, y, {"size": size, "starts_in_padded_volume": starts, "padding_after_each_axis": [p[1] for p in padding],
                  "lesion_voxels": int(y.sum()), "seed": seed}


def plot_views(image, label, affine, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Canonical orientation is for display only; saved data retain DWI directions.
    arrays = [nib.as_closest_canonical(nib.Nifti1Image(a.astype(np.float32), affine)).get_fdata() for a in [image[0], image[1], label]]
    dwi, adc, mask = arrays
    center = np.argwhere(mask != 0)
    location = center[len(center)//2] if len(center) else np.array(mask.shape)//2
    fig, axes = plt.subplots(3, 3, figsize=(10, 9))
    for row, (axis, name) in enumerate([(2, "Axial"), (1, "Coronal"), (0, "Sagittal")]):
        for col, (array, column) in enumerate([(dwi, "DWI + mask"), (adc, "ADC + mask"), (mask, "Expert mask")]):
            view = np.take(array, int(location[axis]), axis=axis).T
            if col < 2:
                values = array[array != 0]
                lo, hi = np.percentile(values, [1, 99]) if len(values) else (0, 1)
                axes[row, col].imshow(view, cmap="gray", vmin=lo, vmax=hi, origin="lower")
                region = np.take(mask, int(location[axis]), axis=axis).T
                color = np.zeros((*region.shape, 4))
                color[..., 0] = 1
                color[..., 3] = region * 0.40
                axes[row, col].imshow(color, origin="lower")
            else:
                axes[row, col].imshow(view, cmap="gray", vmin=0, vmax=1, origin="lower")
            axes[row, col].set_title(f"{name}: {column}", fontsize=9)
            axes[row, col].axis("off")
    fig.suptitle(title + "\nRed = expert lesion mask; display reoriented using NIfTI affine", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .95])
    fig.savefig(path, dpi=140)
    plt.close(fig)


def inspect_patients(audit, split, output, count=3):
    records, partitions = validate_inputs(audit, split)
    if count < 1 or count > len(partitions["train"]):
        raise ValueError("Choose between 1 and the number of training patients")
    raw = read_json(Path(audit) / "summary.json")["raw_root"]
    output = new_output(output, raw)
    selected = partitions["train"][:count]  # Fixed IDs; no test-set examples or model-driven cherry-picking.
    by_id = {r["id"]: r for r in records}
    for number, case_id in enumerate(selected):
        image, mask, affine, original_mask, original_affine, meta = preprocess(by_id[case_id])
        destination = output / case_id
        destination.mkdir()
        raw_images = [load_volume(by_id[case_id]["images"][k])[0] for k in KINDS]
        native_target = (raw_images[0].shape, raw_images[0].affine)
        native_adc = resample_from_to(raw_images[1], native_target, order=1).get_fdata(dtype=np.float32)
        native_label = resample_from_to(raw_images[2], native_target, order=0).get_fdata().astype(np.uint8)
        plot_views(np.stack([raw_images[0].get_fdata(dtype=np.float32), native_adc]), native_label, native_target[1],
                   f"{case_id}: original DWI grid (ADC/mask resampled for overlay)", destination / "before.png")
        plot_views(image, mask, affine, f"{case_id}: normalized images on 1 mm DWI grid", destination / "after.png")
        x, y, patch_meta = extract_patch(image, mask, seed=2026 + number)
        patch_affine = affine.copy()
        patch_affine[:3, 3] = nib.affines.apply_affine(affine, patch_meta["starts_in_padded_volume"])
        plot_views(x, y, patch_affine, f"{case_id}: 96-cubed lesion-aware patch", destination / "patch.png")
        np.savez_compressed(destination / "patch.npz", image=x, mask=y, affine=patch_affine)
        for k, arr in [("dwi", image[0]), ("adc", image[1]), ("mask", mask)]:
            nib.save(nib.Nifti1Image(arr, affine), destination / f"{k}_1mm.nii.gz")
        meta["patch"] = patch_meta
        save_json(destination / "measurements.json", meta)
        print(f"{case_id}: input=(1, 2, 96, 96, 96), target=(1, 1, 96, 96, 96); patch lesion voxels={int(y.sum())}", flush=True)
    save_json(output / "selected_training_patients.json", selected)
    print(f"Inspect before.png, after.png and patch.png under {output}. Check measurements.json for normalization and spacing.")


def prepare_all(audit, split, output):
    records, partitions = validate_inputs(audit, split)
    if [len(partitions[k]) for k in ["train", "val", "test"]] != [175, 25, 50]:
        raise ValueError("Full course preprocessing requires a 175/25/50 patient split")
    raw = read_json(Path(audit) / "summary.json")["raw_root"]
    output = new_output(output, raw)
    for number, record in enumerate(records, 1):
        image, mask, affine, original_mask, original_affine, metadata = preprocess(record)
        path = output / f"{record['id']}.npz"
        np.savez_compressed(path, image=image, mask=mask, affine=affine,
                            original_mask=original_mask, original_mask_affine=original_affine)
        metadata["cache_sha256"] = file_hash(path)
        save_json(path.with_suffix(".json"), metadata)
        print(f"Preprocessed {number}/{len(records)}: {record['id']} -> {image.shape}", flush=True)
    save_json(output / "split.json", partitions)
    save_json(output / "COMPLETE.json", {"patients": len(records), "version": VERSION,
                                           "split_sha256": file_hash(split), "audit_manifest_sha256": file_hash(Path(audit) / 'manifest.json')})
    print("Complete. All output files are derivatives; the downloaded raw data remain unchanged.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Check every DWI/ADC/mask without editing raw files")
    audit.add_argument("--raw", required=True, type=Path)
    audit.add_argument("--centers", type=Path)
    audit.add_argument("--output", type=Path, default=Path("results/audit"))
    audit.add_argument("--expected", type=int, default=250)
    split = commands.add_parser("split", help="Create a fixed 175/25/50 split after a clear audit")
    split.add_argument("--audit", type=Path, default=Path("results/audit"))
    split.add_argument("--output", type=Path, default=Path("results/split.json"))
    split.add_argument("--seed", type=int, default=2026)
    for name in ["inspect", "prepare"]:
        p = commands.add_parser(name, help="Inspect 1-3 training patients" if name == "inspect" else "Preprocess all 250 patients")
        p.add_argument("--audit", type=Path, default=Path("results/audit"))
        p.add_argument("--split", type=Path, default=Path("results/split.json"))
        p.add_argument("--output", type=Path, default=Path("results/inspection" if name == "inspect" else "results/preprocessed"))
        if name == "inspect":
            p.add_argument("--count", type=int, default=3)
    checksum = commands.add_parser("checksum", help="Verify the downloaded ZIP against the published Zenodo MD5")
    checksum.add_argument("--zip", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "audit":
            summary = audit_dataset(args.raw, args.output, args.centers, args.expected)
            if summary["errors"] or summary["requires_review"]:
                raise SystemExit(2)
        elif args.command == "split":
            make_split(args.audit, args.output, args.seed)
        elif args.command == "inspect":
            inspect_patients(args.audit, args.split, args.output, args.count)
        elif args.command == "prepare":
            prepare_all(args.audit, args.split, args.output)
        else:
            actual = file_hash(args.zip, "md5")
            expected = "302ee280373cdd5c190ab763d72a7a50"
            print(f"Computed MD5: {actual}\nExpected MD5: {expected}")
            if actual != expected:
                raise ValueError("Checksum differs from Zenodo record 7960856. Verify the downloaded version/file before extraction.")
            print("PASS: archive checksum matches the specified Zenodo download")
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.exit(2, f"STOP: {error}\n")


if __name__ == "__main__":
    main()
