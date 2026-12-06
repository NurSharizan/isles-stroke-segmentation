# Attribution and source provenance

`third_party/efficientmednext` contains two unmodified architecture files and package markers from SLDGroup/EfficientMedNeXt, pinned to commit `803f7efed9b728ac93ae4e0d8a2602501135241f`. The authors' Apache-2.0 LICENSE is retained. SHA-256 values are in SOURCE.json and checked before model construction. Cite Rahman, Munir and Marculescu, EfficientMedNeXt, MICCAI 2025.

`third_party/isles22` contains the official ISLES22 evaluation source as a **reference**, its MIT license and source metadata. `eval_utils_compat.py` changes deprecated NumPy aliases `np.bool` and `np.float` to `np.bool_` and `np.float64`; no metric algorithm is changed. Runtime `metrics.py` uses SciPy for efficient 26-connected labelling and is checked against this compatibility reference on synthetic cases. The package does not claim official challenge certification.

The original `augment.py`, frozen split and weights were carried over from the user's previous project handoff. Newly added scripts implement this controlled pilot and reporting workflow. No dataset images, masks or trained weights are redistributed in this ZIP.
