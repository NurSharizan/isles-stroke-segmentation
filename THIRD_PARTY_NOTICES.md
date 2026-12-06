# Third-party sources

- EfficientMedNeXt author source: https://github.com/SLDGroup/EfficientMedNeXt , commit803f7efed9b728ac93ae4e0d8a2602501135241f. Three unchanged reviewed architecture files, their SHA-256 manifest and Apache-2.0 licence are under third_party/efficientmednext. The project M adapter is separately identified in m_adapter.py. Architecture files are not silently rewritten.
- ISLES22 official evaluation: https://github.com/ezequieldlrosa/isles22 . Source metadata and MIT licence are under third_party/isles22. The compatibility copy changes deprecated NumPy aliases only; parity tests compare the required four ISLES metrics.
- This portable subset does not include IEEEtran.cls, report generators, or presentation generators. The original notice retained in reference_core describes its larger source package.
- PyTorch,MONAI,NumPy,SciPy,NiBabel,pandas,Matplotlib,fvcore,python-pptx,Pillow,imageio and pypdf remain separate dependencies under their respective licences. Their versions are specified/recorded; binaries are not vendored in the source ZIP.
- ISLES MRI data and patient annotations are obtained separately from https://zenodo.org/records/7960856 . Cite the dataset publication. No raw images or newly trained scientific checkpoint is invented in this code release.

Project wrappers and generators are covered by the root MIT licence. Third-party licences take precedence for their files.
