# Assignment: Project1

Source: ECCE735_Course_Projects_Fall-2026(6).docx supplied by the user.

Project 1

Reproduction and Adaptation of EfficientMedNeXt for Lightweight 3D
Ischemic Stroke Lesion Segmentation on ISLES 2022

Reference: Rahman, Munir, and Marculescu, EfficientMedNeXt, MICCAI 2025.

Objective

Reproduce the EfficientMedNeXt architecture and adapt it to binary segmentation of acute and subacute ischemic stroke lesions. The project will test whether a compact 3D CNN can preserve small-lesion sensitivity while remaining practical for single-GPU training and inference. The final model will use only DWI and ADC; FLAIR is excluded to avoid the additional registration problem. 

Data and preprocessing

Use the 250 labeled ISLES 2022 cases. Create a fixed patient-level split of 175/25/50 subjects for training/validation/testing; no slices or patches from one subject may cross splits. Resample DWI, ADC, and labels to 1 mm isotropic DWI space, normalize each modality over nonzero brain voxels, and train on lesion-aware 96 x 96 x 96 patches. Apply random flips, rotations, scale/intensity shifts, and Gaussian noise.

Model and training protocol

Primary model: EfficientMedNeXt-L (2.19M parameters), with base width 32, DMRFB blocks [3,4,4,4,4,4,4,4,3], full-resolution decoder, residual paths, and deep supervision.

Inputs/outputs: two-channel DWI+ADC input and a two-class voxel-wise output (background/lesion).

Optimization: Dice + cross-entropy loss, AdamW (learning rate 1e-3, weight decay 0.08), 45,000 steps, mixed precision, effective batch size 2, and selection of the checkpoint with the best validation Dice.

Hardware target: one 16-24 GB NVIDIA GPU; gradient accumulation is allowed when batch size 2 does not fit.

Required comparisons and ablations

Stroke baseline: 3D SegResNet trained with the identical data split, patches, augmentations, and training budget.

High-resolution decoder: EfficientMedNeXt-L versus EfficientMedNeXt-M (2.17M parameters, high-resolution stage removed) to isolate its effect on small-lesion detection.

Modality contribution: DWI-only versus DWI+ADC using the primary model.

Evaluation

Report the official ISLES measures: Dice, lesion-wise F1, absolute volume difference, and absolute lesion-count difference. Also report HD95, parameter count, FLOPs for a 96-cubed patch, peak GPU memory, and mean inference time per case. Include per-case results and qualitative overlays for small, multifocal, and large lesions.

Expected outcome: a reproducible model below 2.2M parameters and an evidence-based conclusion on whether retaining the full-resolution decoder improves lesion-wise F1 for small infarcts.

Deliverables

Submit the report, complete source code, environment file, preprocessing and training scripts, fixed split file, configuration files, trained checkpoint, quantitative results, efficiency profile, and reproducible inference command.

Dataset link: https://zenodo.org/records/7960856 

Repository: https://github.com/SLDGroup/EfficientMedNeXt  

General deliverables: group maximum3;midterm10%;8-page IEEE conference report30%;GitHub-format software30%;final presentation20%;demonstration video10%.
