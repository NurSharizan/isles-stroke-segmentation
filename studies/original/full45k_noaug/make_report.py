"""Generate an eight-page IEEEtran report from REAL final-test results, then compile/check it."""
import argparse
import shutil
import subprocess
from pathlib import Path
import pandas as pd
from common import ROOT,VARIANTS,read_json,write_json,sha

LABELS=dict(L_DWI_ADC='L DWI+ADC',M_DWI_ADC='M DWI+ADC',L_DWI='L DWI',SegResNet_DWI_ADC='SegResNet')

def tex(value):
    translation={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(translation.get(c,c) for c in str(value))

def fmt(x,places=3):
    try:return f'{float(x):.{places}f}' if pd.notna(x) else '--'
    except (ValueError,TypeError):return '--'

def score_table(df):
    lines=[r'\begin{tabular}{lrrrrrr}\toprule Model & Dice & F1 & AVD & ALD & HD95 & HD n\\\midrule']
    for variant in VARIANTS:
        r=df[df.model==variant].iloc[0]
        values=[fmt(r[k],3 if k in ['dice','lesion_f1'] else 2) for k in ['dice','lesion_f1','avd_ml','ald','hd95_mm']]
        values.append(f'{int(r.hd95_mm_n_defined)}/{int(r.n_cases)}')
        lines.append(tex(LABELS[variant])+' & '+' & '.join(values)+r'\\')
    return '\n'.join(lines+[r'\bottomrule\end{tabular}'])

def build(out,compile_pdf=True):
    out=Path(out).resolve();comparison=out/'evaluations/test/comparison';protocol=read_json(out/'evaluations/test/protocol.json')
    if protocol['split']!='test' or protocol['smoke'] or len(protocol['ids'])!=50:raise ValueError('Final report requires all 50 held-out patients, never a smoke/validation substitute.')
    data=pd.read_csv(comparison/'model_summary.csv');cohorts=pd.read_csv(comparison/'cohort_metrics.csv');paired=pd.read_csv(comparison/'decoder_small_infarct_paired.csv')
    training=pd.read_csv(out/'training_summary/training_efficiency.csv');groups=read_json(comparison/'reference_cohorts.json')
    team=read_json(ROOT/'team.json');report=out/'submission_materials/report';assets=report/'assets';assets.mkdir(parents=True,exist_ok=True)
    for src,name in [(comparison/'native_comparison.png','accuracy_native.png'),(comparison/'prepared_comparison.png','accuracy_prepared.png'),
        (out/'training_summary/learning_curves.png','learning_curves.png')]:shutil.copyfile(src,assets/name)
    gallery=groups['selected_gallery_cases']
    for group,label in [('small_infarct_total_le_1ml','small'),('multifocal','multifocal'),('large_total_gt10ml','large')]:
        if group in gallery:
            for variant,suffix in [('L_DWI_ADC','L'),('M_DWI_ADC','M')]:
                shutil.copyfile(out/'evaluations/test'/variant/'overlays'/f'{gallery[group]}.png',assets/f'{label}_{suffix}.png')
    native=data[data.grid=='native'];prepared=data[data.grid=='prepared'];primary=native[native.model=='L_DWI_ADC'].iloc[0]
    cfg=read_json(out/'runs/L_DWI_ADC/config.json');c=cfg['settings'];p=paired[(paired.cohort=='small_infarct_total_le_1ml')&(paired.grid=='native')&(paired.metric=='lesion_f1')].iloc[0]
    efficiency=[r'\begin{tabular}{lrrrr}\toprule Model & M params & GFLOPs & s/case & GiB\\\midrule']
    for variant in VARIANTS:
        r=native[native.model==variant].iloc[0]
        efficiency.append(tex(LABELS[variant])+' & '+' & '.join([fmt(r.parameters/1e6),fmt(r.arithmetic_gflops_fma2,1),fmt(r.inference_seconds,2),fmt(r.peak_allocated_max_gib,2)])+r'\\')
    efficiency='\n'.join(efficiency+[r'\bottomrule\end{tabular}'])
    train_table=[r'\begin{tabular}{lrrr}\toprule Model & Updates & Wall h & Train GiB\\\midrule']
    for variant in VARIANTS:
        r=training[training.model==variant].iloc[0]
        train_table.append(tex(LABELS[variant])+' & '+str(int(r.successful_updates))+' & '+fmt(r.training_wall_hours,2)+' & '+fmt(r.training_peak_allocated_gib,2)+r'\\')
    train_table='\n'.join(train_table+[r'\bottomrule\end{tabular}'])
    small=[r'\begin{tabular}{lrrr}\toprule Model & Small-case F1 & Cases & Small recall\\\midrule']
    for variant in VARIANTS:
        r=cohorts[(cohorts.model==variant)&(cohorts.grid=='native')&(cohorts.cohort=='small_infarct_total_le_1ml')].iloc[0]
        overall=native[native.model==variant].iloc[0]
        small.append(tex(LABELS[variant])+' & '+fmt(r.lesion_f1)+' & '+str(int(r.n_cases))+' & '+fmt(overall.small_lesion_micro_recall)+r'\\')
    small='\n'.join(small+[r'\bottomrule\end{tabular}'])
    precision=tex(c['precision']);gpu=tex(read_json(out/'evaluations/test/L_DWI_ADC/COMPLETE.json')['environment']['gpu'])
    tokens=dict(TITLE=tex(team['title']),AUTHORS=tex(', '.join(team['authors'])),AFFILIATION=tex(team['affiliation']),COURSE=tex(team['course']),
        DICE=fmt(primary.dice),F1=fmt(primary.lesion_f1),HD=fmt(primary.hd95_mm,2),TIME=fmt(primary.inference_seconds,2),
        NATIVE=score_table(native),PREPARED=score_table(prepared),EFFICIENCY=efficiency,TRAINING=train_table,SMALL=small,
        DELTA=fmt(p.mean_delta),CILOW=fmt(p.ci_low),CIHIGH=fmt(p.ci_high),NPAIRS=int(p.n_pairs),PRECISION=precision,GPU=gpu,
        CHECKPOINTS=', '.join(tex(LABELS[v])+': '+str(int(read_json(out/'runs'/v/'completed.json')['best_step'])) for v in VARIANTS),
        RETRYTRAIN=', '.join(tex(LABELS[v])+': '+str(int(training.loc[training.model.eq(v),'fp32_retry_microbatches'].iloc[0])) if 'fp32_retry_microbatches' in training else tex(LABELS[v])+': not recorded' for v in VARIANTS),
        RETRYINFER=', '.join(tex(LABELS[v])+': '+str(int(native.loc[native.model.eq(v),'inference_fp32_retry_windows'].iloc[0])) if 'inference_fp32_retry_windows' in native else tex(LABELS[v])+': not recorded' for v in VARIANTS),
        TRAINHOURS=fmt(training.training_wall_hours.sum(),2),COMMIT=tex(cfg['constructor'].get('common','common.json')))
    preamble=r'''\documentclass[conference]{IEEEtran}
\usepackage{graphicx,amsmath,amssymb,booktabs,url,balance}
\newcommand{\reportimage}[2]{\noindent\IfFileExists{#2}{\includegraphics[width=\linewidth,height=#1,keepaspectratio]{#2}}{\fbox{No eligible reference case in this cohort}}}
\title{@@TITLE@@}
\author{\IEEEauthorblockN{@@AUTHORS@@}\IEEEauthorblockA{@@AFFILIATION@@\\@@COURSE@@}}
\begin{document}\maketitle
'''
    pages=[r'''
\begin{abstract}
We adapt EfficientMedNeXt to binary three-dimensional ischemic-stroke segmentation using DWI and ADC from ISLES 2022. Four configurations compare architecture, decoder resolution and modality contribution under a fixed patient split and 45,000 optimizer updates. This requested no-augmentation experiment excludes both duplicate records, leaving 173 active training cases, and retains supplied empty annotations. These changes are declared deviations from the assignment baseline. On the 50-patient test set, the primary model obtains mean native-grid Dice @@DICE@@, lesion F1 @@F1@@ and HD95 @@HD@@ mm under the declared empty-mask policy. Mean inference time is @@TIME@@ seconds per case. We provide patient-level errors, small-infarct analyses, efficiency profiles, qualitative overlays and reproducible inference. These results describe one training seed and do not establish clinical suitability or training-seed significance.
\end{abstract}
\begin{IEEEkeywords}ischemic stroke, segmentation, EfficientMedNeXt, DWI, ADC, reproducibility\end{IEEEkeywords}
\section{Background and objectives}
Ischemic stroke interrupts blood supply to brain tissue. Segmentation assigns a background or lesion label to each voxel rather than a single diagnosis to an entire scan. The supplied annotation is the supervised reference: a model is optimized to agree with that mask, not given an independent mechanism to verify its clinical correctness. Small and spatially separated lesions make voxel overlap alone insufficient to characterize detection performance.

DWI is sensitive to water diffusion, while ADC estimates apparent diffusivity. Their complementary appearance motivates a two-channel input. FLAIR is excluded by the project protocol to avoid an additional registration problem. The experiment evaluates segmentation against supplied annotations rather than making clinical diagnostic claims.

EfficientMedNeXt introduces multi-receptive dilated convolution blocks and a compact decoder for volumetric medical segmentation~\cite{efficient}. Its paper evaluates other anatomy/tasks; reported paper Dice is not a direct stroke target. ISLES 2022 provides the stroke MRI and expert-reference context for this adaptation~\cite{isles}. The implementation and evaluation resources are publicly available~\cite{repo,islescode}.

\subsection{Research questions}
We ask whether a model below 2.2 million parameters offers a useful accuracy/efficiency trade-off against SegResNet; whether retaining the full-resolution decoder improves lesion-wise F1 for small infarcts; and whether adding ADC improves performance over DWI alone. Required comparisons share patient assignments, patch strategy, augmentation, optimizer budget and model-selection rule. An observed improvement in one endpoint is not assumed to imply an improvement in every endpoint.

The primary output of this work is a reproducible comparison. All four best checkpoints are selected using validation Dice, then evaluated on the same 50 held-out patients after the evaluation choices are frozen. Native-grid metrics are primary; prepared-grid metrics are reported alongside them. Both grids are identified explicitly throughout the report.
''',r'''
\section{Data preparation and annotation policy}
\subsection{Dataset organization and integrity}
The dataset contains 250 labelled records with DWI, ADC and a binary lesion mask. Acquisition-centre metadata describes the imaging source and is not the lesion annotation. The archived patient-level partition contains 175 training, 25 validation and 50 test records; the active training list excludes 0090/0169, leaving 173 training records and 248 active records overall. Slices, crops and patches inherit their parent's partition. No test image is used by the training sampler or for checkpoint selection.

The audit checks readability, missing modalities, finite intensities, binary labels, dimensions, physical geometry and exact duplicated content. Raw files are preserved. Image-array shape equality alone does not establish anatomical alignment; affine-aware overlays provide a visual check. Automated checks do not medically verify every annotation boundary.

\subsection{Documented exceptions}
Records 0090 and 0169 contain identical MRI inputs with conflicting supplied annotations. Both are excluded from training in this experiment, without selecting either supplied annotation as the preferred truth. Original files remain archived. The other 173 training records each have sampling weight 1; the original archival weight file is not the resolved training policy. Empty training masks 0150/0170 and empty validation mask 0151 are retained as supplied. Empty annotations encode background for the loss; their existence alone does not prove absence of stroke.

The reviewed qform/sform differences in 0149/0228 are recorded. The export preserves a consistent supplied best affine, retaining original mask geometry for native evaluation. Unexpected geometry problems abort processing rather than silently shifting labels. This experiment disables augmentation and excludes the pair together. Its comparison with an earlier augmented keep-duplicate run cannot isolate either change; that requires controlled single-factor experiments.

\subsection{Common spatial and intensity processing}
DWI directions and origin define an isotropic 1-mm output grid. DWI/ADC use linear interpolation and masks use nearest-neighbour interpolation. Original binary masks and affines are stored without re-interpolating the native reference. For modality $m$, normalization uses its nonzero resampled foreground $B_m$:
\begin{equation}z_m(v)=\frac{x_m(v)-\mu_{B_m}}{\sigma_{B_m}},\quad v\in B_m.\end{equation}
Background remains zero. Nonzero support is a practical foreground proxy, not a newly verified anatomical brain segmentation. The implementation stops for invalid, constant or nonfinite inputs.

\subsection{Lesion-aware patches and augmentation}
A patch is $96\times96\times96$ voxels, corresponding to a 96-mm cube on this grid. Sampling uses lesion, nonlesion foreground and background probabilities 0.5/0.4/0.1; empty-mask cases sample image foreground. Lesion-centre jitter is up to 12 voxels; bounded rejection and fallback are recorded. Patches are drawn online, not counted as independent patients.

All transform augmentation is disabled for every model: no flips, rotations, spatial scaling, intensity changes or Gaussian noise. All probabilities are zero and configured ranges are identities; the sampler also hard-disables augmentation. Random lesion-aware crop selection and its $\pm12$-voxel centre jitter remain part of the common patch-sampling strategy, not image transformation. Identity patch extraction uses integer-grid coordinates; supplied intensities and binary labels are copied without nonidentity transforms.

This is a no-augmentation data-policy experiment, not an exact execution of the assignment's augmentation requirement or its original 175 active training records. The architecture, optimizer budget, validation and 50-case evaluation requirements remain shared.
''',r'''
\section{Models and full-budget training}
\subsection{Architectural adaptation}
The main model is EfficientMedNeXt-L with base width 32, block counts $[3,4,4,4,4,4,4,4,3]$, residual paths, full-resolution decoding and deep supervision. The DMRFB implementation uses the unchanged reviewed author sources at commit \texttt{803f7efe} (full hash in the source manifest). Two input channels represent DWI and ADC; each output voxel has background and lesion logits. Binary references retain labels 0/1.

The M adaptation removes the highest-resolution decoder stage and its head, retaining four native-resolution heads. Its primary logits are trilinearly upsampled to the patch grid before sliding-window blending. L retains five heads. The DWI-only L changes only the input-channel count; stored ADC is not passed into its network. Standard 3D SegResNet uses 32 initial filters, down-block counts $(1,2,2,4)$, up-block counts $(1,1,1)$ and group normalization. SegResNet has no artificial deep-supervision heads.

The constructors verify parameter counts: 2,193,675 for L DWI+ADC; 2,167,273 for M; 2,193,643 for L DWI; and 18,796,866 for this SegResNet baseline. The below-2.2M objective applies to the primary lightweight model, not to a requirement that every comparator have the same capacity.

\subsection{Objective and optimization}
All runs use AdamW with learning rate $10^{-3}$, weight decay .08, betas $(.9,.999)$ and epsilon $10^{-8}$. The learning rate remains constant. The effective batch size is two, implemented by accumulating two one-patch microbatches. Each run completes 45,000 successful optimizer updates; skipped FP16-overflow attempts do not count toward that budget.

For one sample and one head, foreground soft Dice and cross-entropy are combined with equal weights:
\begin{align}
 D(p,y)&=\frac{2\sum_v p_vy_v+\epsilon}{\sum_v p_v+\sum_vy_v+\epsilon},\\
 \mathcal L&=\sum_h w_h\bigl[1-D(p_h,y_h)+\operatorname{CE}(l_h,y_h)\bigr].
\end{align}
The smoothing constant is $10^{-5}$. References for auxiliary heads use nearest-neighbour resizing. L weights are $(16,8,4,2,1)/31$, M weights $(8,4,2,1)/15$, and SegResNet weight 1. These explicit geometric weights preserve the project implementation; they are a disclosed adaptation, not a claim of identical paper head weighting.

\subsection{Numerics, selection and resumption}
All four models use declared @@PRECISION@@ automatic mixed precision with FP32 loss arithmetic. BF16 is used only on supporting GPUs; an explicitly selected FP16 protocol uses a gradient scaler. Nonfinite AMP logits/loss retry the same microbatch in FP32 before any optimizer step; inference uses the same declared window-retry rule. Counts and cost are exported for every model. If FP32 also fails, training stops with an emergency checkpoint. FP16 gradient overflow separately replays the whole update; no data are removed. CUDNN benchmarking and TF32 are disabled; deterministic CUDNN settings and seed 2026 are recorded. Cross-platform bitwise identity is not promised. Training FP32 retry microbatches: @@RETRYTRAIN@@. Final-test FP32 retry windows: @@RETRYINFER@@. The tables retain primary requested precision and actual retry counts rather than describing every operation as uniformly low precision.

Validation occurs every 500 successful updates. Mean prepared-grid validation Dice selects the best checkpoint; the first wins ties. Selected steps are @@CHECKPOINTS@@. Atomic resumable checkpoints save model, optimizer, scaler, sampler counter and RNG state every 100 updates. Logs beyond the last saved step are removed on resume so repeated work is not double-counted. Input, configuration, source and environment identities are checked before continuation.
''',r'''
\section{Evaluation protocol and measurement}
\subsection{Held-out inference and spatial mapping}
The final protocol fixes the four checkpoints, 50 test IDs, precision, spatial handling, threshold and postprocessing before test inference. Whole-volume prediction uses $96^3$ windows, window batch size one, 50\% overlap and Gaussian blending. GPU windows are stitched on CPU. No test-time augmentation, fitted threshold or component removal is applied. Foreground is selected when its logit exceeds the background logit.

Prepared metrics compare with the supplied resampled 1-mm reference. Native metrics linearly resample the continuous foreground-minus-background logit margin to the original annotation affine/shape and threshold afterward. The original native reference is used directly. Native metrics are primary; both grids are exported separately and not averaged together.

\subsection{Overlap, volume and lesion metrics}
Let $P$ and $G$ be binary prediction/reference. Dice is
\begin{equation}\operatorname{Dice}=\frac{2|P\cap G|}{|P|+|G|}.\end{equation}
Absolute volume difference is $||P|-|G||$ times the voxel volume in mL, computed using the absolute determinant of the spatial affine divided by 1000. Absolute lesion-count difference is $|N_P-N_G|$.

Lesions are 26-connected components. Under official ISLES any-overlap matching~\cite{islescode}, a reference component is detected by any prediction overlap; a predicted component is false positive when it overlaps no reference. Thus merged/split components are not evaluated by one-to-one instance matching. Lesion-wise F1 is
\begin{equation}F_1=\frac{2TP}{2TP+FP+FN}.\end{equation}
Both-empty Dice/F1 are 1; one-empty values are 0. Voxel precision/recall and IoU are supplementary. Per-case means and component-micro recall are distinct aggregations.

\subsection{HD95 and empty masks}
Surfaces use six-neighbour erosion. HD95 is the maximum of the two directed 95th-percentile surface distances~\cite{monai}, in physical millimetres. Orthogonal affines use spacing-aware distance transforms; sheared grids use full world-coordinate nearest-neighbour distances. Both-empty HD95 is 0 by declared policy. One-empty HD95 is undefined: it is flagged and excluded only from its defined-case mean, with coverage reported. A separately named grid-diagonal-penalized sensitivity score prevents complete failures from disappearing from a supplementary summary; it is not standard HD95.

\subsection{Small infarcts and efficiency}
The small-infarct case cohort has nonzero original total reference volume $\leq1$ mL; medium is 1--10 mL and large is $>10$ mL. Multifocal means more than one reference component. Small-component recall separately counts components $\leq1$ mL. These predeclared supplementary thresholds are not asserted to be official ISLES categories.

Fresh inference processes contain no optimizer states. Two warmup patches are excluded; CUDA is synchronized and memory peaks reset per case. Timing includes patch processing, transfers and CPU blending, and native remapping/decisions, but excludes disk loading, metrics and plotting. Training memory/time are reported separately. Profiles include saved/executed auxiliary heads. Convolution MACs and analytic arithmetic FLOPs state their conventions; fvcore supported-op estimates list unsupported operations~\cite{fvcore}. FLOP counts are not latency predictions.
''',r'''
\section{Quantitative test results}
\subsection{Primary native-grid results}
All configurations are evaluated on the same 50 test patients. Tables report case means; AVD is mL and HD95 is mm. Undefined-HD95 counts, medians, nonempty-only Dice and the penalized sensitivity score are available in the accompanying CSV files. A higher Dice is not assumed to imply better lesion detection.
\begin{center}\scriptsize\resizebox{\linewidth}{!}{@@NATIVE@@}\end{center}
\reportimage{.27\textheight}{assets/accuracy_native.png}

\subsection{Prepared-grid sensitivity analysis}
\begin{center}\scriptsize\resizebox{\linewidth}{!}{@@PREPARED@@}\end{center}
\reportimage{.27\textheight}{assets/accuracy_prepared.png}

The grids differ because resampling can change small-component connectivity, voxel counts and boundary positions. Higher native scores do not represent additional learning. We retain both complete tables rather than choosing the more favourable grid after seeing results. Native evaluation compares with the original stored annotation without redrawing it.

The per-case export permits inspection of failures hidden by an average. Volume error is interpreted alongside reference volume; count error and lesion F1 expose fragmentation or spurious components. Cases with a positive reference and empty prediction remain Dice/F1 failures even when their HD95 is undefined. An empty-reference correct prediction is reported separately to make its contribution to the mean transparent.

All six configuration pairs have paired patient differences and descriptive bootstrap intervals using 2,500 patient resamples. Those intervals are conditional on the saved checkpoints, not independent evidence of training-seed robustness. No multiple-comparison-adjusted significance claim is made.
''',r'''
\section{Decoder, modality and small-lesion analyses}
\subsection{Full-resolution decoder}
The L--M comparison changes the highest-resolution decoder stage while sharing the data policy, budget, input modalities and common training settings. The table separates small-infarct case F1 from small-component recall; these endpoints answer different questions.
\begin{center}\scriptsize\resizebox{\linewidth}{!}{@@SMALL@@}\end{center}
For the small-infarct native-grid case cohort, mean paired L-minus-M lesion F1 is @@DELTA@@ over @@NPAIRS@@ defined patient pairs. Its descriptive 95\% patient-bootstrap interval is [@@CILOW@@, @@CIHIGH@@]. The sign and interval should be read with the cohort size and single-seed limitation. A favourable Dice or component recall alone is not proof of the requested small-infarct F1 advantage.

\begin{center}\reportimage{.25\textheight}{assets/small_L.png}\\\small L DWI+ADC, reference-selected small infarct\end{center}
\begin{center}\reportimage{.25\textheight}{assets/small_M.png}\\\small M DWI+ADC, same patient\end{center}
Green denotes reference/prediction overlap, blue missed reference and red extra prediction. Figure selection uses reference size/count only, not the model's score. Array views are not labelled as clinical orientation.

\subsection{Modality contribution}
DWI-only and DWI+ADC use L with their respective input-channel counts. The DWI-only model never receives ADC. Evaluate this comparison using Dice, lesion F1, small-lesion recall, boundary error and efficiency together; adding a modality is not assumed to improve every endpoint. The complete paired table records the observed direction without relying on a chosen illustrative example.

\subsection{Qualitative selection}
The gallery selects the smallest eligible nonempty small-infarct case, the most multifocal eligible case and the largest reference-volume case. The same cases are displayed across models. Every test case also has a full-resolution prediction file on both grids and an overlay, supporting inspection beyond selected examples. Cohorts with no eligible reference are identified explicitly rather than populated with a fabricated example.
''',r'''
\section{Efficiency and representative appearances}
Measurements were taken on @@GPU@@ with common @@PRECISION@@ inference. Training wall time summed across the four configurations is @@TRAINHOURS@@ hours, excluding downtime between resumed sessions. It includes validation/checkpoint work; update-only time is also exported. Hardware-specific results should not be generalized to other GPUs without measurement.
\begin{center}\scriptsize\resizebox{\linewidth}{!}{@@EFFICIENCY@@}\end{center}
\begin{center}\scriptsize\resizebox{\linewidth}{!}{@@TRAINING@@}\end{center}
The second table reports training active wall time and training peak allocated GPU memory; these are distinct from the isolated inference measurements above. Reserved memory, skipped attempts, counted FP32-retry microbatches/windows and update-only timings are retained in the training-efficiency CSV.
GFLOPs in this table use the declared analytic FMA=2 operation model at batch one and a $96^3$ patch. Convolution-only MAC/FLOP counts and partial fvcore FMA=1 estimates are separate fields. GroupNorm/nonlinearity/interpolation costs are assigned explicit analytic conventions; address calculation and data copies are excluded. These estimates are not exact hardware instruction counts. A smaller parameter/FLOP count need not imply lower measured latency or memory.

\reportimage{.26\textheight}{assets/learning_curves.png}
Loss curves show 50-update moving means; raw losses and every validation checkpoint remain in CSV. A saved best checkpoint may precede update 45,000; all four training jobs nevertheless complete the full successful-update budget.

\begin{center}\reportimage{.22\textheight}{assets/multifocal_L.png}\\\small Reference-selected multifocal case\end{center}
\begin{center}\reportimage{.22\textheight}{assets/large_L.png}\\\small Reference-selected large-lesion case\end{center}
''',r'''
\section{Conclusion, limitations and reproducibility}
This experiment supplies a reproducible stroke adaptation and four controlled full-budget configurations. The primary model's native-grid mean Dice is @@DICE@@, lesion F1 @@F1@@ and defined-case HD95 @@HD@@ mm. The decoder question is assessed using the predeclared small-infarct cohort and paired F1 analysis rather than inferred from overall overlap alone. Modality contribution and architecture comparisons retain all required endpoints, including efficiency and patient failures.

The excluded pair has unresolved differing annotations. Excluding both avoids choosing a mask arbitrarily, but removes one distinct MRI input and does not establish annotation correctness. Omitting augmentation and excluding duplicates together changes two factors and does not isolate their separate effects. Empty masks are treated as the supplied reference; code does not establish whether a patient medically had no lesion. The audit and overlays establish technical checks, not clinical boundary verification. Resampling and any-overlap component matching have known effects on lesion-level interpretation.

Only one full training seed is used per configuration, and validation selects each checkpoint. The final test set must not be used to choose augmentation, thresholds, checkpoints or data policy. If test outputs were previously inspected elsewhere, that prior use must be disclosed; a software freeze file cannot undo it. The report makes no deployment/clinical-readiness claim and no direct numerical comparison with a different dataset's paper Dice.

\subsection{Reproducibility package}
The software includes the raw-data audit/export, online patch sampler, model definitions, resolved configuration files, environment specification and per-run installed-package snapshots. A fixed split and sampling-weight file accompany all four best checkpoints. Checkpoint files contain architecture/configuration identity; resumable states additionally contain optimizer/scaler/RNG/sampler state. Hash manifests tie inputs, code, settings and results together.

For each model, quantitative exports contain both-grid per-case and per-lesion results, cohort metrics, paired comparisons, profiles and prediction images. A single inference command takes the saved best checkpoint plus a prepared DWI/ADC case and writes a binary NIfTI prediction without requiring an annotation. The submission audit checks the 45k budgets, final 50-case coverage, profiles, overlays and report/presentation/video presence before packaging. Actual data remain a separately obtained ISLES download.

\subsection{Reasonable future work}
Further training seeds could assess stability, and expert review could clarify disputed/empty annotations. These are future investigations, not outcomes claimed by this submission. Any attempt to attribute effects specifically to augmentation or duplicate exclusion requires matched single-factor comparisons with the remaining settings fixed.

\balance
\begin{thebibliography}{6}
\bibitem{efficient} M. M. Rahman, M. Munir, and R. Marculescu, ``EfficientMedNeXt: Multi-Receptive Dilated Convolutions for Medical Image Segmentation,'' MICCAI, 2025. \url{https://papers.miccai.org/miccai-2025/paper/4895_paper.pdf}.
\bibitem{isles} J. A. Hernandez Petzsche et al., ``ISLES 2022: A multi-center magnetic resonance imaging stroke lesion segmentation dataset,'' Scientific Data, 2022. \url{https://doi.org/10.1038/s41597-022-01875-5}.
\bibitem{repo} SLDGroup, EfficientMedNeXt author implementation. \url{https://github.com/SLDGroup/EfficientMedNeXt}.
\bibitem{islescode} E. de la Rosa et al., ISLES22 evaluation implementation. \url{https://github.com/ezequieldlrosa/isles22}.
\bibitem{monai} MONAI, Metric documentation, version 1.5.1. \url{https://docs.monai.io/en/1.5.1/metrics.html}.
\bibitem{fvcore} fvcore, FLOP-count documentation. \url{https://github.com/facebookresearch/fvcore/blob/main/docs/flop_count.md}.
\end{thebibliography}
''']
    document=preamble+'\n\\clearpage\n'.join(pages)+'\n\\end{document}\n'
    for key,value in tokens.items():document=document.replace('@@'+key+'@@',str(value))
    if '@@' in document:raise ValueError('Unresolved report token.')
    shutil.copyfile(ROOT/'report_template/IEEEtran.cls',report/'IEEEtran.cls');(report/'report.tex').write_text(document,encoding='utf-8')
    metadata=dict(source='Final 50-patient test results; no invented measurements',team=team,primary_grid='native',required_pages=8,
        comparison_sha256=sha(comparison/'model_summary.csv'),small_cohort_paired_sha256=sha(comparison/'decoder_small_infarct_paired.csv'),compiled=False)
    if compile_pdf:
        from report_compile import compile_report
        metadata=compile_report(report,metadata)
    write_json(report/'REPORT_STATUS.json',metadata);print('Generated IEEE report:',report);return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--source-only',action='store_true');a=p.parse_args();build(a.out,not a.source_only)
