"""Fixed validation CSV schema; independent of extra fields in evaluator summaries."""
METRICS = ['dice','lesion_f1','avd_ml','ald','hd95_mm','hd95_penalized_mm',
           'small_lesion_recall','voxel_precision','voxel_recall','iou']
FIELDS = ['n_cases'] + [name for m in METRICS for name in [m,m+'_n_defined',m+'_median']]
FIELDS += ['dice_nonempty','both_empty_cases','one_empty_cases','missed_entire_positive_cases',
           'inference_seconds','gpu_peak_allocated_gib','gpu_peak_reserved_gib',
           'inference_fp32_retry_windows','network_windows','network_inference_seconds','native_postprocess_seconds']

def validation_history_row(step, summary):
    row={'step':int(step)}
    for grid in ['prepared','native']:
        for key in FIELDS:
            row[grid+'_'+key]=summary[grid].get(key)
    return row
