# Aggregate TEST evidence

- released_mask_seed_metrics.csv contains 70 fixed-mask TEST evaluations over five seeds per classifier and dataset.
- main_split_means.csv, direct_split_means.csv, and shuffle_split_means.csv store means over five seeds within each partition and input configuration.
- ablation_split_deltas.csv stores full-minus-removed Macro-F1 contrasts, with separately refitted full-input controls.
- ranking_seed_metrics.csv stores per-fit ranking summaries across all 5,400 Main fits, including the original Ponzi Pure36-only arms.
- matched_split_means.csv stores metrics averaged over the five training seeds on the frozen matching subsets.
- matching_balance_coverage.csv stores one balance and coverage record per dataset and partition.

F1, precision, recall, accuracy, FPR, AP, and AUC in the aggregate inputs are fractions. The result tables present percentages and percentage points. The ablation input is already in percentage points. The matching diagnostic measures standardized differences.
