# Phase-Aware GP Dynamics Study: Agent Run Manual

## Purpose
This manual is for an AI agent that already knows the scientific background of IndPenSim and phase-aware surrogate modeling.

It explains:
1. What the script does end-to-end.
2. How to run it reliably.
3. What outputs to validate.
4. How to interpret outputs for decision-making.
5. What current limitations exist in this implementation.

Primary script:
- phase_gp_dynamics_test.py

---

## 1. What the Script Does

The script executes a complete benchmarking pipeline comparing a global GP dynamics model against phase-specific GP dynamics models.

### Pipeline stages
1. Load and inspect data.
2. Clean data and remove non-physical values.
3. Resample each batch to a common time grid.
4. Generate phase labels using one or both methods:
   - rule-based biology-inspired logic
   - unsupervised K-means clustering
5. Build supervised dynamics tuples:
   - inputs: x_t and u_t
   - targets: delta x_t
   - label: phase_label_t
6. Split into train/val/test by whole batches.
7. Train global GP dynamics model.
8. Train multi-phase GP dynamics model set.
9. Evaluate one-step metrics and rollout metrics.
10. Run paired statistical comparison on per-batch rollout RMSE.
11. Run open-loop policy optimization on surrogates.
12. Save plots and tabular summaries.

---

## 2. Environment Setup

## 2.1 Required Python packages
Minimum:
- numpy
- pandas
- matplotlib
- scikit-learn

Optional but recommended:
- scipy (paired t-test)
- cma (CMA-ES optimizer)

Install example:

python -m pip install numpy pandas matplotlib scikit-learn scipy cma

If cma is not installed, the script automatically falls back to random search in policy optimization.

If scipy is not installed, paired t-test values are returned as NaN and only mean difference fallback is available.

## 2.2 Working directory
Run commands from repository root containing:
- phase_gp_dynamics_test.py
- Mendeley_data/100_Batches_IndPenSim_V3.csv
- Mendeley_data/100_Batches_IndPenSim_Statistics.csv

---

## 3. Data Assumptions and Auto-Detection

The script expects:
- a time column named Time (h)
- a recognizable batch column such as:
  - Batch reference(Batch_ref:Batch ref)
  - Batch ref
  - Batch ID

Raman columns are automatically dropped when column names are numeric strings (for example 2400, 2399, ...).

The script auto-selects state and control columns from candidate lists defined near the top of phase_gp_dynamics_test.py:
- STATE_CANDIDATES
- CONTROL_CANDIDATES

If less than 4 states or less than 3 controls are found, execution stops with a runtime error.

---

## 4. Run Commands

## 4.1 Default run
python phase_gp_dynamics_test.py

## 4.2 Explicit paths
python phase_gp_dynamics_test.py \
  --data_csv Mendeley_data/100_Batches_IndPenSim_V3.csv \
  --meta_csv Mendeley_data/100_Batches_IndPenSim_Statistics.csv \
  --out_dir results/phase_gp_test

## 4.3 Faster debug run (reduced compute)
python phase_gp_dynamics_test.py \
  --label_methods rule \
  --phase_counts 3 \
  --max_train_points 5000 \
  --rollout_horizon_steps 80 \
  --policy_population 12 \
  --policy_iters 8 \
  --out_dir results/phase_gp_test_debug

## 4.4 Run without CMA-ES
python phase_gp_dynamics_test.py --no_cmaes

## 4.5 Run without PCA before K-means
python phase_gp_dynamics_test.py --no_kmeans_pca

---

## 5. Key CLI Arguments

Data and split:
- --data_csv
- --meta_csv
- --out_dir
- --dt_hours
- --test_frac
- --val_frac
- --random_seed

Phase labeling:
- --label_methods (comma-separated, for example rule,kmeans)
- --phase_counts (comma-separated, for example 2,3)
- --smooth_window
- --no_kmeans_pca
- --kmeans_pca_components

GP:
- --gp_length_scale
- --gp_noise
- --gp_alpha
- --max_train_points
- --rollout_horizon_steps

Policy optimization:
- --policy_segments
- --policy_population
- --policy_iters
- --no_cmaes

---

## 6. What Gets Saved

All outputs are written to the selected out directory.

Core files:
1. data_inspection.json
   - row counts, batch counts, selected states/controls, standardized name map.
2. config_used.json
   - full resolved runtime config.
3. experiment_summary.csv
   - main comparative metrics table.
4. phase_labels_rule_2ph.csv, phase_labels_rule_3ph.csv, etc.
   - per sample phase assignments for each configuration.

Plots per configuration (label_method + phase_count):
- error_distribution_<suffix>.png
- true_trajectory_by_phase_<suffix>.png
- policy_objectives_<suffix>.png

---

## 7. How to Interpret experiment_summary.csv

Each row corresponds to one configuration pair:
- label method (rule or kmeans)
- phase count (2 or 3)

Important columns:
1. global_one_step_rmse, global_one_step_mae, global_one_step_nll
2. multiphase_one_step_rmse, multiphase_one_step_mae, multiphase_one_step_nll
3. global_rollout_rmse_mean
4. multiphase_rollout_rmse_mean
5. paired_t_stat, paired_t_p_value
6. global_train_time_s, multiphase_train_time_s
7. global_pred_latency_ms_per_sample, multiphase_pred_latency_ms_per_sample
8. policy_obj_global_gp, policy_obj_multiphase_gp

Decision logic for model preference:
1. Prefer lower rollout RMSE over one-step gains.
2. Check whether paired_t_p_value indicates statistical significance.
3. Evaluate computational tradeoff:
   - multiphase often increases training complexity
   - may increase or decrease prediction latency depending on implementation
4. For control-oriented use, compare policy objective columns.

---

## 8. Recommended Agent Workflow

Use this fixed order for robust execution:

1. Validate package availability.
2. Run a small debug configuration first.
3. Check data_inspection.json for selected state/control columns.
4. Run full experiment for all requested configurations.
5. Parse experiment_summary.csv and generate a concise decision report.
6. Verify that all label files and plot files exist.
7. Report any NaN metrics and root-cause candidates.

---

## 9. Known Implementation Limits

This script is a practical test harness, not a production control stack.

Current limits:
1. GP outputs are modeled independently by dimension (not full multi-output covariance).
2. Rule-based phase thresholds are fixed in code (not currently exposed as CLI arguments).
3. Open-loop policy comparison is surrogate-level and does not yet execute optimized policies on the true simulator engine.
4. True-vs-predicted phase plot currently emphasizes true next-state trajectories by phase; it is not a full trajectory overlay figure from both models.
5. K-means is fitted globally on all batches before per-batch label assignment.

---

## 10. Failure Modes and Recovery

Failure: Missing scikit-learn
- Symptom: ImportError at startup.
- Action: install scikit-learn.

Failure: Not enough state/control variables found
- Symptom: RuntimeError about candidate matching.
- Action: update STATE_CANDIDATES and CONTROL_CANDIDATES in script.

Failure: Very slow GP training
- Symptom: long runtime or memory pressure.
- Action:
  1. reduce --max_train_points
  2. run fewer configurations
  3. reduce rollout horizon and policy optimizer iterations

Failure: NaN or unstable metrics
- Symptom: NaN in summary columns.
- Action:
  1. inspect data_inspection.json
  2. inspect phase label balance in saved label CSV
  3. reduce smooth window or change labeling method

---

## 11. Suggested Standard Run Plan

For publication-quality comparison in this repository state:

1. Reproducibility baseline:
   - set --random_seed to a fixed value
2. Full benchmark:
   - --label_methods rule,kmeans
   - --phase_counts 2,3
3. Sensitivity pass:
   - vary --dt_hours
   - vary --smooth_window
   - vary --max_train_points
4. Statistical robustness:
   - repeat with multiple random_seed values
   - aggregate per-run summary tables externally

---

## 12. Minimal Command Set for an Autonomous Agent

Command A: smoke test
python phase_gp_dynamics_test.py --label_methods rule --phase_counts 2 --max_train_points 3000 --policy_population 8 --policy_iters 5 --out_dir results/smoke

Command B: full benchmark
python phase_gp_dynamics_test.py --label_methods rule,kmeans --phase_counts 2,3 --out_dir results/full

Command C: no-cma fallback benchmark
python phase_gp_dynamics_test.py --no_cmaes --out_dir results/full_no_cma

After each command, verify:
- experiment_summary.csv exists
- config_used.json exists
- at least one phase_labels_* file exists
- expected plots exist

---

## 13. Practical Notes for Handover

If this manual is used by another AI agent, include this handover metadata in the final run report:
1. git commit hash (if available)
2. exact command used
3. wall-clock runtime
4. package versions
5. output directory path
6. any warnings or fallback paths triggered

This ensures downstream reproducibility and model comparison traceability.
