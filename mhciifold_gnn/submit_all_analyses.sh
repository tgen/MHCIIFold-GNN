#!/bin/bash
# Submit all supplementary-table analyses.   Run with:  bash submit_all_analyses.sh

cd /home/mmulazimoglu/risk_scripts/mhciifold_gnn_scripts

# # S8 + S9 together, from the per-allele test CSVs.
# sbatch --job-name=s8s9  run_analysis.sh bootstrap_wilcoxon_from_csv.py

# sbatch --job-name=s10_orientation  run_analysis.sh orientation_threshold_analysis.py

# sbatch --job-name=s11_ablation  run_analysis.sh ablation_summary.py

sbatch --job-name=s12_lc  run_analysis.sh learning_curve_summary.py
