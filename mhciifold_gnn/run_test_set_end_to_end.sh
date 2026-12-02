#!/bin/bash
#SBATCH --job-name=test_end_to_end
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=mmulazimoglu@tgen.org
#SBATCH --ntasks=1
#SBATCH --mem=120gb
#SBATCH --time=11:59:00
#SBATCH --output=job_%x_%j.log
#SBATCH --cpus-per-task=8
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1

# Scores the test set with both models, evaluates, then runs every downstream
# analysis and prints every table: mean AUC with 95% CI for DRB1, non-DRB1 and
# all alleles, S8 (protein-level bootstrap), S9 (pairwise permutation),
# S10 (unexpected peptide orientation), S11 (ablation) and S12 (learning
# curve). Writes no files.
#
#   sbatch run_test_set_end_to_end.sh
#   sbatch run_test_set_end_to_end.sh --non-drb1          # non-DRB1 only
#   sbatch run_test_set_end_to_end.sh --skip-analyses     # scoring + AUC only
#   sbatch run_test_set_end_to_end.sh --keep-temp         # leave the sandbox behind
#   sbatch run_test_set_end_to_end.sh --ensemble          # average several model pairs
#
# --ensemble replaces the single packaged model pair with the MEAN over several
# pairs: the packaged one plus every usable learning-curve seed of
# --ensemble-panel (default 34, which is the 108,967-peptide / 34-HLA row of
# Table S12). Panel 34 ships five seeds and four of them trained, so the
# default ensemble is five pairs, ten checkpoints. The summary, S8, S9 and S10
# all then report the averaged score; S11 and S12 are deliberately untouched --
# the ablation compares model VARIANTS, so averaging seeds into it would mix
# the two axes, and S12 is per-seed by definition. Adds roughly the cost of one
# more scoring pass, since the graphs are built once and shared by every member.
#
# The scoring is the slow part, and S11/S12 now score from saved weights rather
# than reading precomputed files: S11 loads 2 checkpoints per ablation variant
# and S12 loads ~50 GNN checkpoints plus ~156 NetMHCIIpan ones, so the run is
# hours rather than minutes. It uses a GPU when one is there and falls back to
# CPU otherwise -- drop the last two SBATCH lines to force CPU, and raise
# --time if you do.
#
# --skip-analyses stops after scoring and the AUC tables, which is the quick
# way to check the pipeline end to end without paying for S11 and S12.

REPO=/home/mmulazimoglu/risk_scripts/mhciifold_gnn_scripts
DATA=/tgen_labs/lahouel/github_submission_mhciifold_gnn_and_netmhciipan/MHCIIFold-GNN/mhciifold_gnn
SANDBOX=/home/mmulazimoglu/nb_run/job_${SLURM_JOB_ID}

date
hostname

# Same layout as run_analysis.sh: the scripts resolve input_data/ and
# output_data/ next to themselves, so they are linked in beside a copy.
mkdir -p $SANDBOX
ln -sfn $DATA/input_data   $SANDBOX/input_data
ln -sfn $DATA/output_data  $SANDBOX/output_data
# lc_defs.py is imported by learning_curve_summary.py and by
# ensemble_scoring.py, so S12 and the ensemble step cannot start without it.
for f in run_test_set_end_to_end.py test_mhciifold_gnn.py evaluate_on_test_set.py \
         protein_assignment.py manuscript_tables.py \
         bootstrap_wilcoxon_from_csv.py orientation_threshold_analysis.py \
         ablation_summary.py ablation_scoring.py \
         learning_curve_summary.py nmp_scoring.py \
         lc_defs.py ensemble_scoring.py; do
    ln -sfn $REPO/$f $SANDBOX/$f
done

module load singularity

singularity exec --nv --cleanenv -B /home/mmulazimoglu,/scratch,/tgen_labs \
    /tgen_labs/tomasetti/containers/python3.10.4.sif \
    python -u $SANDBOX/run_test_set_end_to_end.py "$@"

date
