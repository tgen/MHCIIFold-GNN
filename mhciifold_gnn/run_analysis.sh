#!/bin/bash
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=mmulazimoglu@tgen.org
#SBATCH --ntasks=1
#SBATCH --mem=50gb
#SBATCH --time=7:59:00
#SBATCH --output=job_%x_%j.log
#SBATCH --cpus-per-task=2

# Same setup as CELL 1 of the notebook: a folder with links to the real
# input_data / output_data, so the script finds its data next to itself.

REPO=/home/mmulazimoglu/risk_scripts/mhciifold_gnn_scripts
DATA=/tgen_labs/lahouel/github_submission_mhciifold_gnn_and_netmhciipan/MHCIIFold-GNN/mhciifold_gnn
SANDBOX=/home/mmulazimoglu/nb_run/job_${SLURM_JOB_ID}

SCRIPT=$1
shift

mkdir -p $SANDBOX
ln -sfn $DATA/input_data               $SANDBOX/input_data
ln -sfn $DATA/output_data              $SANDBOX/output_data
# The shared modules the analysis scripts import. Linking them all is
# harmless and saves a per-script list: ensemble_scoring.py needs
# ablation_scoring.py and lc_defs.py, learning_curve_summary.py needs
# lc_defs.py and nmp_scoring.py, and so on.
for f in protein_assignment.py manuscript_tables.py ablation_scoring.py \
         nmp_scoring.py lc_defs.py ensemble_scoring.py score_unit.py; do
    ln -sfn $REPO/$f $SANDBOX/$f
done
ln -sfn $REPO/$SCRIPT                  $SANDBOX/$SCRIPT

module load singularity

singularity exec --cleanenv -B /home/mmulazimoglu,/scratch,/tgen_labs \
    /tgen_labs/tomasetti/containers/python3.10.4.sif \
    python -u $SANDBOX/$SCRIPT "$@"
