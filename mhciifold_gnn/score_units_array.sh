#!/bin/bash
#SBATCH --job-name=score_units
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=mmulazimoglu@tgen.org
#SBATCH --ntasks=1
#SBATCH --mem=50gb
#SBATCH --time=3:59:00
#SBATCH --output=job_%x_%A_%a.log
#SBATCH --cpus-per-task=4
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1

# One array task = one unit of S11 or S12, scored and cached.
# Submitted by submit_s11_s12.sh; not usually run by hand.
#
#   $1  the scores directory (holds manifest.txt and the unit pickles)

set -euo pipefail
SCRIPTS=/home/mmulazimoglu/risk_scripts/mhciifold_gnn_scripts
DATA=/tgen_labs/lahouel/github_submission_mhciifold_gnn_and_netmhciipan/MHCIIFold-GNN/mhciifold_gnn
SCORES="${1:?usage: score_units_array.sh <scores_dir> [output_data_dir]}"
# Where the per-allele tables and the released-weight parquets live.
# A pipeline run started with --work-dir passes ITS output_data here, so
# S11's derived rows score against that run's parquets rather than
# whatever is sitting in the repository.
OUTDATA="${2:-${DATA}/output_data}"

UNIT=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${SCORES}/manifest.txt")
if [ -z "${UNIT}" ]; then
    echo "no unit at line ${SLURM_ARRAY_TASK_ID}"; exit 0
fi

date; hostname
echo "unit: ${UNIT}"

# The scripts resolve input_data/ and output_data/ next to themselves.
SANDBOX=/home/mmulazimoglu/nb_run/units_${SLURM_ARRAY_JOB_ID}
mkdir -p "${SANDBOX}"
ln -sfn "${DATA}/input_data"  "${SANDBOX}/input_data"
ln -sfn "${OUTDATA}" "${SANDBOX}/output_data"
for f in score_unit.py lc_defs.py ablation_scoring.py nmp_scoring.py \
         protein_assignment.py; do
    ln -sfn "${SCRIPTS}/${f}" "${SANDBOX}/${f}"
done

module load singularity
singularity exec --nv --cleanenv -B /home/mmulazimoglu,/scratch,/tgen_labs \
    /tgen_labs/tomasetti/containers/python3.10.4.sif \
    python -u "${SANDBOX}/score_unit.py" ${UNIT} "${SCORES}"
date
