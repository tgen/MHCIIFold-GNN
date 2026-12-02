#!/bin/bash
#SBATCH --job-name=collect_s11_s12
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=mmulazimoglu@tgen.org
#SBATCH --ntasks=1
#SBATCH --mem=60gb
#SBATCH --time=1:59:00
#SBATCH --output=job_%x_%j.log
#SBATCH --cpus-per-task=4

# Builds Tables S11 and S12 from the cached unit scores. No models are loaded,
# so this needs no GPU and runs in minutes.
#
#   $1  the scores directory the array filled

set -euo pipefail
SCRIPTS=/home/mmulazimoglu/risk_scripts/mhciifold_gnn_scripts
DATA=/tgen_labs/lahouel/github_submission_mhciifold_gnn_and_netmhciipan/MHCIIFold-GNN/mhciifold_gnn
SCORES="${1:?usage: collect_s11_s12.sh <scores_dir> [output_data_dir]}"
# Where the per-allele tables and the released-weight parquets live.
# A pipeline run started with --work-dir passes ITS output_data here, so
# S11's derived rows score against that run's parquets rather than
# whatever is sitting in the repository.
OUTDATA="${2:-${DATA}/output_data}"

date; hostname
echo "cached units: $(ls -1 "${SCORES}"/*.pkl 2>/dev/null | wc -l)"
echo "expected    : $(wc -l < "${SCORES}/manifest.txt")"

SANDBOX=/home/mmulazimoglu/nb_run/collect_${SLURM_JOB_ID}
mkdir -p "${SANDBOX}"
ln -sfn "${DATA}/input_data"  "${SANDBOX}/input_data"
ln -sfn "${OUTDATA}" "${SANDBOX}/output_data"
for f in ablation_summary.py ablation_scoring.py learning_curve_summary.py \
         nmp_scoring.py lc_defs.py score_unit.py manuscript_tables.py \
         protein_assignment.py; do
    ln -sfn "${SCRIPTS}/${f}" "${SANDBOX}/${f}"
done

module load singularity
RUN="singularity exec --cleanenv -B /home/mmulazimoglu,/scratch,/tgen_labs \
     /tgen_labs/tomasetti/containers/python3.10.4.sif python -u"

# ONLY (inherited from the submitting job) picks which tables to build.
# s11 -> the ablation table; s12gnn or s12nmp -> the learning curve; unset
# -> both. A table is still built from the full cache, so restricting the
# stage only skips work, it never changes a number.
ONLY="${ONLY:-}"
# S12's MHCIIFold-GNN estimator, inherited from the submitting job like ONLY.
# GNN_LEVEL=score makes that column average the seeds' scores before ranking,
# which is what the NetMHCIIpan column beside it already does.
#   GNN_LEVEL=score sbatch submit_s11_s12.sh ...
GNN_LEVEL="${GNN_LEVEL:-}"
SEEDS_PER_PANEL="${SEEDS_PER_PANEL:-}"
S12_ARGS=""
[ -n "${GNN_LEVEL}" ] && S12_ARGS="${S12_ARGS} --gnn-level ${GNN_LEVEL}"
[ -n "${SEEDS_PER_PANEL}" ] && S12_ARGS="${S12_ARGS} --gnn-seeds-per-panel ${SEEDS_PER_PANEL}"
case "${ONLY}" in
    ''|*s11*)     DO_S11=1 ;;
    *)            DO_S11=0 ;;
esac
case "${ONLY}" in
    ''|*s12*)     DO_S12=1 ;;
    *)            DO_S12=0 ;;
esac

if [ "${DO_S11}" = 1 ]; then
    echo; echo "=== S11 ==="
    ${RUN} "${SANDBOX}/ablation_summary.py" --scores-dir "${SCORES}"
fi

if [ "${DO_S12}" = 1 ]; then
    echo; echo "=== S12 ==="
    echo "S12 args: ${S12_ARGS:-<defaults>}"
    ${RUN} "${SANDBOX}/learning_curve_summary.py" --scores-dir "${SCORES}" ${S12_ARGS}
fi
date
