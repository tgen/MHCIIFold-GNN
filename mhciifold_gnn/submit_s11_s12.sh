#!/bin/bash
#SBATCH --job-name=submit_s11_s12
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=mmulazimoglu@tgen.org
#SBATCH --ntasks=1
#SBATCH --mem=8gb
#SBATCH --time=0:20:00
#SBATCH --output=job_%x_%j.log
#SBATCH --cpus-per-task=2

# Fans S11 and S12 out across the cluster, then collects them into one log.
#
#   sbatch submit_s11_s12.sh [scores_dir] [output_data_dir] \
#                            [main_log] [report_path]
#
# This runs as a JOB, not on the login node, because the manifest has to be
# built from input_data/ under /tgen_labs and that is only mounted inside the
# container. It writes the unit manifest, submits one array task per unit,
# then queues the collect job to run after the array succeeds.
#
# Re-running it after a partial failure re-submits only the units whose cache
# file is missing, so nothing already finished is recomputed.
#
# The tables land in the collect job's log: job_collect_s11_s12_<jobid>.log

set -euo pipefail
SCRIPTS=/home/mmulazimoglu/risk_scripts/mhciifold_gnn_scripts
DATA=/tgen_labs/lahouel/github_submission_mhciifold_gnn_and_netmhciipan/MHCIIFold-GNN/mhciifold_gnn
SCORES="${1:-/home/mmulazimoglu/nb_run/scores}"
OUTDATA="${2:-${DATA}/output_data}"
# Optional: the stage-1 log. When given, a final job joins it with the
# collect log into one report.
MAIN_LOG="${3:-}"
REPORT="${4:-}"
# ONLY restricts the run to some stages: s11, s12gnn, s12nmp, or a
# comma-separated mix. Unset means all of them.
#   ONLY=s11 sbatch submit_s11_s12.sh <scores> <output_data>
ONLY="${ONLY:-}"
# S12's estimator, inherited from submit_pipeline.sh (or set by hand). Passed
# on explicitly for the same reason it was received explicitly.
GNN_LEVEL="${GNN_LEVEL:-}"
SEEDS_PER_PANEL="${SEEDS_PER_PANEL:-}"
EXPORT_ARG=""
if [ -n "${GNN_LEVEL}" ] || [ -n "${SEEDS_PER_PANEL}" ]; then
    EXPORT_ARG="--export=ALL"
    if [ -n "${GNN_LEVEL}" ]; then
        EXPORT_ARG="${EXPORT_ARG},GNN_LEVEL=${GNN_LEVEL}"
    fi
    if [ -n "${SEEDS_PER_PANEL}" ]; then
        EXPORT_ARG="${EXPORT_ARG},SEEDS_PER_PANEL=${SEEDS_PER_PANEL}"
    fi
fi
echo "S12 estimator: ${GNN_LEVEL:-metric (default)}"

date; hostname
mkdir -p "${SCORES}"

# score_unit.py resolves input_data/ next to itself, so it needs a sandbox.
SANDBOX=/home/mmulazimoglu/nb_run/manifest_${SLURM_JOB_ID}
mkdir -p "${SANDBOX}"
ln -sfn "${DATA}/input_data"  "${SANDBOX}/input_data"
ln -sfn "${OUTDATA}" "${SANDBOX}/output_data"
for f in score_unit.py lc_defs.py; do
    ln -sfn "${SCRIPTS}/${f}" "${SANDBOX}/${f}"
done

module load singularity
singularity exec --cleanenv -B /home/mmulazimoglu,/scratch,/tgen_labs \
    /tgen_labs/tomasetti/containers/python3.10.4.sif \
    python -u "${SANDBOX}/score_unit.py" manifest "${SCORES}" "${ONLY}" \
    > "${SCORES}/manifest.txt"

N=$(wc -l < "${SCORES}/manifest.txt")
echo "scores dir : ${SCORES}"
echo "units to do: ${N}${ONLY:+   (stages: ${ONLY})}"
sed -n '1,5p' "${SCORES}/manifest.txt" | sed 's/^/  /'
[ "${N}" -gt 5 ] && echo "  ..."

if [ "${N}" -eq 0 ]; then
    echo "nothing left to score; submitting the collect job only"
    sbatch ${EXPORT_ARG} "${SCRIPTS}/collect_s11_s12.sh" "${SCORES}" "${OUTDATA}"
    date
    exit 0
fi

ARRAY=$(sbatch --parsable --array=1-"${N}"%20 \
        "${SCRIPTS}/score_units_array.sh" "${SCORES}" "${OUTDATA}")
echo "array job  : ${ARRAY}  (at most 20 at once)"

COLLECT=$(sbatch --parsable --dependency=afterok:"${ARRAY}" ${EXPORT_ARG} \
          "${SCRIPTS}/collect_s11_s12.sh" "${SCORES}" "${OUTDATA}")
echo "collect job: ${COLLECT}  -> job_collect_s11_s12_${COLLECT}.log"

if [ -n "${MAIN_LOG}" ] && [ -n "${REPORT}" ]; then
    MERGE=$(sbatch --parsable --dependency=afterok:"${COLLECT}" \
            "${SCRIPTS}/merge_logs.sh" "${MAIN_LOG}" \
            "${SLURM_SUBMIT_DIR}/job_collect_s11_s12_${COLLECT}.log" "${REPORT}")
    echo "merge job  : ${MERGE}  -> ${REPORT}"
fi
date
