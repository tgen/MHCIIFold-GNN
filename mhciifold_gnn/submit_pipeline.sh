#!/bin/bash
#SBATCH --job-name=submit_pipeline
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=mmulazimoglu@tgen.org
#SBATCH --ntasks=1
#SBATCH --mem=4gb
#SBATCH --time=0:10:00
#SBATCH --output=job_%x_%j.log
#SBATCH --cpus-per-task=1

# The whole pipeline, with the two slow steps farmed out across the cluster.
#
#   sbatch submit_pipeline.sh [run_name] [extra args for stage 1 ...]
#
# Anything after the run name is passed through to run_test_set_end_to_end.sh,
# which is how --ensemble reaches stage 1:
#
#   sbatch submit_pipeline.sh myrun --ensemble
#
# Stages 2 and 3 need no flag: S11 and S12 are unaffected by the ensemble.
#
# Three chained stages, each starting only if the previous one succeeded:
#
#   1  run_test_set_end_to_end.sh --work-dir W --skip-s11-s12
#      scores both models, evaluates, runs S8/S9/S10. One GPU, ~1h.
#      Its parquets stay in W/output_data instead of a temp dir.
#
#   2  score_units_array.sh      63 array tasks, <=20 at once
#      one ablation variant / learning-curve run / NetMHCIIpan panel each,
#      every one reading W/output_data so S11's derived rows score against
#      THIS run's parquets, not whatever the repository happens to hold.
#
#   3  collect_s11_s12.sh        no GPU, minutes
#      builds Tables S11 and S12 from the cached scores.
#
#   4  merge_logs.sh            joins stage 1's and stage 3's logs into
#      pipeline_report_<run>.log, so every table of the run is in one file.
#
# The work dir is CLEARED at the start of every run, so no parquet, score
# cache or table is ever carried over from a previous one. Resuming a partly
# failed array is done by re-submitting submit_s11_s12.sh directly, which
# keeps the cache; submit_pipeline.sh always starts clean.

set -euo pipefail
SCRIPTS=/home/mmulazimoglu/risk_scripts/mhciifold_gnn_scripts
RUN="${1:-run_${SLURM_JOB_ID}}"
# Everything after the run name goes to stage 1 (e.g. --ensemble).
shift || true
STAGE1_ARGS=("$@")

# S12 does NOT run in stage 1 -- stage 1 is submitted with --skip-s11-s12, and
# the learning curve is built by the collect job in stage 3. So an S12 flag
# given here has to be lifted out and handed to stage 2/3 through the
# environment, the same way ONLY is. Forwarding it to stage 1 as well is
# harmless and keeps a standalone stage-1 run working.
S12_LEVEL=""
S12_SPP=""
_i=0
while [ ${_i} -lt ${#STAGE1_ARGS[@]} ]; do
    case "${STAGE1_ARGS[${_i}]}" in
        --s12-level)
            S12_LEVEL="${STAGE1_ARGS[$((_i+1))]:-}"; _i=$((_i+2)) ;;
        --s12-seeds-per-panel)
            S12_SPP="${STAGE1_ARGS[$((_i+1))]:-}";   _i=$((_i+2)) ;;
        *)  _i=$((_i+1)) ;;
    esac
done
if [ -n "${S12_LEVEL}" ]; then
    export GNN_LEVEL="${S12_LEVEL}"
fi
if [ -n "${S12_SPP}" ]; then
    export SEEDS_PER_PANEL="${S12_SPP}"
fi
WORK=/home/mmulazimoglu/nb_run/${RUN}
SCORES=${WORK}/scores

date; hostname
LOGDIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
REPORT="${LOGDIR}/pipeline_report_${RUN}.log"

# Every pipeline run starts from an empty work dir. Scores, parquets and the
# unit cache are all keyed by name, not by content, so a leftover file from an
# earlier run would be silently reused and the run would not be independent.
# Guarded so a typo in the run name cannot delete anything outside nb_run.
case "${WORK}" in
    /home/mmulazimoglu/nb_run/*) ;;
    *) echo "refusing to clear ${WORK}: not under /home/mmulazimoglu/nb_run"; exit 1 ;;
esac
if [ -d "${WORK}" ] && [ -n "$(ls -A "${WORK}" 2>/dev/null)" ]; then
    echo "clearing previous contents of ${WORK}"
    rm -rf "${WORK:?}"/*
fi
mkdir -p "${WORK}" "${SCORES}"

echo "run name : ${RUN}"
echo "work dir : ${WORK}  (cleared)"
echo "report   : ${REPORT}"

MAIN=$(sbatch --parsable "${SCRIPTS}/run_test_set_end_to_end.sh" \
       --work-dir "${WORK}" --skip-s11-s12 "${STAGE1_ARGS[@]}")
[ ${#STAGE1_ARGS[@]} -gt 0 ] && echo "stage 1 args: ${STAGE1_ARGS[*]}"
echo "S12 estimator: ${GNN_LEVEL:-metric (default)}${SEEDS_PER_PANEL:+, ${SEEDS_PER_PANEL} seed(s)/panel}"
echo "stage 1  : ${MAIN}  -> job_test_end_to_end_${MAIN}.log  (scoring, S8/S9/S10)"

# Stage 2 cannot build its manifest until stage 1 exists, and must not run
# before stage 1 has written its parquets -- hence afterok, not afterany.
# Named explicitly rather than left to sbatch's default --export=ALL: a site
# that sets SBATCH_EXPORT=NONE would otherwise drop GNN_LEVEL silently and S12
# would quietly fall back to the metric-level estimator.
EXPORT_ARG=""
if [ -n "${GNN_LEVEL:-}" ] || [ -n "${SEEDS_PER_PANEL:-}" ]; then
    EXPORT_ARG="--export=ALL"
    if [ -n "${GNN_LEVEL:-}" ]; then
        EXPORT_ARG="${EXPORT_ARG},GNN_LEVEL=${GNN_LEVEL}"
    fi
    if [ -n "${SEEDS_PER_PANEL:-}" ]; then
        EXPORT_ARG="${EXPORT_ARG},SEEDS_PER_PANEL=${SEEDS_PER_PANEL}"
    fi
    echo "stage 2/3 env: ${EXPORT_ARG}"
fi

FAN=$(sbatch --parsable --dependency=afterok:"${MAIN}" ${EXPORT_ARG} \
      "${SCRIPTS}/submit_s11_s12.sh" "${SCORES}" "${WORK}/output_data" \
      "${LOGDIR}/job_test_end_to_end_${MAIN}.log" "${REPORT}")
echo "stage 2  : ${FAN}  -> submits the array, the collect job and the merge"
echo
echo "watch : squeue -u \$USER"
echo "report: ${REPORT}   (every table of this run, in one file)"
date
