#!/bin/bash
#SBATCH --job-name=merge_logs
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=mmulazimoglu@tgen.org
#SBATCH --ntasks=1
#SBATCH --mem=2gb
#SBATCH --time=0:05:00
#SBATCH --output=job_%x_%j.log
#SBATCH --cpus-per-task=1

# Joins the pipeline's two logs into one report, so every table of a run sits
# in a single file in the order the manuscript needs them.
#
#   merge_logs.sh <main_log> <collect_log> <report_path>
#
# Submitted by submit_s11_s12.sh with a dependency on the collect job.

set -euo pipefail
MAIN="${1:?usage: merge_logs.sh <main_log> <collect_log> <report_path>}"
COLLECT="${2:?}"
REPORT="${3:?}"

date; hostname

{
    echo "========================================================================"
    echo " MHCIIFold-GNN -- full pipeline report"
    echo " generated $(date)"
    echo "   stage 1 (scoring, main AUC table, S8/S9/S10): $(basename "${MAIN}")"
    echo "   stage 3 (S11, S12):                           $(basename "${COLLECT}")"
    echo "========================================================================"
    echo
    if [ -f "${MAIN}" ]; then cat "${MAIN}"; else echo "[missing] ${MAIN}"; fi
    echo
    echo "========================================================================"
    echo
    if [ -f "${COLLECT}" ]; then cat "${COLLECT}"; else echo "[missing] ${COLLECT}"; fi
} > "${REPORT}"

echo "report: ${REPORT}  ($(wc -l < "${REPORT}") lines)"
date
