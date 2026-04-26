#!/usr/bin/env bash
set -euo pipefail

SLIDES_SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLIDES_OUTPUT_DIR="${SLIDES_SOURCE_DIR%/source}/output"
H2_AGG="/mnt/SHARE/cBO/runs/h2_transfer_discounted_stage10_final_v1/aggregate_summary.json"
LOG_FILE="${SLIDES_OUTPUT_DIR}/stage10_slide_autoupdate.log"

{
  echo "[$(date '+%F %T')] watcher started"
  echo "waiting for ${H2_AGG}"

  while [[ ! -f "${H2_AGG}" ]]; do
    sleep 60
  done

  echo "[$(date '+%F %T')] detected H2 aggregate"
  cd "${SLIDES_SOURCE_DIR}"
  conda run -n cbo-flow python regenerate_stage10_plots.py
  pdflatex -interaction=nonstopmode -halt-on-error \
    -output-directory "${SLIDES_OUTPUT_DIR}" \
    final_project_slides_stage10.tex
  echo "[$(date '+%F %T')] updated ${SLIDES_OUTPUT_DIR}/final_project_slides_stage10.pdf"
} >> "${LOG_FILE}" 2>&1
