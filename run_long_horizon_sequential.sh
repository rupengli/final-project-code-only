#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"
LAUNCHER="${REPO_ROOT}/run_long_horizon_benchmark.sh"

usage() {
  cat <<'EOF'
Usage:
  run_long_horizon_sequential.sh

This runs the full long-horizon benchmark sequentially:
  1. n_stages = 5
  2. n_stages = 10

Optional flags:
  --smoke-first   Run 5-stage and 10-stage smoke checks before the full runs
  --help
EOF
}

SMOKE_FIRST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke-first)
      SMOKE_FIRST=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ ! -x "${LAUNCHER}" ]]; then
  chmod +x "${LAUNCHER}"
fi

timestamp() {
  date +"%Y-%m-%d %H:%M:%S"
}

run_stage() {
  local n_stages="$1"
  shift
  echo "[$(timestamp)] Starting n_stages=${n_stages} $*"
  "${LAUNCHER}" --n-stages "${n_stages}" "$@"
  echo "[$(timestamp)] Finished n_stages=${n_stages} $*"
}

cd "${REPO_ROOT}"

echo "[$(timestamp)] Sequential long-horizon run started"

if [[ "${SMOKE_FIRST}" -eq 1 ]]; then
  run_stage 5 --smoke
  run_stage 10 --smoke
fi

run_stage 5
run_stage 10

echo "[$(timestamp)] Sequential long-horizon run completed"
