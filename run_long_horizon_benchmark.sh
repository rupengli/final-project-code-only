#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"

usage() {
  cat <<'EOF'
Usage:
  run_long_horizon_benchmark.sh --n-stages 5
  run_long_horizon_benchmark.sh --n-stages 10

Options:
  --n-stages N                 Stage count to run.
  --seeds "0 1 2 3 4"         Space-separated seed list.
  --train-realizations "1"    Space-separated training realization list.
  --test-realizations "2 3 4" Space-separated test realization list.
  --random-eval-budget N
  --cem-eval-budget N
  --cem-population N
  --pso-eval-budget N
  --pso-swarm-size N
  --ppo-total-timesteps N
  --ppo-rollout-steps N
  --threshold-npv-usd X
  --config PATH
  --h1-output-dir PATH
  --h2-output-dir PATH
  --skip-h1
  --skip-h2
  --smoke                      Run a reduced-budget verification pass.
  --python PATH                Override python entrypoint.
  --help
EOF
}

join_args() {
  local -n arr_ref=$1
  if ((${#arr_ref[@]} == 0)); then
    return 0
  fi
  printf '%s\n' "${arr_ref[@]}"
}

resolve_python_cmd() {
  if [[ -n "${PYTHON_OVERRIDE:-}" ]]; then
    PYTHON_CMD=("${PYTHON_OVERRIDE}")
    return
  fi
  if [[ "${CONDA_DEFAULT_ENV:-}" == "cbo-flow" ]]; then
    PYTHON_CMD=(python)
    return
  fi
  if command -v conda >/dev/null 2>&1; then
    PYTHON_CMD=(conda run -n cbo-flow python)
    return
  fi
  echo "Could not find a usable python entrypoint. Activate cbo-flow or pass --python." >&2
  exit 1
}

run_py() {
  "${PYTHON_CMD[@]}" "$@"
}

N_STAGES=""
SEEDS=(0 1 2 3 4)
TRAIN_REALIZATIONS=(1)
TEST_REALIZATIONS=(2 3 4)
RANDOM_EVAL_BUDGET=40
CEM_EVAL_BUDGET=40
CEM_POPULATION=4
PSO_EVAL_BUDGET=40
PSO_SWARM_SIZE=4
PPO_TOTAL_TIMESTEPS=40
PPO_ROLLOUT_STEPS=""
THRESHOLD_NPV_USD=147000
CONFIG_PATH="${REPO_ROOT}/cbo_flow/egg_config_30x30x7_discounted10.yaml"
H1_OUTPUT_DIR=""
H2_OUTPUT_DIR=""
SKIP_H1=0
SKIP_H2=0
SMOKE=0
PYTHON_OVERRIDE=""
BASELINE_REPAIR_STAGE1_SCALES=(0.95 0.9 0.85 0.8 0.75)
PPO_REPAIR_STAGE1_SCALES=(0.95 0.9 0.85 0.8 0.75)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --n-stages)
      N_STAGES="$2"
      shift 2
      ;;
    --seeds)
      read -r -a SEEDS <<<"$2"
      shift 2
      ;;
    --train-realizations)
      read -r -a TRAIN_REALIZATIONS <<<"$2"
      shift 2
      ;;
    --test-realizations)
      read -r -a TEST_REALIZATIONS <<<"$2"
      shift 2
      ;;
    --random-eval-budget)
      RANDOM_EVAL_BUDGET="$2"
      shift 2
      ;;
    --cem-eval-budget)
      CEM_EVAL_BUDGET="$2"
      shift 2
      ;;
    --cem-population)
      CEM_POPULATION="$2"
      shift 2
      ;;
    --pso-eval-budget)
      PSO_EVAL_BUDGET="$2"
      shift 2
      ;;
    --pso-swarm-size)
      PSO_SWARM_SIZE="$2"
      shift 2
      ;;
    --ppo-total-timesteps)
      PPO_TOTAL_TIMESTEPS="$2"
      shift 2
      ;;
    --ppo-rollout-steps)
      PPO_ROLLOUT_STEPS="$2"
      shift 2
      ;;
    --threshold-npv-usd)
      THRESHOLD_NPV_USD="$2"
      shift 2
      ;;
    --config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    --h1-output-dir)
      H1_OUTPUT_DIR="$2"
      shift 2
      ;;
    --h2-output-dir)
      H2_OUTPUT_DIR="$2"
      shift 2
      ;;
    --skip-h1)
      SKIP_H1=1
      shift
      ;;
    --skip-h2)
      SKIP_H2=1
      shift
      ;;
    --smoke)
      SMOKE=1
      shift
      ;;
    --python)
      PYTHON_OVERRIDE="$2"
      shift 2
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

if [[ -z "${N_STAGES}" ]]; then
  echo "--n-stages is required" >&2
  usage
  exit 1
fi

if [[ -z "${PPO_ROLLOUT_STEPS}" ]]; then
  PPO_ROLLOUT_STEPS="${N_STAGES}"
fi

if [[ "${N_STAGES}" -ge 10 ]]; then
  BASELINE_REPAIR_STAGE1_SCALES=(0.95 0.9 0.85 0.8 0.75 0.7 0.65 0.6 0.58 0.57 0.56 0.55)
  PPO_REPAIR_STAGE1_SCALES=(0.95 0.9 0.85 0.8 0.75 0.7 0.65 0.6 0.58 0.57 0.56 0.55)
fi

if [[ "${SMOKE}" -eq 1 ]]; then
  SEEDS=(0)
  TEST_REALIZATIONS=(2)
  RANDOM_EVAL_BUDGET=4
  CEM_EVAL_BUDGET=4
  CEM_POPULATION=4
  PSO_EVAL_BUDGET=4
  PSO_SWARM_SIZE=4
  PPO_TOTAL_TIMESTEPS=$(( N_STAGES < 8 ? 8 : N_STAGES ))
  PPO_ROLLOUT_STEPS="${N_STAGES}"
fi

if [[ -z "${H1_OUTPUT_DIR}" ]]; then
  case "${N_STAGES}" in
    5) H1_OUTPUT_DIR="${REPO_ROOT}/runs/h1_suite_discounted_stage5_final_v2" ;;
    10) H1_OUTPUT_DIR="${REPO_ROOT}/runs/h1_suite_discounted_stage10_final_v1" ;;
    *) H1_OUTPUT_DIR="${REPO_ROOT}/runs/h1_suite_discounted_stage${N_STAGES}_final_v1" ;;
  esac
fi

if [[ -z "${H2_OUTPUT_DIR}" ]]; then
  case "${N_STAGES}" in
    5) H2_OUTPUT_DIR="${REPO_ROOT}/runs/h2_transfer_discounted_stage5_final_v2" ;;
    10) H2_OUTPUT_DIR="${REPO_ROOT}/runs/h2_transfer_discounted_stage10_final_v1" ;;
    *) H2_OUTPUT_DIR="${REPO_ROOT}/runs/h2_transfer_discounted_stage${N_STAGES}_final_v1" ;;
  esac
fi

resolve_python_cmd

echo "Using python entrypoint: ${PYTHON_CMD[*]}"
echo "n_stages=${N_STAGES}"
echo "seeds=$(join_args SEEDS | tr '\n' ' ')"
echo "train_realizations=$(join_args TRAIN_REALIZATIONS | tr '\n' ' ')"
echo "test_realizations=$(join_args TEST_REALIZATIONS | tr '\n' ' ')"
echo "H1 output: ${H1_OUTPUT_DIR}"
echo "H2 output: ${H2_OUTPUT_DIR}"

cd "${REPO_ROOT}"

if [[ "${SKIP_H1}" -eq 0 ]]; then
  H1_CMD=(
    "${REPO_ROOT}/cbo_flow/run_h1_suite.py"
    --config "${CONFIG_PATH}"
    --n-stages "${N_STAGES}"
    --objective-metric discounted_npv_usd
    --output-dir "${H1_OUTPUT_DIR}"
    --random-eval-budget "${RANDOM_EVAL_BUDGET}"
    --cem-eval-budget "${CEM_EVAL_BUDGET}"
    --cem-population "${CEM_POPULATION}"
    --pso-eval-budget "${PSO_EVAL_BUDGET}"
    --pso-swarm-size "${PSO_SWARM_SIZE}"
    --ppo-total-timesteps "${PPO_TOTAL_TIMESTEPS}"
    --ppo-rollout-steps "${PPO_ROLLOUT_STEPS}"
    --ppo-batch-size "${PPO_ROLLOUT_STEPS}"
    --threshold-npv-usd "${THRESHOLD_NPV_USD}"
    --baseline-max-concurrent-evals 4
    --baseline-delivery-repair-early-wc
    --baseline-repair-stage1-scales "${BASELINE_REPAIR_STAGE1_SCALES[@]}"
    --baseline-delivery-repair-top-k 3
    --ppo-eval-repair-early-wc
    --ppo-repair-stage1-scales "${PPO_REPAIR_STAGE1_SCALES[@]}"
    --seeds
    "${SEEDS[@]}"
  )
  echo "[run] ${PYTHON_CMD[*]} ${H1_CMD[*]}"
  run_py "${H1_CMD[@]}"
fi

H1_AGG="${H1_OUTPUT_DIR}/aggregate_summary.json"
if [[ "${SKIP_H1}" -eq 0 && ! -f "${H1_AGG}" ]]; then
  echo "Expected H1 aggregate missing: ${H1_AGG}" >&2
  exit 1
fi

if [[ "${SKIP_H2}" -eq 0 ]]; then
  H2_CMD=(
    "${REPO_ROOT}/cbo_flow/run_h2_transfer.py"
    --config "${CONFIG_PATH}"
    --n-stages "${N_STAGES}"
    --objective-metric discounted_npv_usd
    --output-dir "${H2_OUTPUT_DIR}"
    --reuse-ppo-dir "${H1_OUTPUT_DIR}/ppo"
    --threshold-npv-usd "${THRESHOLD_NPV_USD}"
    --random-eval-budget "${RANDOM_EVAL_BUDGET}"
    --cem-eval-budget "${CEM_EVAL_BUDGET}"
    --cem-population "${CEM_POPULATION}"
    --pso-eval-budget "${PSO_EVAL_BUDGET}"
    --pso-swarm-size "${PSO_SWARM_SIZE}"
    --baseline-max-concurrent-evals 4
    --baseline-delivery-repair-early-wc
    --baseline-repair-stage1-scales "${BASELINE_REPAIR_STAGE1_SCALES[@]}"
    --baseline-delivery-repair-top-k 3
    --ppo-eval-repair-early-wc
    --ppo-repair-stage1-scales "${PPO_REPAIR_STAGE1_SCALES[@]}"
    --seeds
    "${SEEDS[@]}"
    --train-realizations
    "${TRAIN_REALIZATIONS[@]}"
    --test-realizations
    "${TEST_REALIZATIONS[@]}"
  )
  echo "[run] ${PYTHON_CMD[*]} ${H2_CMD[*]}"
  run_py "${H2_CMD[@]}"
fi

H2_AGG="${H2_OUTPUT_DIR}/aggregate_summary.json"
if [[ "${SKIP_H2}" -eq 0 && ! -f "${H2_AGG}" ]]; then
  echo "Expected H2 aggregate missing: ${H2_AGG}" >&2
  exit 1
fi

echo "H1 aggregate: ${H1_AGG}"
echo "H2 aggregate: ${H2_AGG}"
