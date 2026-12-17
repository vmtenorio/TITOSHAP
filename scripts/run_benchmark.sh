#!/usr/bin/env bash
# Main benchmark, serial and CPU-only. Requires data/ (see README.md, "Data").
# Usage: bash scripts/run_benchmark.sh [N_EXPLAIN]
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=3
export DELETION_OPS="${DELETION_OPS:-mean,ffill,road}"
[ -n "${1:-}" ] && export N_EXPLAIN="$1"
mkdir -p logs

python3 tests/test_solvers.py && python3 tests/test_smo.py || { echo "solver tests failed"; exit 1; }

python3 experiments/exp_synth_tito.py
for ds in hapt sepsis mimic_os; do DS=$ds python3 experiments/exp_real_tito.py; done

# analyses and controls that consume the saved outputs
python3 analysis/analyze_paired.py
python3 analysis/analyze_tost.py
for ds in hapt sepsis mimic_os; do DS=$ds python3 experiments/exp_colwise_control.py; done
python3 analysis/analyze_colwise_control.py

# secondary experiments
python3 experiments/exp_ablations_tito.py
DS=synth python3 experiments/exp_stability_tito.py
