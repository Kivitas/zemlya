#!/bin/bash
# Sequential model-side ablations on task linear (each ~11-13 min). Usage: bash benchmarks/ablate_models.sh
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2
run() { # id json [task] [extra args]
  id=$1; ov=$2; task=${3:-linear}; shift 3
  python -m benchmarks.run_experiment --name "abl_$id" --task "$task" --overrides "$ov" "$@" > /tmp/abl_$id.out 2>&1
  python -m benchmarks.compare docs/results/baseline_$task.json docs/results/abl_$id.json > /tmp/abl_$id.cmp 2>&1
}
run twohot '{"critic_dist":"twohot"}' linear
run predictor '{"decision_latent":"predictor"}' linear
run branch03 '{"decision_latent":"branch","decision_grad_scale":0.3}' linear
run imag05 '{"imagination_weight":0.5,"imagination_start_step":300}' linear
