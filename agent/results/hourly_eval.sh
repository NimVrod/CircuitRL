#!/bin/bash
# Evaluates the latest checkpoint of each long main run on its validation set (first N targets), then redraws the charts.
# Usage: results/hourly_eval.sh [N]   (run from the agent directory; N = 100 by default)
count=${1:-100}
summary=results/validation_curve.csv
for run in main_n4_s0 main_n4_s1 main_n5_scratch_s0 main_n5_scratch_s1 main_n5_warm_s0 main_n5_warm_s1; do
  checkpoint=results/runs/$run/checkpoint.pt
  [ -f $checkpoint ] || continue
  n_in=${run:6:1}
  cp $checkpoint /tmp/eval_$run.pt  # the run may overwrite its checkpoint meanwhile
  update=$(.venv/bin/python -c "import torch; print(torch.load('/tmp/eval_$run.pt', weights_only=False)['update'])")
  if grep -q "^$run,$n_in,$update," $summary 2>/dev/null; then continue; fi
  .venv/bin/python -m agent.a2c.evaluate --model /tmp/eval_$run.pt --test-targets results/validation_targets_n$n_in.json \
    --max-test-targets $count --quiet --summary-csv $summary --run-name $run \
    --per-target-csv results/eval/${run}_u${update}_validation.csv | tail -6
done
.venv/bin/python -m agent.a2c.plots > /dev/null 2>&1
