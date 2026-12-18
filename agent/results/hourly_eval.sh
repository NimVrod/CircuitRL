#!/bin/bash
# Evaluates the latest checkpoint of each main run on its test set (first N targets), then redraws the charts.
# Usage: results/hourly_eval.sh [N]   (run from the agent directory; N = 100 by default, 200 for the final one)
count=${1:-100}
summary=results/test_curve.csv; [ "$count" -ge 200 ] && summary=results/final_results.csv
for run in main_n4 main_n5_scratch main_n5_warm; do
  checkpoint=results/runs/$run/checkpoint.pt
  [ -f $checkpoint ] || continue
  n_in=${run:6:1}
  cp $checkpoint /tmp/eval_$run.pt  # the run may overwrite its checkpoint meanwhile
  update=$(.venv/bin/python -c "import torch; print(torch.load('/tmp/eval_$run.pt', weights_only=False)['update'])")
  if grep -q "^$run,$n_in,$update," $summary 2>/dev/null; then continue; fi
  .venv/bin/python -m agent.a2c.evaluate --model /tmp/eval_$run.pt --test-targets results/test_targets_n$n_in.json \
    --max-test-targets $count --quiet --summary-csv $summary --run-name $run \
    --per-target-csv results/eval/${run}_u$update.csv | tail -6
done
.venv/bin/python -m agent.a2c.plots > /dev/null 2>&1
