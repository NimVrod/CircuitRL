#!/bin/bash
# Final evaluation of one finished main run on the whole test set (run from the agent directory).
run=$1; n_in=${run:6:1}
update=$(.venv/bin/python -c "import torch; print(torch.load('results/runs/$run/checkpoint.pt', weights_only=False)['update'])")
.venv/bin/python -m agent.a2c.evaluate --model results/runs/$run/checkpoint.pt --test-targets results/test_targets_n$n_in.json \
  --quiet --summary-csv results/final_results.csv --run-name $run --per-target-csv results/eval/${run}_u${update}_final.csv
