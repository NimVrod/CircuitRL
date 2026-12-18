#!/bin/bash
# Final evaluation of one finished main run (run from the agent directory): once on the whole validation set and
# once on the whole test set. The test set is used only here, after all choices are made.
run=$1; n_in=${run:6:1}
update=$(.venv/bin/python -c "import torch; print(torch.load('results/runs/$run/checkpoint.pt', weights_only=False)['update'])")
for split in validation test; do
  if [ "$n_in" = 3 ]; then targets="--split $split"; else targets="--test-targets results/${split}_targets_n$n_in.json"; fi
  .venv/bin/python -m agent.a2c.evaluate --model results/runs/$run/checkpoint.pt $targets --quiet \
    --summary-csv results/final_${split}_results.csv --run-name $run --per-target-csv results/eval/${run}_u${update}_${split}.csv
done
