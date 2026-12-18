#!/bin/bash
# One short status line per run (run from the agent directory).
for dir in results/runs/main_* results/runs/n5_cont_* results/runs/experiments* results/runs/hourly_eval; do
  [ -f $dir/pid ] || continue
  pid=$(cat $dir/pid); alive=dead; kill -0 $pid 2>/dev/null && alive=up
  last=$(tail -n 1 $dir/train.csv 2>/dev/null | cut -d, -f1,4,6,8,11)
  echo "$(basename $dir) $alive ${last}"
done
tail -q -n 1 results/runs/experiments*/worker.log 2>/dev/null
[ -f results/experiments.csv ] && echo "experiments done: $(($(wc -l < results/experiments.csv) - 1))"
