#!/bin/bash
# Starts (or resumes) one long run detached, with its PID in results/runs/<run>/pid.
# Usage: results/launch.sh <run>   (run from the agent directory)
set -e
run=$1
dir=results/runs/$run
mkdir -p "$dir"
common="--checkpoint-minutes 10 --resume --log-every 20 --log-csv $dir/train.csv --save $dir/checkpoint.pt"
# main runs with a validation and a test set: main_n3_s<seed>, main_n4_s<seed>, main_n5_scratch_s<seed>, main_n5_warm_s<seed>
seed=${run##*_s}
held_out4="--held-out results/validation_targets_n4.json results/test_targets_n4.json"
held_out5="--held-out results/validation_targets_n5.json results/test_targets_n5.json"
case $run in
  main_n3_s*)         args="--n-in 3 --max-gates 15 --updates 3000 --seed $seed" ;;
  main_n4_s*)         args="--n-in 4 --max-gates 25 --curriculum --curriculum-max-k 12 $held_out4 --held-out-larger results/validation_targets_n5.json results/test_targets_n5.json --updates 1000000 --time-limit-hours 3.5 --seed $seed" ;;
  main_n5_scratch_s*) args="--n-in 5 --max-gates 40 --curriculum --curriculum-max-k 16 $held_out5 --updates 1000000 --time-limit-hours 7.0 --seed $seed" ;;
  main_n5_warm_s*)    args="--n-in 5 --max-gates 40 --curriculum --curriculum-max-k 16 $held_out5 --updates 1000000 --time-limit-hours 3.4 --seed $seed --init-from results/runs/main_n4_s$seed/checkpoint.pt" ;;
  experiments3|experiments4|experiments7|experiments8) setsid nohup .venv/bin/python -m agent.a2c.experiments --four-inputs > $dir/worker.log 2>&1 < /dev/null &
                   echo $! > $dir/pid; exit 0 ;;
  experiments5|experiments6) setsid nohup bash -c ".venv/bin/python -m agent.a2c.experiments --four-inputs; .venv/bin/python -m agent.a2c.experiments --combined" > $dir/worker.log 2>&1 < /dev/null &
                   echo $! > $dir/pid; exit 0 ;;
  experiments*)    setsid nohup .venv/bin/python -m agent.a2c.experiments > $dir/worker.log 2>&1 < /dev/null &
                   echo $! > $dir/pid; exit 0 ;;
  *) echo "unknown run $run"; exit 1 ;;
esac
setsid nohup .venv/bin/python -u -m agent.a2c.train $args $common >> $dir/train.log 2>&1 < /dev/null &
echo $! > $dir/pid
