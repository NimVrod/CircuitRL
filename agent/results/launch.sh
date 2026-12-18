#!/bin/bash
# Starts (or resumes) one long run detached, with its PID in results/runs/<run>/pid.
# Usage: results/launch.sh <run>   (run from the agent directory)
set -e
run=$1
dir=results/runs/$run
mkdir -p "$dir"
common="--checkpoint-minutes 10 --resume --log-every 20 --log-csv $dir/train.csv --save $dir/checkpoint.pt --updates 1000000"
case $run in
  main_n5_scratch) args="--n-in 5 --max-gates 40 --curriculum --test-targets results/test_targets_n5.json --curriculum-max-k 16 --time-limit-hours 7.0" ;;
  main_n4)         args="--n-in 4 --max-gates 25 --curriculum --test-targets results/test_targets_n4.json --curriculum-max-k 12 --time-limit-hours 3.5" ;;
  main_n5_warm)    args="--n-in 5 --max-gates 40 --curriculum --test-targets results/test_targets_n5.json --curriculum-max-k 16 --time-limit-hours 3.4 --init-from results/runs/main_n4/checkpoint.pt" ;;
  n5_cont_default)      args="--n-in 5 --max-gates 40 --curriculum --test-targets results/test_targets_n5.json --curriculum-min-k 12 --curriculum-max-k 16 --time-limit-hours 2.0 --init-from results/runs/main_n5_scratch/checkpoint.pt" ;;
  n5_cont_gae_shaping)  args="--n-in 5 --max-gates 40 --curriculum --test-targets results/test_targets_n5.json --curriculum-min-k 12 --curriculum-max-k 16 --time-limit-hours 2.0 --init-from results/runs/main_n5_scratch/checkpoint.pt --advantage gae --gae-lambda 0.95 --shaping" ;;
  n5_cont_gae_shaping_uniform) args="--n-in 5 --max-gates 40 --curriculum --test-targets results/test_targets_n5.json --curriculum-min-k 12 --curriculum-max-k 16 --curriculum-uniform-from-k 12 --time-limit-hours 2.0 --init-from results/runs/main_n5_scratch/checkpoint.pt --advantage gae --gae-lambda 0.95 --shaping" ;;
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
