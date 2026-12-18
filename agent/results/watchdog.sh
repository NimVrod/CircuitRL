#!/bin/bash
# One monitoring step (run from the agent directory): restarts dead runs from their checkpoints, starts each
# warm-start run once the 4-input run of the same seed has finished, then prints the status.
finished() { tail -n 1 results/runs/$1/$2 2>/dev/null | grep -q "$3"; }
alive() { [ -f results/runs/$1/pid ] && kill -0 $(cat results/runs/$1/pid) 2>/dev/null; }
for run in main_n3_s0 main_n3_s1 main_n3_s2 main_n4_s0 main_n4_s1 main_n5_scratch_s0 main_n5_scratch_s1 main_n5_warm_s0 main_n5_warm_s1; do
  [ -d results/runs/$run ] || continue
  if ! alive $run && ! finished $run train.log "saved model"; then echo "restarting $run"; results/launch.sh $run; fi
done
for seed in 0 1; do
  if finished main_n4_s$seed train.log "saved model" && [ ! -d results/runs/main_n5_warm_s$seed ]; then
    echo "starting main_n5_warm_s$seed"; results/launch.sh main_n5_warm_s$seed
  fi
done
results/status.sh
