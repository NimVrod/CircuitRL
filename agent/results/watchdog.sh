#!/bin/bash
# One monitoring step (run from the agent directory): restarts dead runs from their checkpoints, starts the
# warm-start run once the 4-input run has finished, then prints the status.
finished() { tail -n 1 results/runs/$1/$2 2>/dev/null | grep -q "$3"; }
alive() { [ -f results/runs/$1/pid ] && kill -0 $(cat results/runs/$1/pid) 2>/dev/null; }
for run in main_n5_scratch main_n4 main_n5_warm n5_cont_default n5_cont_gae_shaping n5_cont_gae_shaping_uniform; do
  [ -d results/runs/$run ] || continue
  if ! alive $run && ! finished $run train.log "saved model"; then echo "restarting $run"; results/launch.sh $run; fi
done
if finished main_n4 train.log "saved model" && [ ! -d results/runs/main_n5_warm ]; then
  echo "starting main_n5_warm"; results/launch.sh main_n5_warm
fi
for worker in experiments1 experiments2 experiments3 experiments4 experiments5 experiments6 experiments7 experiments8; do
  [ -d results/runs/$worker ] || continue
  if ! alive $worker && ! finished $worker worker.log "queue empty"; then echo "restarting $worker"; results/launch.sh $worker; fi
done
results/status.sh
# once a 3-input worker has emptied its queue, its core goes to the 4-input queue
for pair in "experiments1 experiments3" "experiments2 experiments4" "experiments3 experiments5" "experiments4 experiments6" "experiments5 experiments7" "experiments6 experiments8"; do
  set -- $pair
  if finished $1 worker.log "queue empty" && [ ! -d results/runs/$2 ]; then echo "starting $2"; results/launch.sh $2; fi
done
