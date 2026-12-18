# Cloud run notes (working notes, for recovery)

Branch: a2c-v2-cloud (from a2c-v2). Push only there.

## Data layout (agent/results/)
- runs/<run>/checkpoint.pt, runs/<run>/train.csv, runs/<run>/train.log, runs/<run>/pid
  - main runs: main_n5_scratch, main_n4, main_n5_warm
  - experiments: runs/exp/<experiment>__<variant>__s<seed>/
- train.csv columns: update, episodes, wall_seconds, sampled_solve_rate, sampled_mean_gates,
  greedy_solve_rate, greedy_mean_gates, entropy, value_loss, policy_loss, curriculum_k
  (rates in 0..1; values averaged over the updates since the previous row; curriculum_k empty without curriculum)
- test_curve.csv: run, n_in, update, method, n_targets, solved_pct, gates_vs_karnaugh, ms_per_target
  (method in: Karnaugh, A2C greedy, A2C sampled, random search; solved_pct 0..100)
- final_results.csv: same columns as test_curve.csv (final full-test-set evaluations)
- eval/<run>_u<update>.csv per target: target, kind, method, solved, gates, ms
- experiments.csv: experiment, variant, seed, run, updates, greedy_solved_pct, greedy_gates_vs_karnaugh,
  sampled_solved_pct, sampled_gates_vs_karnaugh, first_update_full_solve, final_entropy, wall_seconds
- random_budget.csv: n_in, max_gates, n_targets, episodes_per_target, episode_solve_rate, targets_solved_pct
- timing.csv: n_in, max_gates, seconds_per_update
- test_targets_n4.json / test_targets_n5.json

## Timeline (UTC, 2026-12-17/18)
- ~21:30 session start; main runs restarted 22:35 after reviewer fix (random_circuit crash); experiments from 22:30
- main_n5_scratch: time limit 7.0 h -> ends ~05:30. main_n4: 3.5 h -> ends ~02:00, then start main_n5_warm (3.4 h -> ~05:30)
- Phase 3 (final eval, report) from ~05:30.
## Commands (from agent/)
- status: results/status.sh ; launch/resume a run: results/launch.sh <run> (experiments1/2 for workers)
- hourly eval: setsid nohup results/hourly_eval.sh 100 > results/runs/hourly_eval/log 2>&1 & (pid in results/runs/hourly_eval/pid)
- final eval: results/hourly_eval.sh 200 (writes final_results.csv)
## Decisions
- budgets: 3 in 15 (baseline), 4 in 25, 5 in 40 (random play solves <=2% / <=1% of test episodes even at 60)
- curriculum max k raised (22:47, resumed from checkpoints): 4 in -> 12 (k=8 reached after 10 min), 5 in -> 16 (scratch and warm alike)
- curriculum: k from 2; half of targets size k, half uniform 1..k; raise when >=80% of last 200 size-k episodes solved;
  20% uniform random functions only once k = max (8 for 4 in, 12 for 5 in)
- test sets: 200 targets, seed 12345, half random circuits (3..max k gates, every gate in the output cone), half uniform;
  groups of 1-2-gate functions excluded from the test set; one target per group
- partial credit uses best share of matching rows of any signal (no complement)
- experiments: log every 25 updates; "first full solve" = first log window (400 episodes) with sampled solve rate >= 99%
- main runs started before the reviewer finished (to save time); restart if reviewer finds a training bug
- 00:56-01:00 container restart killed all jobs; resumed from checkpoints (lost <5 min of training per run)
- 01:29 3-input queue (E1-E9, 49 runs) finished; E10 at 4 inputs started: n4_default, gae0.95+shaping, hidden=128, entropy=0.03 (seed 0, 8000 updates, eval on first 100 test targets)
- 02:08 main_n4 finished at update 43700 (3.5 h); final eval on 200 targets done; main_n5_warm started 02:08. 3-input final = baseline seed 0 (run name n3_baseline_s0)
- 02:55 added E10 seed 1 for n4_default and n4_gae0.95+shaping; E11 = 3-input 10000 updates, 3 seeds: long_default vs long_entropy=0.03+gae0.95+shaping (best two single changes at 3 and 4 inputs by sampled gates)
## Contradictions with other report sections (do not edit them; list in summary)
- 3.5 "Warunki zakończenia": "najwyżej kilkanaście kroków" - for 4/5 inputs the budget is 25/40 gates
- 3.6: budget 15 is for 3 inputs only; 4 and 5 inputs use 25 and 40
- 4.4 "Kształtowanie nagrody F nie jest używane" - used in experiment E4/E10/E11 (variant)
- 4.4 tab:a2c "3000 kroków (48 tys. epizodów)" - holds for 3 inputs; 4/5 inputs trained much longer with curriculum
- 4.4 "Dla każdej liczby wejść uczona jest osobna sieć" - still true, but the warm-start 5-input net is initialised from the 4-input one
- 4.4 split train/test by groups: for 4/5 inputs the test set is a fixed sample of 200 targets (not all functions)
- 05:35 main_n5_warm finished (3.4 h), 05:41 main_n5_scratch finished (7.0 h); final evals on 200 targets started
