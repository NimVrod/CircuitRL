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
