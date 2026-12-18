# Cloud summary: validation/test runs (branch a2c-validation)

- CPUs: 4 (nproc). All 7 runs were started on them at 12:37 UTC, 2026-12-18.
- Restarts: none (no container restart, no run crashed, no code changes).
- Change of plan: at 12:56 UTC the user asked to skip the 5-input runs for now. main_n5_scratch_s0/s1 were stopped
  at update 520 (about 25 min of training); their checkpoints are in results/runs/ and can be resumed with
  results/launch.sh. main_n5_warm_s0/s1 were not started. From then on only the 4-input runs were monitored
  (watchdog.sh was not used any more, since it would restart the 5-input runs). The hourly validation evaluation
  also evaluated the stopped 5-input checkpoints once (results/validation_curve.csv).
- Only the 3- and 4-input runs were evaluated on the validation and test sets (results/final_validation_results.csv,
  results/final_test_results.csv, results/eval/). Final models: results/models/<run>.pt.

## Runs

| run | updates | final curriculum k | training time |
|---|---|---|---|
| main_n3_s0 | 3000 | none (no curriculum) | 797 s (0.22 h) |
| main_n3_s1 | 3000 | none (no curriculum) | 807 s (0.22 h) |
| main_n3_s2 | 3000 | none (no curriculum) | 811 s (0.23 h) |
| main_n4_s0 | 34314 | 12
 | 12600 s (3.50 h) |
| main_n4_s1 | 35140 | 12
 | 12600 s (3.50 h) |

## Results

### 3 inputs

Validation set (36 targets):

| method | run | solved % | gates vs Karnaugh | ms per target |
|---|---|---|---|---|
| Karnaugh | main_n3_s0 | 100.0 | +0.00 | 0.1 |
| Karnaugh | main_n3_s1 | 100.0 | +0.00 | 0.1 |
| Karnaugh | main_n3_s2 | 100.0 | +0.00 | 0.1 |
| Karnaugh | **mean** | 100.0 | +0.00 | 0.1 |
| A2C greedy | main_n3_s0 | 100.0 | -3.75 | 2.6 |
| A2C greedy | main_n3_s1 | 100.0 | -3.61 | 3.2 |
| A2C greedy | main_n3_s2 | 100.0 | -3.42 | 3.3 |
| A2C greedy | **mean** | 100.0 | -3.59 | 3.0 |
| A2C sampled | main_n3_s0 | 100.0 | -3.75 | 22.1 |
| A2C sampled | main_n3_s1 | 100.0 | -3.75 | 33.1 |
| A2C sampled | main_n3_s2 | 100.0 | -3.72 | 34.6 |
| A2C sampled | **mean** | 100.0 | -3.74 | 30.0 |
| random search | main_n3_s0 | 100.0 | -2.92 | 22.2 |
| random search | main_n3_s1 | 100.0 | -3.19 | 33.1 |
| random search | main_n3_s2 | 100.0 | -3.14 | 34.7 |
| random search | **mean** | 100.0 | -3.08 | 30.0 |

Test set (51 targets):

| method | run | solved % | gates vs Karnaugh | ms per target |
|---|---|---|---|---|
| Karnaugh | main_n3_s0 | 100.0 | +0.00 | 0.1 |
| Karnaugh | main_n3_s1 | 100.0 | +0.00 | 0.1 |
| Karnaugh | main_n3_s2 | 100.0 | +0.00 | 0.1 |
| Karnaugh | **mean** | 100.0 | +0.00 | 0.1 |
| A2C greedy | main_n3_s0 | 100.0 | -1.59 | 2.1 |
| A2C greedy | main_n3_s1 | 100.0 | -1.63 | 3.0 |
| A2C greedy | main_n3_s2 | 100.0 | -1.80 | 2.5 |
| A2C greedy | **mean** | 100.0 | -1.67 | 2.5 |
| A2C sampled | main_n3_s0 | 100.0 | -1.76 | 21.7 |
| A2C sampled | main_n3_s1 | 100.0 | -2.02 | 29.0 |
| A2C sampled | main_n3_s2 | 100.0 | -1.92 | 25.2 |
| A2C sampled | **mean** | 100.0 | -1.90 | 25.3 |
| random search | main_n3_s0 | 100.0 | -1.53 | 21.7 |
| random search | main_n3_s1 | 100.0 | -1.76 | 29.0 |
| random search | main_n3_s2 | 100.0 | -1.45 | 25.2 |
| random search | **mean** | 100.0 | -1.58 | 25.3 |


### 4 inputs

Validation set (200 targets):

| method | run | solved % | gates vs Karnaugh | ms per target |
|---|---|---|---|---|
| Karnaugh | main_n4_s0 | 100.0 | +0.00 | 0.2 |
| Karnaugh | main_n4_s1 | 100.0 | +0.00 | 0.3 |
| Karnaugh | **mean** | 100.0 | +0.00 | 0.2 |
| A2C greedy | main_n4_s0 | 92.0 | -2.16 | 8.8 |
| A2C greedy | main_n4_s1 | 100.0 | -2.29 | 10.4 |
| A2C greedy | **mean** | 96.0 | -2.22 | 9.6 |
| A2C sampled | main_n4_s0 | 99.5 | -3.18 | 123.1 |
| A2C sampled | main_n4_s1 | 100.0 | -3.48 | 151.3 |
| A2C sampled | **mean** | 99.8 | -3.33 | 137.2 |
| random search | main_n4_s0 | 19.5 | +4.03 | 123.2 |
| random search | main_n4_s1 | 19.0 | +3.45 | 151.4 |
| random search | **mean** | 19.2 | +3.74 | 137.3 |

Test set (200 targets):

| method | run | solved % | gates vs Karnaugh | ms per target |
|---|---|---|---|---|
| Karnaugh | main_n4_s0 | 100.0 | +0.00 | 0.2 |
| Karnaugh | main_n4_s1 | 100.0 | +0.00 | 0.2 |
| Karnaugh | **mean** | 100.0 | +0.00 | 0.2 |
| A2C greedy | main_n4_s0 | 92.5 | -1.91 | 10.3 |
| A2C greedy | main_n4_s1 | 99.5 | -1.85 | 8.8 |
| A2C greedy | **mean** | 96.0 | -1.88 | 9.5 |
| A2C sampled | main_n4_s0 | 99.5 | -3.21 | 148.0 |
| A2C sampled | main_n4_s1 | 100.0 | -3.52 | 127.4 |
| A2C sampled | **mean** | 99.8 | -3.37 | 137.7 |
| random search | main_n4_s0 | 19.0 | +4.32 | 148.1 |
| random search | main_n4_s1 | 18.5 | +3.49 | 127.5 |
| random search | **mean** | 18.8 | +3.90 | 137.8 |

