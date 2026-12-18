# Overnight A2C run: summary

Branch `a2c-v2-cloud`. All numbers come from the CSV files in `agent/results/`; charts in `agent/results/charts/`
(regenerate with `cd agent && uv run python -m agent.a2c.plots`). K = Karnaugh baseline. "Gates vs K" = mean
(method gates − Karnaugh gates) on the test targets both solved; ranges in brackets are [min, max] over seeds.

## Runs, time and curriculum

| run | inputs | budget | training time | updates | episodes | curriculum schedule (k reached at update) |
|---|---|---|---|---|---|---|
| 3-input baseline (experiments) | 3 | 15 | ~6 min (0.13 s/update) | 3000 | 48 000 | none (215 train functions) |
| main_n4 | 4 | 25 | 3.5 h (0.29 s/update) | 43 700 | 699 200 | k3@460, k8@1060, k12 (max)@1400 (10.5 min of training) |
| main_n5_scratch | 5 | 40 | 7.0 h (0.72 s/update) | 35 122 | 561 952 | k6@1440, k7@3780 (1.0 h), k8@10140, k9@14500, k10@21160 (4.2 h), k12@29920 (5.8 h); max 16 never reached |
| main_n5_warm | 5 | 40 | 3.4 h (0.71 s/update) | 17 329 | 277 264 | k3@20, k7@240, k8@1080, k9@2340, k10@10460 (1.8 h) |

Timing measured on the first ~60 updates (`timing.csv`): 0.40 s/update (3 in), 0.77 (4 in), 2.10 (5 in); later
updates are faster because solved episodes are shorter.

## Final results per size

**n3_baseline_s0** (3 inputs, update 3000, 36 test targets)

| method | solved | gates vs Karnaugh | ms per target |
|---|---|---|---|
| Karnaugh | 100% | +0.00 | 0.1 |
| A2C greedy | 100% | -3.69 | 2.1 |
| A2C sampled | 100% | -3.86 | 37.2 |
| random search | 100% | -3.06 | 37.8 |

**main_n4** (4 inputs, update 43700, 200 test targets)

| method | solved | gates vs Karnaugh | ms per target |
|---|---|---|---|
| Karnaugh | 100% | +0.00 | 0.2 |
| A2C greedy | 92% | -2.24 | 7.8 |
| A2C sampled | 100% | -3.27 | 119.4 |
| random search | 20% | +3.70 | 119.9 |

**main_n5_warm** (5 inputs, update 17329, 200 test targets)

| method | solved | gates vs Karnaugh | ms per target |
|---|---|---|---|
| Karnaugh | 100% | +0.00 | 0.4 |
| A2C greedy | 46% | +5.01 | 32.1 |
| A2C sampled | 78% | +2.75 | 544.7 |
| random search | 4% | +10.29 | 545.0 |

**main_n5_scratch** (5 inputs, update 35122, 200 test targets)

| method | solved | gates vs Karnaugh | ms per target |
|---|---|---|---|
| Karnaugh | 100% | +0.00 | 0.5 |
| A2C greedy | 38% | +1.75 | 35.3 |
| A2C sampled | 80% | -1.15 | 564.2 |
| random search | 4% | +8.29 | 564.6 |

Charts: [final_n3](charts/final_n3.png), [final_n4](charts/final_n4.png), [final_n5](charts/final_n5.png) —
grouped bars of % solved and gates vs K per method, ms per target in the legend.
[scatter_n3](charts/scatter_n3.png) — A2C vs Karnaugh gates per 3-input test target (A2C never worse than K at 3 inputs).

By kind of test target (from `eval/*_final.csv`; solved %, gates vs K in brackets):

| size | kind | K mean gates | A2C greedy | A2C sampled | random search |
|---|---|---|---|---|---|
| 4 in | random circuits | 11.1 | 91% (−1.33) | 99% (−2.22) | 33% (+3.00) |
| 4 in | uniform functions | 14.8 | 94% (−3.12) | 100% (−4.30) | 7% (+7.00) |
| 5 in scratch | random circuits | 14.2 | 68% (+2.07) | 97% (−0.69) | 7% (+8.29) |
| 5 in scratch | uniform functions | 30.4 | 8% (−1.00) | 62% (−1.87) | 0% |
| 5 in warm | random circuits | 14.2 | 79% (+6.27) | 97% (+3.89) | 7% (+10.29) |
| 5 in warm | uniform functions | 30.4 | 13% (−2.62) | 58% (+0.84) | 0% |

Note: gates vs K is computed on different subsets for different methods (each method's solved targets), so a
method that solves few targets is judged on its easiest ones (e.g. random search at 4–5 inputs).

## Scratch vs warm start (5 inputs)

- Warm start (4-input weights widened to 5 inputs) learns much faster: curriculum k=10 after 10 460 updates (1.8 h)
  vs 21 160 updates (4.2 h) from scratch; on the 100-target test subset the sampled solve rate is 74% after
  2 306 updates vs 41% after 2 800 from scratch, and 83% vs 71% at ~17–19k updates.
- At the end both solve about the same share of the 200 test targets (77.5% warm at 17.3k updates vs 79.5% scratch
  at 35.1k), but the warm-started model builds larger circuits (sampled +2.75 vs −1.15 gates vs K; greedy +5.01 vs
  +1.75). So warm start helps speed, not final circuit quality, within this budget of time.
- Chart: [scratch_vs_warm_n5](charts/scratch_vs_warm_n5.png) — curriculum k (top) and test-set sampled % solved
  (bottom) vs updates for both runs.

## Test-set learning curves (hourly evaluations, first 100 test targets)

| run | update | greedy solved | greedy vs K | sampled solved | sampled vs K | random solved | random vs K |
|---|---|---|---|---|---|---|---|
| main_n4 | 2912 | 93% | -1.13 | 100% | -3.63 | 28% | +2.36 |
| main_n4 | 7931 | 98% | -1.55 | 100% | -3.14 | 20% | +2.20 |
| main_n4 | 19224 | 99% | -1.91 | 100% | -3.08 | 28% | +5.46 |
| main_n4 | 33603 | 96% | -2.81 | 100% | -3.59 | 22% | +3.41 |
| main_n4 | 43700 | 94% | -2.15 | 100% | -3.32 | 18% | +2.22 |
| main_n5_scratch | 548 | 0% | – | 0% | – | 8% | +10.50 |
| main_n5_scratch | 2800 | 29% | +3.93 | 41% | +0.81 | 5% | +11.00 |
| main_n5_scratch | 7909 | 30% | +1.27 | 52% | -0.17 | 4% | +26.00 |
| main_n5_scratch | 13746 | 40% | +1.55 | 60% | +1.70 | 3% | +15.33 |
| main_n5_scratch | 19200 | 46% | +1.48 | 71% | +0.44 | 4% | +14.25 |
| main_n5_scratch | 24604 | 46% | +3.24 | 69% | +0.99 | 4% | +16.25 |
| main_n5_scratch | 30001 | 41% | +1.20 | 72% | +1.00 | 3% | +11.67 |
| main_n5_scratch | 34431 | 45% | +2.73 | 84% | +0.21 | 2% | +10.50 |
| main_n5_scratch | 35122 | 37% | +1.76 | 82% | -1.11 | 3% | +17.33 |
| main_n5_warm | 2306 | 45% | +5.00 | 74% | +3.90 | 4% | +14.00 |
| main_n5_warm | 8064 | 45% | +1.84 | 69% | -0.56 | 3% | +3.67 |
| main_n5_warm | 12712 | 46% | +2.98 | 77% | +0.96 | 5% | +4.00 |
| main_n5_warm | 17329 | 48% | +5.73 | 83% | +2.82 | 5% | +12.60 |

Charts: [test_curve_n4](charts/test_curve_n4.png), [test_curve_n5](charts/test_curve_n5.png),
[test_curve_n5_warm](charts/test_curve_n5_warm.png) — greedy/sampled % solved and gates vs K against updates,
with K and random search as reference lines. Training curves: [learning_n3](charts/learning_n3.png),
[learning_n4](charts/learning_n4.png), [learning_n5](charts/learning_n5.png) (sampled training solve rate and mean
gates, curriculum k on the right axis), [entropy_n3](charts/entropy_n3.png), [entropy_n4](charts/entropy_n4.png),
[entropy_n5](charts/entropy_n5.png). Random play vs budget: [random_budget](charts/random_budget.png).

## Experiments (3 inputs, 3000 updates, 36 held-out targets unless noted)

Charts per experiment: `charts/experiment_E<n>.png` (greedy % solved, greedy and sampled gates vs K per variant,
seed min–max error bars, baseline hatched) and `charts/experiment_E<n>_curves.png` (training solve rate curves of all
variants); overview of all E1–E9 variants: [experiments_overview](charts/experiments_overview.png).
"first update ≥99%" = first log window (25 updates) whose sampled training solve rate is ≥ 99%.

### E1

| variant | seeds | greedy solved % | greedy gates vs K | sampled solved % | sampled gates vs K | first update ≥99% | final entropy | wall s |
|---|---|---|---|---|---|---|---|---|
| **baseline** | 3 | 100.0 [100.0, 100.0] | -3.41 [-3.69, -3.00] | 100.0 [100.0, 100.0] | -3.70 [-3.86, -3.44] | 400 [375, 425] | 0.103 [0.082, 0.122] | 357 [316, 385] |
| gate_cost=0.02 | 2 | 100.0 [100.0, 100.0] | -3.42 [-3.47, -3.36] | 100.0 [100.0, 100.0] | -3.81 [-3.86, -3.75] | 388 [375, 400] | 0.227 [0.221, 0.233] | 401 [397, 404] |
| gate_cost=0.1 | 2 | 100.0 [100.0, 100.0] | -3.56 [-3.61, -3.50] | 100.0 [100.0, 100.0] | -3.65 [-3.72, -3.58] | 425 [425, 425] | 0.061 [0.056, 0.067] | 388 [387, 389] |

No measurable effect of the gate cost on circuit size at 3 inputs (within seed spread); a lower gate cost leaves a higher final entropy (0.23 vs 0.06).

### E2

| variant | seeds | greedy solved % | greedy gates vs K | sampled solved % | sampled gates vs K | first update ≥99% | final entropy | wall s |
|---|---|---|---|---|---|---|---|---|
| **baseline** | 3 | 100.0 [100.0, 100.0] | -3.41 [-3.69, -3.00] | 100.0 [100.0, 100.0] | -3.70 [-3.86, -3.44] | 400 [375, 425] | 0.103 [0.082, 0.122] | 357 [316, 385] |
| hidden=32 | 2 | 100.0 [100.0, 100.0] | -3.44 [-3.47, -3.42] | 100.0 [100.0, 100.0] | -3.81 [-3.83, -3.78] | 575 [550, 600] | 0.170 [0.163, 0.178] | 386 [377, 394] |
| hidden=128 | 2 | 100.0 [100.0, 100.0] | -3.53 [-3.56, -3.50] | 100.0 [100.0, 100.0] | -3.71 [-3.78, -3.64] | 288 [275, 300] | 0.072 [0.069, 0.075] | 504 [498, 510] |
| hidden=256 | 2 | 100.0 [100.0, 100.0] | -3.26 [-3.42, -3.11] | 100.0 [100.0, 100.0] | -3.58 [-3.64, -3.53] | 238 [200, 275] | 0.052 [0.050, 0.054] | 648 [638, 658] |

Width does not change final quality; wider nets reach 99% training solve rate faster (in updates), width 32 slower.

### E3

| variant | seeds | greedy solved % | greedy gates vs K | sampled solved % | sampled gates vs K | first update ≥99% | final entropy | wall s |
|---|---|---|---|---|---|---|---|---|
| **baseline** | 3 | 100.0 [100.0, 100.0] | -3.41 [-3.69, -3.00] | 100.0 [100.0, 100.0] | -3.70 [-3.86, -3.44] | 400 [375, 425] | 0.103 [0.082, 0.122] | 357 [316, 385] |
| encoder=3 | 2 | 100.0 [100.0, 100.0] | -3.40 [-3.50, -3.31] | 100.0 [100.0, 100.0] | -3.74 [-3.81, -3.67] | 412 [375, 450] | 0.130 [0.109, 0.150] | 444 [436, 451] |
| encoder=4 | 2 | 100.0 [100.0, 100.0] | -3.15 [-3.17, -3.14] | 100.0 [100.0, 100.0] | -3.68 [-3.72, -3.64] | 388 [350, 425] | 0.109 [0.098, 0.119] | 451 [443, 459] |
| head=2 | 2 | 100.0 [100.0, 100.0] | -3.01 [-3.17, -2.86] | 100.0 [100.0, 100.0] | -3.57 [-3.58, -3.56] | 312 [300, 325] | 0.088 [0.067, 0.108] | 436 [433, 439] |
| encoder=3+head=2 | 2 | 100.0 [100.0, 100.0] | -3.47 [-3.58, -3.36] | 100.0 [100.0, 100.0] | -3.69 [-3.81, -3.58] | 325 [300, 350] | 0.059 [0.046, 0.072] | 437 [433, 442] |

Depth makes no clear difference; deeper heads slightly worse greedy gates (2 seeds, overlapping).

### E4

| variant | seeds | greedy solved % | greedy gates vs K | sampled solved % | sampled gates vs K | first update ≥99% | final entropy | wall s |
|---|---|---|---|---|---|---|---|---|
| **baseline** | 3 | 100.0 [100.0, 100.0] | -3.41 [-3.69, -3.00] | 100.0 [100.0, 100.0] | -3.70 [-3.86, -3.44] | 400 [375, 425] | 0.103 [0.082, 0.122] | 357 [316, 385] |
| gae0.95 | 2 | 100.0 [100.0, 100.0] | -3.46 [-3.61, -3.31] | 100.0 [100.0, 100.0] | -3.64 [-3.75, -3.53] | 312 [300, 325] | 0.098 [0.089, 0.106] | 350 [344, 355] |
| gae0.95+shaping | 2 | 100.0 [100.0, 100.0] | -3.14 [-3.42, -2.86] | 100.0 [100.0, 100.0] | -3.75 [-3.81, -3.69] | 312 [300, 325] | 0.101 [0.085, 0.117] | 375 [372, 379] |

GAE and GAE+shaping: same final quality at 3 inputs, reach 99% slightly earlier (312 vs 400 updates).

### E5

| variant | seeds | greedy solved % | greedy gates vs K | sampled solved % | sampled gates vs K | first update ≥99% | final entropy | wall s |
|---|---|---|---|---|---|---|---|---|
| **baseline** | 3 | 100.0 [100.0, 100.0] | -3.41 [-3.69, -3.00] | 100.0 [100.0, 100.0] | -3.70 [-3.86, -3.44] | 400 [375, 425] | 0.103 [0.082, 0.122] | 357 [316, 385] |
| partial=0.1 | 2 | 100.0 [100.0, 100.0] | -3.35 [-3.58, -3.11] | 100.0 [100.0, 100.0] | -3.68 [-3.81, -3.56] | 350 [350, 350] | 0.094 [0.087, 0.101] | 388 [386, 389] |
| partial=0.3 | 2 | 100.0 [100.0, 100.0] | -3.26 [-3.58, -2.94] | 100.0 [100.0, 100.0] | -3.65 [-3.75, -3.56] | 312 [300, 325] | 0.095 [0.080, 0.110] | 386 [385, 387] |

Partial credit: no measurable effect.

### E6

| variant | seeds | greedy solved % | greedy gates vs K | sampled solved % | sampled gates vs K | first update ≥99% | final entropy | wall s |
|---|---|---|---|---|---|---|---|---|
| **baseline** | 3 | 100.0 [100.0, 100.0] | -3.41 [-3.69, -3.00] | 100.0 [100.0, 100.0] | -3.70 [-3.86, -3.44] | 400 [375, 425] | 0.103 [0.082, 0.122] | 357 [316, 385] |
| no_extras | 2 | 2.8 [2.8, 2.8] | 3.00 [1.00, 5.00] | 48.6 [41.7, 55.6] | 0.29 [-0.27, 0.85] | – | 0.983 [0.980, 0.987] | 1007 [999, 1016] |

Removing the two distance features breaks learning: greedy solves 2.8%, entropy stays ~0.98. The only clearly harmful change.

### E7

| variant | seeds | greedy solved % | greedy gates vs K | sampled solved % | sampled gates vs K | first update ≥99% | final entropy | wall s |
|---|---|---|---|---|---|---|---|---|
| **baseline** | 3 | 100.0 [100.0, 100.0] | -3.41 [-3.69, -3.00] | 100.0 [100.0, 100.0] | -3.70 [-3.86, -3.44] | 400 [375, 425] | 0.103 [0.082, 0.122] | 357 [316, 385] |
| entropy=0.003 | 3 | 100.0 [100.0, 100.0] | -3.28 [-3.42, -3.14] | 100.0 [100.0, 100.0] | -3.67 [-3.67, -3.67] | 383 [375, 400] | 0.077 [0.065, 0.084] | 336 [320, 358] |
| entropy=0.03 | 3 | 100.0 [100.0, 100.0] | -3.31 [-3.44, -3.22] | 100.0 [100.0, 100.0] | -3.88 [-4.00, -3.81] | 392 [375, 400] | 0.242 [0.226, 0.251] | 333 [302, 372] |

Entropy weight: 0.03 gives slightly better sampled circuits (-3.88 vs -3.70) possibly because samples are more diverse, but the seed ranges overlap ([−4.00, −3.81] vs [−3.86, −3.44]); greedy unchanged.

### E8

| variant | seeds | greedy solved % | greedy gates vs K | sampled solved % | sampled gates vs K | first update ≥99% | final entropy | wall s |
|---|---|---|---|---|---|---|---|---|
| **baseline** | 3 | 100.0 [100.0, 100.0] | -3.41 [-3.69, -3.00] | 100.0 [100.0, 100.0] | -3.70 [-3.86, -3.44] | 400 [375, 425] | 0.103 [0.082, 0.122] | 357 [316, 385] |
| episodes=8 | 2 | 100.0 [100.0, 100.0] | -3.50 [-3.53, -3.47] | 100.0 [100.0, 100.0] | -3.72 [-3.75, -3.69] | 562 [525, 600] | 0.133 [0.129, 0.137] | 177 [172, 183] |
| episodes=32 | 2 | 100.0 [100.0, 100.0] | -3.35 [-3.44, -3.25] | 100.0 [100.0, 100.0] | -3.60 [-3.78, -3.42] | 300 [300, 300] | 0.057 [0.052, 0.063] | 528 [497, 560] |
| lr=3e-4 | 2 | 100.0 [100.0, 100.0] | -3.33 [-3.39, -3.28] | 100.0 [100.0, 100.0] | -3.78 [-3.81, -3.75] | 975 [950, 1000] | 0.217 [0.211, 0.222] | 411 [403, 419] |
| lr=3e-3 | 2 | 100.0 [100.0, 100.0] | -3.11 [-3.47, -2.75] | 100.0 [100.0, 100.0] | -3.40 [-3.58, -3.22] | 225 [200, 250] | 0.050 [0.046, 0.053] | 271 [269, 273] |

lr 3e-3 learns fastest but ends slightly worse; lr 3e-4 slowest (975 updates). 8/32 episodes: same quality, 32 converges in fewer updates (more episodes each).

### E9

| variant | seeds | greedy solved % | greedy gates vs K | sampled solved % | sampled gates vs K | first update ≥99% | final entropy | wall s |
|---|---|---|---|---|---|---|---|---|
| **baseline** | 3 | 100.0 [100.0, 100.0] | -3.41 [-3.69, -3.00] | 100.0 [100.0, 100.0] | -3.70 [-3.86, -3.44] | 400 [375, 425] | 0.103 [0.082, 0.122] | 357 [316, 385] |
| max_gates=10 | 2 | 100.0 [100.0, 100.0] | -3.49 [-3.56, -3.42] | 100.0 [100.0, 100.0] | -3.68 [-3.69, -3.67] | 875 [725, 1025] | 0.125 [0.114, 0.136] | 276 [265, 288] |
| max_gates=25 | 2 | 100.0 [100.0, 100.0] | -3.25 [-3.44, -3.06] | 100.0 [100.0, 100.0] | -3.72 [-3.83, -3.61] | 350 [325, 375] | 0.119 [0.118, 0.120] | 349 [342, 357] |

Budget 10 slows learning (875 updates to 99%) but same final quality; 25 no change. (Each evaluated at its own budget.)

### E10

| variant | seeds | greedy solved % | greedy gates vs K | sampled solved % | sampled gates vs K | first update ≥99% | final entropy | wall s |
|---|---|---|---|---|---|---|---|---|
| n4_default | 2 | 98.5 [98.0, 99.0] | -1.31 [-1.46, -1.16] | 100.0 [100.0, 100.0] | -3.34 [-3.40, -3.29] | – | 0.196 [0.193, 0.198] | 2245 [2197, 2294] |
| n4_gae0.95+shaping | 2 | 96.0 [94.0, 98.0] | -2.18 [-2.20, -2.16] | 100.0 [100.0, 100.0] | -3.87 [-3.97, -3.77] | 6850 [6850, 6850] (1/2) | 0.190 [0.169, 0.210] | 2288 [2184, 2392] |
| n4_entropy=0.03 | 2 | 96.0 [94.0, 98.0] | -1.64 [-1.74, -1.55] | 100.0 [100.0, 100.0] | -3.50 [-3.54, -3.46] | – | 0.280 [0.261, 0.299] | 2280 [2269, 2291] |
| n4_hidden=128 | 2 | 91.5 [85.0, 98.0] | -1.87 [-2.44, -1.31] | 100.0 [100.0, 100.0] | -3.73 [-4.01, -3.45] | – | 0.177 [0.157, 0.197] | 2908 [2860, 2956] |

4 inputs, 8000 updates, 2 seeds, 100 test targets: GAE+shaping gives smaller circuits in both seeds (sampled -3.87 vs -3.34, greedy -2.18 vs -1.31) at slightly lower greedy solve rate; hidden 128 smaller sampled circuits but one seed's greedy solves only 85%.

### E11

| variant | seeds | greedy solved % | greedy gates vs K | sampled solved % | sampled gates vs K | first update ≥99% | final entropy | wall s |
|---|---|---|---|---|---|---|---|---|
| long_default | 3 | 99.1 [97.2, 100.0] | -3.21 [-3.69, -2.86] | 99.1 [97.2, 100.0] | -3.38 [-3.75, -3.11] | 400 [375, 425] | 0.021 [0.014, 0.030] | 726 [696, 743] |
| long_entropy=0.03+gae0.95+shaping | 3 | 100.0 [100.0, 100.0] | -3.41 [-3.72, -2.89] | 100.0 [100.0, 100.0] | -3.81 [-3.94, -3.64] | 350 [325, 375] | 0.064 [0.060, 0.069] | 698 [691, 711] |

3 inputs, 10000 updates, 3 seeds: longer training does not help the baseline (-3.38 sampled, one seed loses a target); the combined variant is on par with the 3000-update baseline.


## Answers

- **Does A2C beat random search and Karnaugh at 4 and 5 inputs?** At 4 inputs it builds smaller circuits than
  both: sampled A2C solves 99.5% of the 200 test targets with circuits 3.27 gates smaller than Karnaugh on average
  (greedy 92.5%, −2.24), while time-matched random search solves 20%. Karnaugh still solves 100% and is ~600×
  faster (0.2 ms vs 119 ms), so A2C wins on circuit size, not on reliability or speed. At 5 inputs it clearly beats random search (79.5% vs 3.5%) but not
  Karnaugh overall: Karnaugh solves 100% in 0.5 ms, A2C sampled 79.5% in 564 ms; on the targets both solve,
  sampled A2C circuits are 1.15 gates smaller, greedy ones 1.75 larger.
- **Does warm-starting help?** It speeds up learning about 2× (curriculum and test solve rate), but after 3.4 h
  its final circuits are larger than the 7-hour scratch model's and the final solve rate is similar. One seed each.
- **Reward and network changes:** at 3 inputs only the distance features matter (removing them breaks learning,
  E6); gate cost, partial credit, shaping, GAE, width, depth, batch, entropy weight and budget make no difference
  beyond seed spread in final quality (some change speed: lr 3e-3 / wider nets faster, lr 3e-4 / budget 10 slower).
  At 4 inputs the combination GAE + shaping gave smaller circuits in both seeds (sampled −3.87 vs −3.34; GAE and
  shaping were not tested separately at 4 inputs, so the effect cannot be attributed to either), width 128 also smaller
  sampled circuits but less stable greedy; entropy 0.03 a small gain. Longer training at 3 inputs (E11) did not help.

## Decisions made during the night

- Branch: created `a2c-v2-cloud` from `a2c-v2` as asked (the session's default branch was not used).
- Gate budgets: 25 (4 in) and 40 (5 in). Random play solves only 2% / 0.5% of test targets at these budgets
  (20 tries each), and K needs 11–15 gates (4 in) and 14–30 gates (5 in) on average.
- Test sets: 200 targets per size, seed 12345, half random circuits (3–8 / 3–12 gates, every gate in the output
  cone), half uniform functions; one target per group; groups of all 1–2-gate functions are kept out of the test
  set so the first curriculum levels are not held out.
- Curriculum: k from 2; half of the targets have size k, half uniform in 1..k; k raised when ≥80% of the last
  200 size-k episodes are solved; 20% uniform functions only once k = max. Max k was raised early in the night
  (after 10 min, resumed from checkpoints) from 8 to 12 for 4 inputs because k=8 was reached in 10 minutes, and
  set to 16 for 5 inputs (both 5-input runs alike). 5-input runs never reached 16, so they never trained on
  uniform functions.
- Partial credit uses the best share of matching rows of any signal (no complement).
- Experiments: "first full solve" threshold is 99% (100% is rarely reached because of exploration); log window 25
  updates. E10 (4 inputs) uses 8000 updates, 2 seeds, first 100 test targets; variants chosen by judgement from E1–E9
  (all within noise at 3 inputs): GAE+shaping and width 128 because they reached 99% fastest with good sampled
  gates, and entropy 0.03 because it had the best sampled gates. (By sampled gates alone, gate cost 0.02, width 32
  and lr 3e-4 ranked as high or higher.) E11 combines entropy 0.03 + GAE + shaping, 10 000 updates,
  3 seeds, against a 10 000-update baseline.
- 3-input "final" model for the comparison tables = experiment baseline seed 0 (3000 updates).
- The main runs were started before the reviewer finished, to save time; they were restarted after its fix.
- Gates vs Karnaugh at 3 inputs now reads −3.69 (greedy) instead of the earlier −3.14: Karnaugh now gets its own
  budget of 200 gates (before it shared the 15-gate budget and failed some targets, changing the compared set).

## Contradictions with other report sections (resolved)

All points below were fixed in the report after the cloud run; they are kept as a record.

- 3.5 (Warunki zakończenia): "najwyżej kilkanaście kroków" — at 4/5 inputs episodes last up to 25/40 steps.
- 3.6: the budget of 15 gates holds for 3 inputs only; 4 and 5 inputs use 25 and 40.
- 4.4: "Kształtowanie nagrody F nie jest używane" — true for the main runs, but shaping is tested in E4/E10/E11
  (it helped at 4 inputs together with GAE).
- 4.4, tab. a2c: "Liczba kroków uczenia 3000 (48 tys. epizodów)" holds for 3 inputs; 4/5 inputs trained for
  17–44 thousand updates with a curriculum.
- 4.4: the train/test split by groups over all functions holds for 3 inputs; for 4/5 inputs the test set is a
  fixed sample of 200 targets.
- 4.4: "Dla każdej liczby wejść uczona jest osobna sieć" still holds, but one 5-input network is initialised from
  the 4-input one.
- 4.4: "Sieć dla trzech wejść ma ok. 39 tys. parametrów" fine; the 4- and 5-input networks have 40.8k and 43.8k.
- 3.4: the shaping potential is described there as best match without complement; the code (as the task specified)
  uses the smallest share of differing rows to any signal or its complement.

## What didn't work / problems

- 5-input curriculum progressed slowly (k=7 for over an hour, k=9–10 for several hours) and never reached the
  max k=16; 5-input greedy play solves only 38–46% of the test targets.
- Warm start converged to larger circuits than training from scratch.
- Removing the distance features (E6) makes the agent fail almost completely.
- Longer training at 3 inputs (E11 baseline) did not improve and one seed lost one test target.
- The 3-input task is saturated (100% solved for nearly all variants), so most experiments show no differences
  beyond 2–3 seeds; only the 4-input repeats (E10) separate variants, and only with 2 seeds.
- The container restarted twice (00:56 and 05:42); all jobs resumed from their checkpoints (<5 min lost per run;
  the 5-input scratch final evaluation was re-run).
- A bug found by the Phase 0 reviewer (random circuit sampler crashing when it built the helper env's target
  early) was fixed before any run reached the affected curriculum levels.

## Reviewer findings (Phase 0 code review)

1. HIGH — `random_circuit` could raise "episode has ended" (helper env target 0x1 built early); would have
   crashed curriculum runs at k≥4. Fixed (return None, caller resamples); main runs restarted.
2. MEDIUM — experiment claims trusted any live PID (PID reuse after a container restart). Fixed: the claim checks
   that the PID is an experiments worker.
3. LOW — mean gates logged as 0 when nothing was solved (now NaN); the last partial log window before a time-limit
   stop was dropped (now logged). Not fixed: the log window is not saved in checkpoints (first row after a resume
   averages fewer updates); E8/E9 caveats (different episodes per update / budgets) are noted in the report.

## Phase 4 (final review, fresh-context reviewer)

Found no mismatches between the CSVs and the numbers in this summary or the report, confirmed only the three
allowed report sections changed, and re-ran base vs new `train.py` for 6 updates (identical weights). Findings and
what was done:

- Fixed: stale table of contents in the committed PDF (now built with 3 pdflatex passes); the claim that the
  4-input training solve rate stays near 80% (it averages ~96% once k = 12; the 80% applies to 5 inputs);
  GAE + shaping now credited as a combination (not separated); "12 minutes" to reach k = 12 → ~10 minutes of
  training; budget figure vs text (the text now gives both single-episode rates and the 20-try target rates);
  this placeholder section.
- Fixed (hedges/wording): "better than both baselines" at 4 inputs now says smaller circuits, with Karnaugh's
  reliability and speed; the XOR/NAND/NOR reason is marked as probable; "sampled clearly better in all sizes"
  qualified; "more episodes per step speeds up" now says per update, not per wall time; "30 gates" attributed to
  Karnaugh; action count attributed to inputs and budget; limitation added that Karnaugh needs more than 40 gates on
  3 of the 5-input test targets; E6 footnote (1 of 36 targets); smoothing mentioned in a caption; "100 zadań" in
  the warm-start caption; analysis section merged into 4 subsections; warm-start weight-splitting detail shortened.
- Fixed in charts: „Przeszukiwanie losowe” (same as the text), „koder” instead of „enkoder”, „wsp. ucz. 3·10⁻⁴”
  instead of „lr 3e-4”.
- Not changed (noted): the random-search reference line in the 5-input test curve rests on 3 solved targets; the
  log-scale budget chart drops zero rates; the "first update ≥99%" window holds a different number of episodes for
  E8 (8/32 episodes per update); `model.py` builds the variable-depth encoders and heads in loops inside
  `__init__` (no helper function; initialisation of the default network is identical to the base branch);
  template text outside the three allowed sections (title-page placeholder, „Wsparcie AI”) was left alone.
