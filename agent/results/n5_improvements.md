# Improving 5 inputs (F5): summary

Branch `a2c-v2-n5`, started from `a2c-v2-cloud` at commit `02374160aa0d8c0291e2ca8acafe8654d771746d` (the end of the
overnight run). Time budget: ~3 h. Every number is from `agent/results/n5_improvements.csv` (summary rows) and
`agent/results/eval/*_final.csv` (per target); the same 200 held-out 5-input test targets as before
(`test_targets_n5.json`: 100 random circuits of 3–12 gates, 100 uniformly random functions). K = Karnaugh baseline;
"gates vs K" = mean (method − Karnaugh) on the targets the method solved. Times per target were measured while three
trainings ran on the same 4 CPUs, so they only show the order of magnitude.

Starting point (overnight, `final_results.csv`): 5-input A2C from scratch, 35k updates: greedy 38% solved, +1.75 vs K;
sampled (best of 16) 79.5%, −1.15, 564 ms. The warm-started run was worse (77.5%, +2.75).

## Ideas tried

1. **More training** of the 5-input A2C (2 h more, curriculum k 12→16): plain, with GAE + shaping, and with GAE +
   shaping + uniform functions mixed in from k = 12 (`n5_cont_*`, see below).
2. **Pruning unused gates**: an episode ends when the target exists, but gates built on the way that the target does
   not depend on still count. Counting only the gates in the target's cone (`evaluate.py --prune`) is free.
3. **Shannon decomposition with a smaller policy** (`decompose.py`): f = x_v ? f1 : f0. The cofactors f0, f1 do not
   depend on x_v, so a policy trained for 4 inputs builds them inside the 5-input env (it sees only the signals and
   gates independent of x_v, projected to its 16 rows). They are joined with ≤ 3 gates. Two levels: split twice,
   build the quarters with the 3-input policy (the n3 baseline model, trained 6 min).
4. **Davio splits**: f = f0 XOR (x_v AND (f0 XOR f1)) builds f0 and the difference f0 XOR f1 instead of f1 (2 join
   gates instead of 3, and the difference is often simpler). Each level tries Shannon and Davio.
5. **Per-node planner**: instead of the same split for a whole level (all orders tried exhaustively), choose the split
   (input, kind), or "build it with a policy", for every node separately from estimated gate counts (memoised).
6. **Plain Shannon/Davio tree** (no learned policy; split down to single inputs) as a control: how much do the learned
   leaves add?
7. **Imitation**: train the 5-input policy to copy the planner's circuits on 3000 training targets (`imitate.py`).
8. More samples (64 instead of 16) and a per-target portfolio of A2C and decomposition.

## Results, 5 inputs (200 test targets)

| method | solved | gates vs K | mean gates | ms per target |
|---|---|---|---|---|
| Karnaugh | 100% | 0.00 | 22.3 | 0.6 |
| A2C 5-in, greedy (overnight) | 38.0% | +1.75 | – | 35 |
| A2C 5-in, sampled 16 (overnight) | 79.5% | −1.15 | 19.2 (solved only) | 564 |
| A2C 5-in, greedy, pruned | 38.0% | −3.75 | – | 95 |
| A2C 5-in, sampled 16, pruned | 79.5% | −6.66 | 13.7 (solved only) | 1361 |
| A2C 5-in, sampled 64, pruned | 90.0% | −7.34 | – | 2400 |
| Shannon tree, no policy | 100% | −8.83 | 13.5 | 44 |
| 1 level + 4-input A2C, sampled | 100% | −8.93 | 13.4 | 246 |
| 2 levels + 3-input A2C, sampled | 100% | −11.05 | 11.2 | 179 |
| Shannon/Davio tree, no policy | 100% | −11.02 | 11.3 | 815 |
| 2 levels Shannon/Davio + 3-input A2C, greedy | 100% | −12.48 | 9.8 | 328 |
| 2 levels Shannon/Davio + 3-input A2C, sampled | 100% | −12.56 | 9.7 | 418 |
| **same, pruned** | **100%** | **−12.79** | **9.5** | 841 |
| planner, Shannon/Davio tree, no policy, pruned | 100% | −11.46 | 10.8 | 3 |
| planner (Shannon/Davio + 3-input A2C), pruned | 100% | −12.41 | 9.9 | 61 |
| planner, also allowed the 5-input A2C, pruned | 100% | −12.44 | 9.9 | 106 |

(Mean gates of the A2C rows are over the solved targets only, which are the easier ones: 97% of the circuits but 62%
of the uniform functions.)

By kind, best method (2 levels Shannon/Davio + 3-input A2C, pruned) vs the overnight A2C (sampled 16):

| method | circuits: solved / mean gates / vs K | uniform: solved / mean gates / vs K | circuits with ≤ the generator's gates |
|---|---|---|---|
| Karnaugh | 100% / 14.2 / 0 | 100% / 30.4 / 0 | 15% |
| A2C sampled | 97% / 13.3 / −0.69 | 62% / 28.5 / −1.87 | 26% |
| A2C sampled, pruned | 97% / 9.7 / −4.28 | 62% / 20.0 / −10.39 | 40% |
| decomposition, pruned | **100% / 6.1 / −8.18** | **100% / 13.0 / −17.39** | **80%** |

The last column: share of the circuit targets built with at most as many gates as the random circuit that generated
them (an upper bound of the optimum).

## 4 and 6 inputs

4 inputs (200 test targets): A2C 4-in sampled 99.5% −3.27 (pruned −4.63); Shannon tree −4.89; Shannon/Davio tree
−6.26; 1 level + 3-input A2C −6.41; with Davio −7.12; pruned **−7.25** (100%, 71 ms); the planner, pruned, −7.14 in
6 ms. Splitting down to the 3-input
policy beats the 4-input policy that trained 3.5 h.

6 inputs (new set `test_targets_n6.json`: 100 targets, circuits of 3–16 gates and uniform functions; no 6-input model
was ever trained): all solved by the planner, pruned: Shannon/Davio tree −24.55 vs K (18 ms); with the 3-input A2C
leaves **−25.84** (112 ms); with 4- and 3-input A2C −25.91 (672 ms).

## Negative or small results

- **Imitation** (3000 planner circuits, 4 epochs, cross-entropy on the teacher's next gate): the loss fell only to 4.5
  nats per step and the student got worse (first 40 targets, pruned: sampled 40% solved vs 80% before). The
  teacher's next gate depends on its hidden split plan (which cofactor is being built), which the student cannot see.
- **Leaf sampling** in the planner (16 sampled leaf builds, shortest kept): −11.15 vs −11.10 greedy on 20 targets, 20×
  slower.
- **More samples** for the 5-input A2C (64 instead of 16, pruned): 79.5% → 90% solved, −6.66 → −7.34, at 4× the time;
  still far from decomposition.
- **Portfolio** (best of A2C pruned and decomposition pruned per target): A2C is shorter on 8 targets, equal on 12;
  mean gain 0.05 gates.
- **Which 3-input model** builds the leaves hardly matters: ten 3-input checkpoints from the overnight experiments
  (seeds, longer training, other options) all give −12.25 to −12.45 with the planner
  (`runs/decomposition/n5_planner_leaf_models.log`); without any model the planner gets −11.46.
- Adding the 4-input model to the planner next to the 3-input one: no change at 5 inputs (−11.15 on 20 targets
  either way), +0.07 at 6.

## More training of the 5-input A2C

Three runs continued `main_n5_scratch` (35k updates) for 2 h each with a new optimizer, curriculum k from 12 to 16
(the overnight run had reached k = 12 and never 16), on the same machine while the decomposition runs went on.

| run | extra updates | k reached | greedy | sampled 16 | sampled 16, pruned | uniform functions solved (sampled) |
|---|---|---|---|---|---|---|
| overnight `main_n5_scratch` | 0 | 12 | 38.0% / +1.75 | 79.5% / −1.15 | 79.5% / −6.66 | 62% |
| `n5_cont_default` | 5574 | 14 | 47.0% / +0.43 | **86.0%** / −0.77 | 86.0% / −6.51 | 74% |
| `n5_cont_gae_shaping` (GAE λ 0.95 + shaping) | 6019 | 12 | 46.0% / +0.37 | 83.5% / −1.26 | 83.5% / −6.92 | 71% |
| `n5_cont_gae_shaping_uniform` (+ 20% uniform from k 12) | 4802 | 12 | 44.5% / +0.30 | 85.0% / −1.69 | 85.0% / −6.88 | 74% |

(cells: solved / gates vs K on the solved targets.) Two more hours of training raise the solve rate by 4–6.5 points
(mostly on uniform functions: 62% → 71–74%) and the gate counts barely move; one run each, so the differences between
the three variants are within noise. At this pace the 5-input agent would need many more hours to reach 100%.

## Conclusions

- The largest gain for 5 inputs is not more training of the 5-input policy (2 h more: 79.5% → 86% solved) but
  **reusing smaller policies through decomposition**: 100% solved and −12.8 gates vs Karnaugh, against 79.5% and
  −1.15 for the 5-input agent. Per
  target the decomposed circuits have ~9.5 gates on average against ~22 for Karnaugh.
- **Davio splits** matter almost as much as the learned leaves: the plain Shannon tree gets −8.8, Shannon/Davio −11.0,
  and the 3-input policy at the leaves adds another ~1.5–1.8 gates. The learned policy contributes, but most of the
  structure comes from the split choice (planner: −11.46 without a policy, −12.41 with it).
- **Pruning** unused gates is free and large for the A2C agent (−1.15 → −6.66): its episodes leave many dead gates;
  the decomposed circuits have few (−12.56 → −12.79).
- The **planner** gets within 0.4 gates of the exhaustive search at ~1/14 of the time, and scales to 6 inputs.
- Imitating the decomposition is not straightforward: the student needs to see the sub-target being built.

## How to reproduce

```
cd agent
.venv/bin/python -m agent.a2c.decompose --levels 2 --davio --prune --model results/runs/exp/baseline__default__s0/checkpoint.pt
.venv/bin/python -m agent.a2c.decompose --levels 4 --davio --prune --planner --sampled-episodes 0 --model results/runs/exp/baseline__default__s0/checkpoint.pt
.venv/bin/python -m agent.a2c.evaluate --model results/runs/main_n5_scratch/checkpoint.pt --test-targets results/test_targets_n5.json --quiet --prune
```

Logs of every run: `agent/results/runs/decomposition/*.log`. Checkpoints are not committed (`*.pt` is ignored); the
3-input model is `results/runs/exp/baseline__default__s0/checkpoint.pt` from the overnight run.
