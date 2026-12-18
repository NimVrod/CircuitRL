# Cloud notes: validation/test runs (branch a2c-validation)

- Session start 2026-12-18 12:36 UTC, base commit 632b5be.
- nproc: 4 CPUs (below 7). All 7 runs started anyway; the time limits are wall-clock, so the 4- and 5-input
  runs get fewer updates than with one CPU per run.
- Sanity checks: `uv run pytest -q` 5 passed; torch 2.16.0+cpu, crl_env imports.

## Timeline (UTC)
- 12:36 started main_n3_s0..s2, main_n4_s0/s1, main_n5_scratch_s0/s1
- 12:55 main_n3_s0..s2 finished (3000 updates each)
- 13:02 user asked to skip 5 inputs for now: stopped main_n5_scratch_s0/s1 (checkpoints kept, resumable); warm-start runs will not be started; no longer running watchdog.sh (it would restart the 5-input runs), only restarting the 4-input runs by hand if they die
- 16:11 main_n4_s0 (34314 updates) and main_n4_s1 (35140 updates) finished by time limit; final evaluation of the 3- and 4-input runs started
- 16:16 final evaluation done; models copied to results/models; summary written
