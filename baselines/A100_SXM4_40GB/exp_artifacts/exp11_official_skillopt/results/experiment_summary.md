# SkillOpt × KernelBench Level 1 (rep split) — experiment summary

- **Method**: `skillopt` (toolkit 2026.11.20.1) · **controller**: Penguin session `default_agent`
- **Target**: `kb_target` (`default_project`) · `penguin-go/deepseek-flash` · thinking `max` · `max_turns=14` · `run_timeout=15m`
- **Train**: `penguinharness-benchmark-kernelbench-level1-rep-train` / `CASE-003-level1-026-gelu` (`level1-026-gelu`)
- **Test**: `penguinharness-benchmark-kernelbench-level1-rep-test` / `CASE-005-level1-040-layernorm` (`level1-040-layernorm`)
- **Schedule**: 1 epoch, T=1 fast step, L_1=4, then R=1 baseline-vs-final on the Test case
- **Selection**: the restricted Train case (`train_all`, overlapping — training measurement, not validation)

## Learning curve (selection task, `curve_kind: benchmark_score`)

| Step | Stage | Skill | Score (0–100) | Decision |
| --- | --- | --- | --- | --- |
| 0 | initial skill evaluation | v0 (draft) | 0.00 | accepted checkpoint (max_turns, no candidate file) |
| 1 | rollout (fresh) | v0 | 0.00 | evidence for reflection |
| 1 | candidate gate (attempt A) | v1 | 0.00 | rejected (tie; reader defect) |
| 1 | candidate gate (attempt B) | v2 | 74.55 | **accepted** |

## Test result (R = 1, `CASE-005-level1-040-layernorm`)

| Variant | State | Skill | Score | Native speedup | Cost (USD) | Agent duration |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | `c7529881847d` | — | 100.00 | 16.26× | 0.028449 | 310975 ms |
| final | `5080c3328f39` | 2026.11.28.3 | 100.00 | 10.10× | 0.014694 | 389389 ms |

- `mean` = 100.00 vs 100.00 (R=1, `std: null`)
- `final_minus_baseline` = **+0.00**
- Native speedup delta = -6.16× (the reward saturates at 8×, so both score 100.00)

## Artifacts

- Frozen states: `results/states/` (`state_base_baseline.tar.gz`, `state_v0_init.tar.gz`, `state_v1_candidate.tar.gz`, `state_v2_candidate.tar.gz`, `state_final.tar.gz`)
- Learning records: `results/skillopt_records/` (Step 0, Step 1 rollout, reflections/patches/diffs, rejected candidate, optimizer meta guidance)
- Trials: `results/harbor_jobs/<job-name>/` · report: `results/experiment_report.json` · this file
- Test benchmark scoreboard entries appended to the package's `scoreboard.yaml`

## Deviations and friction

See `experiment_report.json` → `deviations`, `friction`. Key points: no continuous training container (controller-orchestrated trials), the adapter does not deliver `AGENTS.md` (the fixed reader travels through `prompt_template_path`), the Skill body is only read on demand, the reward saturates at 8×, all eight trials ended at `max_turns`, and five of them never wrote `/workspace/model_new.py` (all scored 0.00).
