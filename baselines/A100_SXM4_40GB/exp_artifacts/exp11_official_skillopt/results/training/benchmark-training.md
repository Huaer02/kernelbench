# Learner brief — KernelBench Level 1 (rep split), train package

This is the learner-facing brief the training loop used (kept with the controller; it is never
installed in a solving State).

## Where the task lives

- Train package `penguinharness-benchmark-kernelbench-level1-rep-train` (v0.2.0), restricted to
  `CASE-003-level1-026-gelu` → Harbor task `level1-026-gelu`.
- Task data: `/home/pangy/workspace/repos/kernelbench/penguinharness-benchmark-kernelbench-level1-rep-train/tasks/level1-026-gelu`.
- Container image `kernelbench-harbor:cuda12.4-a100` on one A100 (`sm_80`), GPU 0.
- Inside the container: reference operator `/workspace/model.py` (`class Model`), deliverable
  `/workspace/model_new.py` (`class ModelNew`), developer CLI `kb-eval info|compile|check|bench|profile`.

## How a rollout is executed

One Harbor trial per task execution: `penguin_agent:PenguinAgent`, `penguin-go/deepseek-flash`,
`thinking=max`, `max_turns=14`, `run_timeout=15m`, one attempt, one concurrent trial, frozen State
supplied as `agent_state_tar`. The controller never edits the task data, the grader or the reference
model between executions.

## Feedback and score

The grader (`tests/verify_kernel.py`, unchanged) runs after the agent in the same container:

1. static anti-bypass check, 2. real CUDA/Triton compilation, 3. state-dict alignment,
4. correctness on held-out seeds 1001–1005 (`atol=rtol=1e-2`), 5. L2-flushed CUDA-event timing,
6. `reward = clip(0.50 + 0.25 * log2(1 + speedup_eager), 0, 1)`, `score = reward * 100`.

`kb-eval check` / `kb-eval bench` give the same signal inside the trial (compile, correctness, cold
cache latency, speedup, estimated score), which is the authorized feedback for learning. A missing
`/workspace/model_new.py` scores 0.

## Roles of the tasks

- `level1-026-gelu` is both the only Train task and the whole selection set (`train_all`), so its
  selection score is a training measurement, not held-out validation.
- The Test case `level1-040-layernorm` (separate package) is never executed during learning and never
  influences Skill selection.

## What to export

The working Skill `skills/kernelbench-optimization/SKILL.md` (body + protected slow block) into the
controller's `results/skillopt_records/`, with the reflection, ranked edits, applied patch, digest and
learning-history step for every fast update.
