# Experiment record — SkillOpt on KernelBench Level 1 (rep split), exp11

- **experiment_version**: `exp11-official-skillopt-kb-l1-2026-11-28`
- **method**: `skillopt` (toolkit `skillopt-rsi-toolkit` v2026.11.20.1; training reference v2026.10.30.1)
- **controller**: this Penguin session (agent `default_agent`, `default_project`)
- **started_at (UTC)**: 2026-11-28T16:41Z

## Target

| Field | Value |
| --- | --- |
| Agent | `kb_target` in `default_project` (host state snapshot; separate from the controller) |
| Harness / adapter | PenguinHarness via `penguin_agent:PenguinAgent` (KernelBench Harbor adapter, `ADAPTER_DIR=/home/pangy/workspace/repos/penguin-harness-benchmark/agents`) |
| Provider / model | `penguin-go` / `deepseek-flash` |
| Thinking level | `max` |
| Turn cap | `max_turns=14` (LLM requests per task) |
| Run timeout | `run_timeout=15m` (adapter soft timeout; Harbor task agent timeout 1200 s) |
| CLI | `@prismshadow/penguin-cli` 0.2.20 from `install_bundle=/home/pangy/workspace/cache/bundles/penguin-0.2.20-linux-x64.tar.gz`, Node 24.18.0 |
| Runner | Harbor 0.23.0 (`/home/pangy/.local/bin/harbor`) |
| GPU | 1 × NVIDIA A100-SXM4-40GB (sm_80), driver 550.163.01, CUDA 12.4; GPU 0 only, concurrency 1 |
| Fixed reader | `training/reader_prompt.j2` prepended to the task instruction via `--ak prompt_template_path=…` (same text in every training, baseline and final trial) |

## Benchmarks

| Role | Package | Case | Native task |
| --- | --- | --- | --- |
| Train | `penguinharness-benchmark-kernelbench-level1-rep-train` (v0.2.0, 9 tasks) | `CASE-003-level1-026-gelu` | `level1-026-gelu` (family `activation_softmax`) |
| Test | `penguinharness-benchmark-kernelbench-level1-rep-test` (v0.2.0, 9 tasks) | `CASE-005-level1-040-layernorm` | `level1-040-layernorm` (family `normalization`) |

The Train benchmark is restricted to the single Train case named above; the Test benchmark to the
single Test case. Test is held out and never used for selection.

- **Task data checkout**: `/home/pangy/workspace/repos/kernelbench`, HEAD `5f7f22f50cc63a107cd449a4d16736f76b5fd75f`
  with a dirty working tree (2832 modified tracked files, mostly task `agent.timeout_sec`
  1800 → 1200). The installed Case statements name commit
  `e668acb97594019c9e055151f2ba8ecebf7587de`, which is **not present** in this checkout
  (`git cat-file` fails, history is 3 commits); the local checkout is therefore the task source of
  record for this run (recorded as friction, not repaired: the checkout belongs to the user).
- **Grader identity (unchanged during the run)**: `tests/verify_kernel.py` sha256 prefix
  `0c5c72d58c648b42` for both tasks; reference `environment/model.py` sha256 prefixes
  `6c08367ffb8a4153` (train) and `8d975d7cee694651` (test).
- **Scoring**: `reward = clip(0.50 + 0.25 * log2(1 + speedup_eager), 0, 1)`, `score = reward × 100`
  (normalized 0–100 scale). `speedup_eager` is cold-cache (40 MB L2 flush) CUDA-event latency vs live
  PyTorch eager over 5 held-out seeds (1001–1005), `atol = rtol = 1e-2`, fp32.

## Learning settings (resolved)

| Setting | Value |
| --- | --- |
| Start Skill | draft `skills/v0/SKILL.md` (agent_state tar member `skills/kernelbench-optimization/SKILL.md`) |
| Selection set | the restricted Train case `level1-026-gelu` (`selection_source: train_all`; the restricted Train set *is* the selection set — overlapping, so selection scores are training measurements, not held-out validation) |
| Selection aggregation | mean `score_100` over the selection set (one case → its score) |
| Epochs | 1 |
| Rollout batch | up to 40 Train tasks → 1 available task |
| Reflection / merge batch | up to 8 → 1 trajectory |
| Fast-update steps `T` | `1 × ceil(1/40) = 1` |
| Edit budget | cosine schedule with `T=1`: `L_1 = L_max = 4` edit operations |
| Slow/meta comparison | none (epoch 2 onward only; no fabricated epoch-1 comparison) — optimizer meta guidance is still refreshed inside Step 1 and kept in the learning record |
| Acceptance rule | strict improvement of the selection score; ties retain the current Skill |
| Test schedule | `R = 1` complete repetition on `level1-040-layernorm`, frozen `baseline` vs frozen `final` |
| Container limit | 1 Harbor trial at a time (`-n 1 -k 1`) |

## Frozen states

| version | contents | state sha256 (file) | skill sha256 | skill version |
| --- | --- | --- | --- | --- |
| `baseline` (pre-learning base) | reader only, no task-solving Skill | `c7529881847decfe5294a23a0f65d67be28545d7666ba1e244bda31a673e7e46` | — | — |
| `v0` (Step 0 checkpoint) | reader + draft Skill | `cc3ed3b34ba2dadcd7506f11e424f01c9c59c8ed4f522b40a8e81c8df90f52ad` | `ed624a8d6eb464171b402a7f2169fdc92d083594c20be14ad8716428cad23116` | 2026.11.28.1 |
| `v1` (candidate A, rejected) | reader + candidate Skill | `d0e17f45e7d8b51ea837adc5cf6fd972f9dad9a829ce7104f365d00ba1d6d32d` | `30988b589d0d4eccac6ff96e91ca962447fe505c548f4b678869e11ca4dbda38` | 2026.11.28.2 |
| `v2` / `final` (accepted) | reader + best accepted Skill | `5080c3328f399cd2a0a939e7b79032d9dc0427853e3919fbccc9b7753e4ea10d` | `5d79dbf6e41ac352a102f82bddd1a74bdd968aa8088bb083965f62a934a33aac` | 2026.11.28.3 |

`state_final.tar.gz` is byte-identical to `state_v2_candidate.tar.gz`. State digests are file digests of
the shipped archives; the gzip header carries the build time, so re-running `tools/build_state.py` gives
the same contents but a different file digest — the Skill content sha256 is the stable identity.

## Trial index

| job | role | state | reader | score (0–100) | status |
| --- | --- | --- | --- | --- | --- |
| `s0-init-level1-026-gelu` | Step 0 | v0 | AGENTS.md (not delivered) | 0.00 | max_turns |
| `s1-rollout-level1-026-gelu` | Step 1 rollout | v0 | AGENTS.md (not delivered) | 0.00 | max_turns |
| `s1-cand-v1-level1-026-gelu` | Step 1 candidate A | v1 | AGENTS.md (not delivered) | 0.00 | max_turns |
| `s0b-init-level1-026-gelu` | Step 0 (reader fixed) | v0 | prompt template | 0.00 | max_turns |
| `s1r-rollout-level1-026-gelu` | Step 1 rollout (reader fixed) | v0 | prompt template | 0.00 | max_turns |
| `s1r-cand-v2-level1-026-gelu` | Step 1 candidate B | v2 | prompt template | 74.55 | max_turns |
| `test-baseline-level1-040-layernorm-r1` | Test baseline R=1 | baseline | prompt template | 100.00 | max_turns |
| `test-final-level1-040-layernorm-r1` | Test final R=1 | final | prompt template | 100.00 | max_turns |

`results/launch_index.json` holds the same list with trial ids, costs, durations and measurement paths.

## Runtime adaptations (documented deviations)

1. **No continuous in-container training environment.** KernelBench tasks are GPU Harbor tasks: each
   execution is a stateless Docker trial that ends when the agent stops. The toolkit's continuing
   training Session/business container is therefore replaced by controller-side orchestration: each
   rollout or selection evaluation is a fresh Harbor trial with a fresh conversation, exactly like the
   test runs, sharing the host Penguin home for the model connection. Learning state (working Skill,
   rejected-step buffer, optimizer meta guidance, learning records) lives with the controller.
2. **Training instructions stay in the controller.** The Target states shipped to trials contain only
   the solving instruction and the working Skill — no `skills/skillopt-training/`, no
   `training-request.json` — so a trial never starts an optimization loop. The training request and the
   fixed reader are kept under `results/training/` for the record.
3. **Agent State carrier.** `agent_state_tar` carries `AGENTS.md` + `skills/kernelbench-optimization/SKILL.md`
   (the adapter's documented contract, same layout the KernelBench `rsi_bridge` produces). `kb_target`'s
   host-side `system_config.yaml` is not shipped: thinking level and turn cap are enforced by the runner
   (`--ak thinking=max`, `--ak max_turns=14`), and the container CLI 0.2.20 generates its stock config.
4. **Fixed reader delivered through `prompt_template_path`.** The adapter installs `AGENTS.md` from the
   state archive but never places it in the system prompt (`[developer_instructions]` stays empty in the
   trials; verified in all eight trials and in a previous experiment). Trials 1–3 therefore measured a
   State whose reader was invisible and whose Skill body was never opened. The reader instruction from
   `references/initialization.md` is instead prepended to the task instruction through the adapter's
   `prompt_template_path` option (`results/training/reader_prompt.j2`), identically for every baseline,
   final and training trial. Trials 4–8 use it.
5. **Step 1 was attempted twice.** Candidate A (`v1`) was rejected on a tie (0.00 vs 0.00) while the
   reader defect hid its body from the agent; after the reader fix the Step 0 and Step 1 rollouts were
   re-measured and candidate B (`v2`) was reflected on that evidence and accepted (74.55 > 0.00). Both
   candidates, both rejections/acceptances and the superseded trials are kept in the learning record.
6. **No slow/meta update step.** Slow updates exist from epoch 2 onward; with one epoch there is no
   epoch-pair comparison and none was fabricated. The optimizer-only meta guidance was still produced
   by both reflection rounds; it lives in `results/skillopt_records/meta_guidance/` and in no solving State.
7. **Trial storage.** Trials are stored under `results/harbor_jobs/<job-name>/` (the user's requested
   results root) instead of the Benchmark package's `.jobs/` directory.
