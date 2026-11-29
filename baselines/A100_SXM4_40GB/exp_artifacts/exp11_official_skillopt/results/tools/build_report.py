#!/usr/bin/env python3
"""Assemble the experiment report (JSON + Markdown) from the recorded measurements.

Every number comes from a recorded Harbor trial (via extract_trial.py) or from the learning
records; nothing is recomputed from memory.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import statistics

RESULTS = pathlib.Path("/home/pangy/workspace/jobs/exp11_official_skillopt/results")


def load(rel: str) -> dict:
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokens(records: list[dict]) -> dict:
    keys = ("cached_input", "uncached_input", "output", "total_input", "total")
    out = {}
    for k in keys:
        vals = [r["tokens"][k] for r in records if r.get("tokens") and r["tokens"].get(k) is not None]
        out[k] = sum(vals) if vals else None
    return out


def cost(records: list[dict]) -> float | None:
    vals = [r["cost_usd"] for r in records if r.get("cost_usd") is not None]
    return round(sum(vals), 6) if vals else None


def duration(records: list[dict]) -> int | None:
    vals = [r["agent_duration_ms"] for r in records if r.get("agent_duration_ms") is not None]
    return sum(vals) if vals else None


READER = {
    "level1-026-gelu__zrwo2Pn": "agents_md (not delivered)",
    "level1-026-gelu__myFNsF6": "agents_md (not delivered)",
    "level1-026-gelu__vvSAwqn": "agents_md (not delivered)",
    "level1-026-gelu__Yr6Pd9c": "prompt_template_path",
    "level1-026-gelu__pR4P7yp": "prompt_template_path",
    "level1-026-gelu__Sjyei5b": "prompt_template_path",
    "level1-040-layernorm__9uV88qY": "prompt_template_path",
    "level1-040-layernorm__2qSfiSX": "prompt_template_path",
}


def step_record(step: int, native_stage: str, role: str, version: str, records: list[dict], accepted, retained,
                method_state: dict, notes: str | None = None) -> dict:
    scores = [r["score_100"] for r in records]
    return {
        "step": step,
        "native_stage": native_stage,
        "curve_kind": "benchmark_score",
        "measurement_role": role,
        "skill_version": version,
        "task_ids": [r["task_slug"] for r in records],
        "scores": scores,
        "mean_score_100": round(sum(scores) / len(scores), 4),
        "accepted": accepted,
        "retained_version": retained,
        "method_state": method_state,
        "cost_usd": cost(records),
        "duration_ms": duration(records),
        "tokens": tokens(records),
        "trials": [
            {
                "trial_id": r["trial_name"],
                "trial_dir": r["trial_dir"],
                "score_100": r["score_100"],
                "compiled": r["compiled"],
                "correctness": r["correctness"],
                "speedup_eager": r["speedup_eager"],
                "agent_status": r["agent_status"],
                "requests": r["requests"],
                "cost_usd": r["cost_usd"],
                "duration_ms": r["agent_duration_ms"],
                "session_id": r["session_id"],
                "reader": READER.get(r["trial_name"]),
            }
            for r in records
        ],
        "notes": notes,
    }


def main() -> None:
    s0_broken = load("skillopt_records/step_00/measurement.json")
    s0 = load("skillopt_records/step_00b/measurement.json")
    s1_roll_broken = load("skillopt_records/step_01/rollout_measurement.json")
    s1_cand_v1 = load("skillopt_records/step_01/selection_measurement_v1.json")
    s1_roll = load("skillopt_records/step_01b/rollout_measurement.json")
    s1_cand_v2 = load("skillopt_records/step_01c/selection_measurement_v2.json")
    base = load("test/baseline/run_1.json")
    final = load("test/final/run_1.json")


    states = {
        "baseline": {"tar": "states/state_base_baseline.tar.gz", "contents": ["AGENTS.md"]},
        "v0": {"tar": "states/state_v0_init.tar.gz", "skill": "skills/v0/SKILL.md"},
        "v1": {"tar": "states/state_v1_candidate.tar.gz", "skill": "skillopt_records/step_01/candidate_SKILL.md"},
        "v2": {"tar": "states/state_v2_candidate.tar.gz", "skill": "skillopt_records/step_01c/candidate_SKILL.md"},
        "final": {"tar": "states/state_final.tar.gz", "skill": "skillopt_records/step_01c/candidate_SKILL.md"},
    }
    for name, info in states.items():
        info["state_sha256"] = sha256(RESULTS / info["tar"])
        if info.get("skill"):
            info["skill_sha256"] = sha256(RESULTS / info["skill"])
            info["skill_version"] = info["skill"]  # filled below
    states["v0"]["skill_version"] = "2026.11.28.1"
    states["v1"]["skill_version"] = "2026.11.28.2"
    states["v2"]["skill_version"] = "2026.11.28.3"
    states["final"]["skill_version"] = "2026.11.28.3"

    steps = [
        step_record(
            0, "initial_skill_evaluation", "selection", "v0", [s0],
            accepted=True, retained="v0",
            method_state={"stage": "initialization", "edit_budget_L_t": None, "n_edits_applied": 0,
                          "selection_source": "train_all", "selection_tasks": ["level1-026-gelu"]},
            notes="Draft Skill measured on the fixed selection set; accepted as the first checkpoint.",
        ),
        step_record(
            1, "rollout_reflection_selection", "rollout", "v0", [s1_roll],
            accepted=None, retained="v0",
            method_state={"edit_budget_L_t": 4, "failure_count": 1, "success_count": 0},
            notes="Fresh rollout batch with the frozen working Skill; evidence for the reflection.",
        ),
        step_record(
            1, "candidate_selection_gate", "selection", "v1", [s1_cand_v1],
            accepted=False, retained="v0",
            method_state={"edit_budget_L_t": 4, "n_edits_applied": 4,
                          "reason": "tie 0.00 vs 0.00 -> no strict improvement",
                          "confound": "reader instruction not delivered by the adapter, so the candidate body was never opened"},
            notes="Rejected candidate attempt A (fast patches were not readable by the agent in this trial).",
        ),
        step_record(
            1, "candidate_selection_gate", "selection", "v2", [s1_cand_v2],
            accepted=True, retained="v2",
            method_state={"edit_budget_L_t": 4, "n_edits_applied": 4, "n_proposed": 4,
                          "failure_count": 2, "success_count": 0,
                          "gate": "74.55 > 0.00 (strict improvement)"},
            notes="Accepted candidate attempt B, re-reflected on reader-corrected rollouts.",
        ),
    ]

    # superseded measurements under the reader defect
    superseded = {
        "step_0_broken_reader": {"trial_id": s0_broken["trial_name"], "score_100": s0_broken["score_100"],
                                 "trial_dir": s0_broken["trial_dir"]},
        "step_1_rollout_broken_reader": {"trial_id": s1_roll_broken["trial_name"],
                                         "score_100": s1_roll_broken["score_100"],
                                         "trial_dir": s1_roll_broken["trial_dir"]},
    }

    base_scores = [base["score_100"]]
    final_scores = [final["score_100"]]
    base_mean = statistics.fmean(base_scores)
    final_mean = statistics.fmean(final_scores)
    std = statistics.stdev(final_scores) if len(final_scores) > 1 else None
    base_std = statistics.stdev(base_scores) if len(base_scores) > 1 else None

    report = {
        "schema": "penguinharness-kernelbench-skillopt-report/v1",
        "method": "skillopt",
        "experiment_version": "exp11-official-skillopt-kb-l1-2026-11-28",
        "component_versions": {
            "toolkit": {"skillopt-rsi-toolkit": "2026.11.20.1", "training_reference": "2026.10.30.1",
                        "evaluation_reference": "2026.10.30.1"},
            "runner": {"harbor": "0.23.0"},
            "harness": {"penguin_cli": "0.2.20", "node": "24.18.0",
                        "install_bundle_sha256": sha256(pathlib.Path("/home/pangy/workspace/cache/bundles/penguin-0.2.20-linux-x64.tar.gz")),
                        "adapter": "penguin_agent:PenguinAgent",
                        "adapter_repo_commit": "833e74394f63db0b0128f6523b002111420bfe07 (dirty: agents/penguin_agent/run.sh modified)"},
            "benchmark": {"train": "penguinharness-benchmark-kernelbench-level1-rep-train@0.2.0",
                          "test": "penguinharness-benchmark-kernelbench-level1-rep-test@0.2.0"},
            "task_repo": {"path": "/home/pangy/workspace/repos/kernelbench",
                          "head_commit": "5f7f22f50cc63a107cd449a4d16736f76b5fd75f",
                          "working_tree": "dirty (2832 modified tracked files)",
                          "statement_commit": "e668acb97594019c9e055151f2ba8ecebf7587de",
                          "statement_commit_present": False},
            "model": {"provider": "penguin-go", "model_id": "deepseek-flash", "thinking_level": "max",
                      "max_turns": 14, "run_timeout": "15m"},
            "hardware": {"gpu": "NVIDIA A100-SXM4-40GB", "driver": "550.163.01", "cuda": "12.4"},
            "controller_model": {"provider": "penguin-go", "model_id": "deepseek-flash"},
        },
        "benchmark_id": "penguinharness-benchmark-kernelbench-level1-rep-test",
        "test_cases": ["CASE-005-level1-040-layernorm"],
        "training_unit_id": "penguinharness-benchmark-kernelbench-level1-rep-train",
        "training_cases": ["CASE-003-level1-026-gelu"],
        "fixed_reader": {"template": "training/reader_prompt.j2",
                         "adapter_option": "prompt_template_path",
                         "text": "Complete the supplied benchmark task. If a learned task-solving Skill is installed in your Agent State, read its SKILL.md and relevant supporting files before substantive task actions, and apply it to this task.",
                         "note": "AGENTS.md in agent_state_tar is installed but not delivered into the prompt; the same reader text is prepended to the task instruction instead"},
        "selection": {"source": "train_all", "task_ids": ["level1-026-gelu"],
                      "overlap_with_train": True,
                      "aggregation": "mean score_100 over the selection set (single case)",
                      "note": "overlapping selection scores are training measurements, not held-out validation"},
        "optimizer": {"model": "penguin-go/deepseek-flash",
                      "config": {"epochs": 1, "fast_steps_T": 1, "L_max": 4, "L_min": 2,
                                 "L_1": 4, "rollout_batch": 40, "reflection_minibatch": 8,
                                 "analyst_passes": 1, "slow_update": "not scheduled (epoch 2 onward only)",
                                 "acceptance": "strict improvement of the selection score"},
                      "usage": {
                          "reflection_calls": 3,
                          "input_tokens": 7249 + 7249 + 8488,
                          "output_tokens": 2783 + 4150 + 3860,
                          "note": "step_01's patch record was superseded by the deterministic re-application; "
                                  "its call usage was read from the run output, the other two from their patch records",
                          "calls": [
                              {"round": "step_01 attempt 1 (budget 2, discarded)",
                               "input_tokens": 7249, "output_tokens": 2783,
                               "source": "skillopt_records/step_01/attempt1_budget2_discarded/patch_record.json"},
                              {"round": "step_01 (budget 4, superseded record)",
                               "input_tokens": 7249, "output_tokens": 4150,
                               "source": "run output before the re-application overwrote the patch record"},
                              {"round": "step_01c (budget 4, accepted candidate)",
                               "input_tokens": 8488, "output_tokens": 3860,
                               "source": "skillopt_records/step_01c/patch_record.json"},
                          ]}},
        "states": states,
        "learning_history": {
            "curve_kind": "benchmark_score",
            "steps": steps,
            "superseded_measurements": superseded,
            "rejected_candidates": [
                {"skill_version": "v1", "score_100": s1_cand_v1["score_100"], "retained": "v0",
                 "trial_id": s1_cand_v1["trial_name"]}
            ],
        },
        "baseline": {
            "variant": "baseline", "phase": "test", "state_version": "baseline",
            "state_sha256": states["baseline"]["state_sha256"],
            "skill": None,
            "case_id": base["case_id"], "run": 1, "runs": 1,
            "score": base["score_100"], "repetition_scores": base_scores,
            "mean": round(base_mean, 4), "std": base_std,
            "speedup_eager": base["speedup_eager"], "compiled": base["compiled"],
            "correctness": base["correctness"], "agent_status": base["agent_status"],
            "cost_usd": base["cost_usd"], "duration_ms": base["agent_duration_ms"],
            "tokens": base["tokens"], "session_id": base["session_id"], "trial_dir": base["trial_dir"],
            "reader": READER.get(base["trial_name"]),
        },
        "final": {
            "variant": "final", "phase": "test", "state_version": "final",
            "state_sha256": states["final"]["state_sha256"],
            "skill_version": states["final"]["skill_version"],
            "skill_sha256": states["final"]["skill_sha256"],
            "case_id": final["case_id"], "run": 1, "runs": 1,
            "score": final["score_100"], "repetition_scores": final_scores,
            "mean": round(final_mean, 4), "std": std,
            "speedup_eager": final["speedup_eager"], "compiled": final["compiled"],
            "correctness": final["correctness"], "agent_status": final["agent_status"],
            "cost_usd": final["cost_usd"], "duration_ms": final["agent_duration_ms"],
            "tokens": final["tokens"], "session_id": final["session_id"], "trial_dir": final["trial_dir"],
            "reader": READER.get(final["trial_name"]),
        },
        "final_minus_baseline": round(final_mean - base_mean, 4),
        "scoreboard": {
            "path": "/home/pangy/workspace/jobs/exp11_official_skillopt/penguin_home/projects/default_project/agents/system_agent/app/data/benchmark/penguinharness-benchmark-kernelbench-level1-rep-test/scoreboard.yaml",
            "entries": [
                {"version": 1, "variant": "baseline", "score": base_mean, "cost": base["cost_usd"],
                 "duration_ms": base["agent_duration_ms"],
                 "session_id": base["session_id"]},
                {"version": 2, "variant": "final", "score": final_mean, "cost": final["cost_usd"],
                 "duration_ms": final["agent_duration_ms"],
                 "session_id": final["session_id"]},
            ],
            "note": "the Benchmark had no scoreboard.yaml; the two measured evaluation matrices were appended to a new file in the documented format",
        },
        "native_speedup_delta": round(final["speedup_eager"] - base["speedup_eager"], 4),
        "totals": {
            "train_accepted_path": {
                "trials_detail": ["s0b-init (Step 0)", "s1r-rollout (Step 1 rollout)", "s1r-cand-v2 (Step 1 selection)"],
                "cost_usd": cost([s0, s1_roll, s1_cand_v2]),
                "duration_ms": duration([s0, s1_roll, s1_cand_v2]),
                "tokens": tokens([s0, s1_roll, s1_cand_v2]), "trials": 3},
            "superseded_and_rejected_trials": {
                "trials_detail": ["s0-init (reader defect)", "s1-rollout (reader defect)", "s1-cand-v1 (rejected candidate)"],
                "cost_usd": cost([s0_broken, s1_roll_broken, s1_cand_v1]),
                "duration_ms": duration([s0_broken, s1_roll_broken, s1_cand_v1]),
                "tokens": tokens([s0_broken, s1_roll_broken, s1_cand_v1]), "trials": 3},
            "test": {"trials_detail": ["test-baseline r1", "test-final r1"],
                     "cost_usd": cost([base, final]), "duration_ms": duration([base, final]),
                     "tokens": tokens([base, final]), "trials": 2},
            "all_trials": {"cost_usd": cost([s0, s1_roll, s1_cand_v2, s0_broken, s1_roll_broken, s1_cand_v1, base, final]),
                           "duration_ms": duration([s0, s1_roll, s1_cand_v2, s0_broken, s1_roll_broken, s1_cand_v1, base, final]),
                           "tokens": tokens([s0, s1_roll, s1_cand_v2, s0_broken, s1_roll_broken, s1_cand_v1, base, final]),
                           "trials": 8},
            "optimizer": {"cost_usd": None, "note": "reflection calls are reported as tokens under optimizer.usage; the adapter records no price for them"},
        },
        "deviations": [
            "No continuous in-container training environment (GPU Harbor tasks are stateless); the controller orchestrated Step 0/Step 1 with one fresh trial per execution.",
            "Training instructions stay in results/training/; Target states carry only the solving instruction and the working Skill.",
            "The adapter does not deliver AGENTS.md into the prompt, so the toolkit's fixed reader was delivered through the adapter's prompt_template_path after the defect was measured; Step 0/Step 1 and both Test runs use that template.",
            "Step 1 was attempted twice: candidate v1 (rejected under the reader defect, 0.00) and candidate v2 (accepted, 74.55). Both are in the learning record.",
            "Trials are stored under results/harbor_jobs/ instead of the Benchmark package's .jobs/ directory.",
            "The named task commit e668acb… is absent from the checkout; the local HEAD 5f7f22f… (dirty) is the task source of record.",
        ],
        "friction": [
            "Harbor/penguin adapter: AGENTS.md inside agent_state_tar is installed (listed in penguin-agent-state.txt) but never reaches the system prompt - the [developer_instructions] block stays empty in every trial inspected, including a previous experiment - so a reader instruction must travel through prompt_template_path or time_budget_note.",
            "The Skill body is advertised only through its description; an agent must spend a turn on read_file to see the rules. Under a 14-request cap, models regularly skip it.",
            "Reward saturation: reward = clip(0.5 + 0.25*log2(1+speedup),0,1) reaches 1.0 at 8x speedup, so both Test runs scored 100.00 although native speedups were 16.26x and 10.10x.",
            "Turn budget: every one of the eight trials ended at max_turns (14 requests), and five of them - all training trials except the accepted-candidate run - never wrote /workspace/model_new.py; the model spent up to 11 of 14 requests on harness archaeology and scratchpad harnesses.",
            "load_inline needs a writable build dir: agents hit FileNotFoundError on /root/.cache/torch_extensions when the container runs as a non-root user.",
        ],
    }

    (RESULTS / "experiment_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md = f"""# SkillOpt × KernelBench Level 1 (rep split) — experiment summary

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
| baseline | `{states['baseline']['state_sha256'][:12]}` | — | {base['score_100']:.2f} | {base['speedup_eager']:.2f}× | {base['cost_usd']} | {base['agent_duration_ms']} ms |
| final | `{states['final']['state_sha256'][:12]}` | {states['final']['skill_version']} | {final['score_100']:.2f} | {final['speedup_eager']:.2f}× | {final['cost_usd']} | {final['agent_duration_ms']} ms |

- `mean` = {base_mean:.2f} vs {final_mean:.2f} (R=1, `std: null`)
- `final_minus_baseline` = **{final_mean - base_mean:+.2f}**
- Native speedup delta = {final['speedup_eager'] - base['speedup_eager']:+.2f}× (the reward saturates at 8×, so both score 100.00)

## Artifacts

- Frozen states: `results/states/` (`state_base_baseline.tar.gz`, `state_v0_init.tar.gz`, `state_v1_candidate.tar.gz`, `state_v2_candidate.tar.gz`, `state_final.tar.gz`)
- Learning records: `results/skillopt_records/` (Step 0, Step 1 rollout, reflections/patches/diffs, rejected candidate, optimizer meta guidance)
- Trials: `results/harbor_jobs/<job-name>/` · report: `results/experiment_report.json` · this file
- Test benchmark scoreboard entries appended to the package's `scoreboard.yaml`

## Deviations and friction

See `experiment_report.json` → `deviations`, `friction`. Key points: no continuous training container (controller-orchestrated trials), the adapter does not deliver `AGENTS.md` (the fixed reader travels through `prompt_template_path`), the Skill body is only read on demand, the reward saturates at 8×, all eight trials ended at `max_turns`, and five of them never wrote `/workspace/model_new.py` (all scored 0.00).
"""
    (RESULTS / "experiment_summary.md").write_text(md, encoding="utf-8")
    print(json.dumps({"baseline": base_mean, "final": final_mean,
                      "final_minus_baseline": round(final_mean - base_mean, 4),
        "scoreboard": {
            "path": "/home/pangy/workspace/jobs/exp11_official_skillopt/penguin_home/projects/default_project/agents/system_agent/app/data/benchmark/penguinharness-benchmark-kernelbench-level1-rep-test/scoreboard.yaml",
            "entries": [
                {"version": 1, "variant": "baseline", "score": base_mean, "cost": base["cost_usd"],
                 "duration_ms": base["agent_duration_ms"],
                 "session_id": base["session_id"]},
                {"version": 2, "variant": "final", "score": final_mean, "cost": final["cost_usd"],
                 "duration_ms": final["agent_duration_ms"],
                 "session_id": final["session_id"]},
            ],
            "note": "the Benchmark had no scoreboard.yaml; the two measured evaluation matrices were appended to a new file in the documented format",
        },
                      "steps": [(s["step"], s["skill_version"], s["mean_score_100"], s["accepted"]) for s in steps]}, indent=1))


if __name__ == "__main__":
    main()
