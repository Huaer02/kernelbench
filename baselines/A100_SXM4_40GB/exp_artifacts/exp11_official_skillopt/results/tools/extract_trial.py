#!/usr/bin/env python3
"""Extract one measured Harbor trial of a KernelBench GPU task into a JSON record.

Reads only the trial's own native artifacts:
  result.json                     (Harbor: rewards, usage, execution window, status)
  verifier/kernelbench_metrics.json (grader: compiled/correctness/fast_*/speedup/score)
  agent/penguin-run.json          (Penguin adapter metadata: session id, turns, status)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
from typing import Any


def parse_ts(value: str | None) -> dt.datetime | None:
    if not value:
        return None
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def ms_between(start: str | None, end: str | None) -> int | None:
    a, b = parse_ts(start), parse_ts(end)
    if a is None or b is None:
        return None
    return max(0, int(round((b - a).total_seconds() * 1000)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trial_dir")
    ap.add_argument("--task-slug", required=True)
    ap.add_argument("--case-id", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state-version", default=None)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--run", type=int, default=None)
    args = ap.parse_args()

    trial = pathlib.Path(args.trial_dir).resolve()
    result_path = trial / "result.json"
    if not result_path.is_file():
        sys.exit(f"missing {result_path}")
    result: dict[str, Any] = json.loads(result_path.read_text(encoding="utf-8"))

    metrics: dict[str, Any] = {}
    kb = trial / "verifier" / "kernelbench_metrics.json"
    if kb.is_file():
        metrics = json.loads(kb.read_text(encoding="utf-8"))

    run_meta: dict[str, Any] = {}
    pr = trial / "agent" / "penguin-run.json"
    if pr.is_file():
        try:
            run_meta = json.loads(pr.read_text(encoding="utf-8"))
        except Exception:
            run_meta = {}

    agent_result = result.get("agent_result") or {}
    verifier_result = result.get("verifier_result") or {}
    rewards = verifier_result.get("rewards") or {}
    reward = rewards.get("reward")
    meta = agent_result.get("metadata") or {}
    agent_exec = result.get("agent_execution") or {}

    n_input = agent_result.get("n_input_tokens")
    n_cache = agent_result.get("n_cache_tokens")
    n_output = agent_result.get("n_output_tokens")
    uncached = None
    if n_input is not None:
        uncached = int(n_input) - int(n_cache or 0)

    score_100 = round(float(reward) * 100.0, 2) if reward is not None else None
    exception = result.get("exception_info")
    verifier_ok = reward is not None

    record = {
        "task_slug": args.task_slug,
        "case_id": args.case_id,
        "variant": args.variant,
        "state_version": args.state_version,
        "run": args.run,
        "trial_dir": str(trial),
        "trial_name": result.get("trial_name"),
        "session_id": f"harbor:{result.get('trial_name')}",
        "penguin_session_id": meta.get("session_id"),
        "agent_status": meta.get("status"),
        "run_status": meta.get("run_status"),
        "max_turns_reached": meta.get("max_turns_reached"),
        "requests": meta.get("requests"),
        "provider": meta.get("provider"),
        "model_id": meta.get("model_id"),
        "thinking": meta.get("thinking"),
        "max_turns": meta.get("max_turns"),
        "run_timeout_sec": meta.get("run_timeout_sec"),
        "agent_state": meta.get("agent_state"),
        "install": meta.get("install"),
        "provider_penguin_version": meta.get("penguin_version"),
        "reward": reward,
        "score_100": score_100,
        "verifier_present": verifier_ok,
        "compiled": metrics.get("compiled"),
        "static_check_passed": metrics.get("static_check_passed"),
        "correctness": metrics.get("correctness"),
        "fast_0": metrics.get("fast_0"),
        "fast_1": metrics.get("fast_1"),
        "fast_2": metrics.get("fast_2"),
        "speedup_eager": metrics.get("speedup_eager"),
        "ref_eager_ms": metrics.get("ref_eager_ms"),
        "kernel_ms": metrics.get("kernel_ms"),
        "backend": metrics.get("backend"),
        "gpu_name": metrics.get("gpu_name"),
        "verifier_error": metrics.get("error"),
        "static_errors": metrics.get("static_errors"),
        "static_warnings": metrics.get("static_warnings"),
        "cost_usd": agent_result.get("cost_usd"),
        "cost_complete": meta.get("cost_complete"),
        "tokens": {
            "total_input": n_input,
            "cached_input": n_cache,
            "uncached_input": uncached,
            "output": n_output,
            "total": (int(n_input) + int(n_output)) if n_input is not None and n_output is not None else None,
        },
        "agent_started_at": agent_exec.get("started_at"),
        "agent_finished_at": agent_exec.get("finished_at"),
        "agent_duration_ms": ms_between(agent_exec.get("started_at"), agent_exec.get("finished_at")),
        "trial_started_at": result.get("started_at"),
        "trial_finished_at": result.get("finished_at"),
        "trial_duration_ms": ms_between(result.get("started_at"), result.get("finished_at")),
        "exception_info": exception,
        "task_checksum": result.get("task_checksum"),
        "task_path": (result.get("task_id") or {}).get("path"),
        "agent_kwargs": ((result.get("config") or {}).get("agent") or {}).get("kwargs"),
        "history": (run_meta.get("history") or None) if isinstance(run_meta, dict) else None,
    }

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: record[k] for k in (
        "trial_name", "score_100", "reward", "compiled", "correctness", "speedup_eager",
        "agent_status", "requests", "cost_usd", "agent_duration_ms", "verifier_present")}, indent=1))


if __name__ == "__main__":
    main()
