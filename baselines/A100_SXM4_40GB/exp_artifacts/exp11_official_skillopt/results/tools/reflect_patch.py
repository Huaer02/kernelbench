#!/usr/bin/env python3
"""SkillOpt reflect -> merge/rank -> bounded localized patch for one fast-update step.

Evidence comes only from the step's real Harbor rollouts (native traces, `kb-eval` output in the
trace, and the grader's own `kernelbench_metrics.json`). The optimizer model proposes add /
replace / delete operations with a location, new text, rationale and supporting trial ids; at most
`L_t` of them are applied to the current Skill. The protected slow-update block is never touched
by a fast patch.

Usage:
  reflect_patch.py --step 1 --total-steps 1 --current-skill <SKILL.md> \
      --evidence <measurement.json> [--evidence ...] \
      --out-dir <dir> [--meta-guidance <file>] [--failed-edits <file>]
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import pathlib
import re
import sys

SLOW_START = "<!-- SLOW_UPDATE_START -->"
SLOW_END = "<!-- SLOW_UPDATE_END -->"

REPO = pathlib.Path("/home/pangy/workspace/repos/kernelbench")
sys.path.insert(0, str(REPO / "rsi_bridge"))
sys.path.insert(0, "/home/pangy/workspace/repos/penguin-harness-benchmark/agents")

SYSTEM_PROMPT = (
    "You are the SkillOpt Trajectory Analyst, Merger and Ranker (arXiv:2605.23904v1). "
    "You improve a reusable GPU-kernel-optimization Skill for an agent that solves KernelBench "
    "tasks in a Docker container. Analyze the failed and successful trajectories separately, "
    "propose concrete localized text edits, merge duplicates and contradictions, and rank them by "
    "expected benefit. Hard rules: never include instance answers, task names/ids, or hardcoded "
    "shapes; never touch the protected slow-update block; prefer procedures, tool policies, "
    "ordering and stopping checks over task-specific advice; keep each edit small enough to be a "
    "localized patch. Reply with strict JSON only."
)


def compact_transcript(trial_dir: pathlib.Path, max_calls: int = 60, out_chars: int = 420) -> str:
    """One readable line per request/tool call/observation from the native Penguin trace."""
    traces = sorted((trial_dir / "agent" / "penguin" / "traces").glob("**/*.jsonl"))
    if not traces:
        return "(no trace)"
    lines: list[str] = []
    req = 0
    calls = 0
    for raw in traces[-1].read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        payload = rec.get("payload") or {}
        kind = payload.get("type")
        if kind == "request_begin":
            req += 1
            lines.append(f"[request {req}]")
        elif kind == "tool_call":
            calls += 1
            if calls > max_calls:
                continue
            args = payload.get("arguments")
            try:
                parsed = json.loads(args) if isinstance(args, str) else (args or {})
            except Exception:
                parsed = {}
            detail = parsed.get("cmd") or parsed.get("file_path") or json.dumps(parsed)[:300]
            lines.append(f"  call {payload.get('name')}: {str(detail)[:300]}")
        elif kind == "tool_call_output":
            if calls > max_calls:
                continue
            text = (payload.get("output") or "").replace("\n", " | ")
            lines.append(f"  out: {text[:out_chars]}")
        elif kind == "text" and payload.get("role") == "assistant":
            lines.append(f"  say: {(payload.get('text') or '')[:200]}")
        elif kind == "abort":
            lines.append(f"  ABORT: {payload.get('error_code')} {payload.get('error_message')}")
    return "\n".join(lines)


def build_evidence(measurement_path: pathlib.Path) -> dict:
    m = json.loads(measurement_path.read_text(encoding="utf-8"))
    trial_dir = pathlib.Path(m["trial_dir"])
    ok = bool(m.get("correctness")) and (m.get("speedup_eager") or 0) > 1.0
    return {
        "trial_id": m.get("trial_name"),
        "task": m.get("task_slug"),
        "state_version": m.get("state_version"),
        "group": "success" if ok else "failure",
        "score_100": m.get("score_100"),
        "compiled": m.get("compiled"),
        "static_check_passed": m.get("static_check_passed"),
        "correctness": m.get("correctness"),
        "speedup_eager": m.get("speedup_eager"),
        "ref_eager_ms": m.get("ref_eager_ms"),
        "kernel_ms": m.get("kernel_ms"),
        "agent_status": m.get("agent_status"),
        "requests": m.get("requests"),
        "verifier_error": m.get("verifier_error"),
        "static_errors": m.get("static_errors"),
        "turn_budget": m.get("max_turns"),
        "run_timeout_sec": m.get("run_timeout_sec"),
        "transcript": compact_transcript(trial_dir),
    }


def cosine_budget(t: int, total: int, l_min: int = 2, l_max: int = 4) -> int:
    import math

    # training.md: "For a one-step run use L_max" (the cosine tail would otherwise give L_min).
    if total <= 1:
        return l_max
    raw = l_min + (l_max - l_min) * (1 + math.cos(math.pi * t / total)) / 2
    return max(l_min, min(l_max, round(raw)))


def _load_host_config():
    """Load the adapter's stdlib-only host_config module without importing the Harbor agent."""
    import importlib.util

    path = pathlib.Path("/home/pangy/workspace/repos/penguin-harness-benchmark/agents/penguin_agent/host_config.py")
    spec = importlib.util.spec_from_file_location("kb_host_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_client(base_cls, model_spec: str, penguin_home: str | None, project_id: str):
    """The official optimizer client, resolving the model entry without the Harbor import."""

    class _Client(base_cls):
        def _resolve_host_entry(self) -> dict:
            hc = _load_host_config()
            entry = hc.read_model_entry(
                self.provider, self.model_id, root=self.penguin_home, project=self.project_id, require_key=True
            )
            base_url = str(entry.get("base_url") or "")
            if self.provider == "penguin-go" and (not base_url or base_url.rstrip("/").endswith("/api/v1")):
                base_url = "https://go.penguin.ooo/api/openai"
            elif not base_url:
                default_host = hc.PROVIDER_DEFAULT_HOSTS.get(self.provider)
                if default_host:
                    base_url = f"https://{default_host}/v1"
            return {
                "api_key": str(entry["api_key"]),
                "base_url": base_url,
                "client_type": str(entry.get("client_type") or ""),
                "model_id": self.model_id,
            }

    return _Client(model_spec, penguin_home=penguin_home, project_id=project_id)


def split_slow(doc: str) -> tuple[str, str]:
    m = re.search(rf"({re.escape(SLOW_START)}[\s\S]*?{re.escape(SLOW_END)})", doc)
    if not m:
        return doc.rstrip() + "\n", f"{SLOW_START}\n{SLOW_END}"
    return (doc[: m.start()] + doc[m.end():]).strip() + "\n", m.group(1)


def apply_edits(body: str, edits: list[dict], task_slugs: list[str]) -> tuple[str, list[dict], list[dict]]:
    """Apply localized add/replace/delete operations to the Skill body (slow block excluded)."""
    from official_rsi_engines import strip_task_identifiers_from_rule

    applied: list[dict] = []
    skipped: list[dict] = []
    text = body

    def clean(value: str) -> str:
        return strip_task_identifiers_from_rule(str(value or "").strip(), task_slugs)

    for edit in edits:
        op = str(edit.get("op") or "add").lower().strip()
        title = clean(edit.get("title") or "")
        rule = clean(edit.get("rule_markdown") or "")
        location = clean(edit.get("location") or "")
        old_text = clean(edit.get("old_text") or "")

        if op == "delete":
            if not title:
                skipped.append({"edit": edit, "reason": "delete without title"})
                continue
            pattern = re.compile(rf"\n*###\s*{re.escape(title)}[\s\S]*?(?=\n### |\n## |\Z)", re.IGNORECASE)
            new = pattern.sub("\n", text, count=1)
            if new == text:
                skipped.append({"edit": edit, "reason": "delete target not found"})
                continue
            text = new
            applied.append({"op": op, "title": title, "location": location, "rationale": edit.get("rationale")})
            continue

        if not rule:
            skipped.append({"edit": edit, "reason": "empty rule_markdown"})
            continue

        if op == "replace":
            if not old_text or old_text not in text:
                skipped.append({"edit": edit, "reason": "replace target not found"})
                continue
            text = text.replace(old_text, rule, 1)
            applied.append({"op": op, "title": title, "location": location, "rationale": edit.get("rationale")})
            continue

        # add: place the new rule at the end of the named section, else at the end of the body.
        chunk = rule if rule.lstrip().startswith("#") else f"### {title}\n{rule}"
        inserted = False
        anchor = re.sub(r"^#+\s*", "", location).strip()
        if anchor:
            m = re.search(rf"^(#+)\s*{re.escape(anchor)}.*$", text, re.MULTILINE | re.IGNORECASE)
            if m:
                level = len(m.group(1))
                rest = text[m.end():]
                nxt = re.search(rf"^#{{1,{level}}}\s", rest, re.MULTILINE)
                cut = m.end() + (nxt.start() if nxt else len(rest))
                text = text[:cut].rstrip() + f"\n\n{chunk}\n\n" + text[cut:]
                inserted = True
        if not inserted:
            text = text.rstrip() + f"\n\n{chunk}\n"
        applied.append({"op": "add", "title": title, "location": location, "rationale": edit.get("rationale")})

    return text, applied, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--total-steps", type=int, required=True)
    ap.add_argument("--current-skill", required=True)
    ap.add_argument("--evidence", action="append", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="penguin-go/deepseek-flash")
    ap.add_argument("--penguin-home", default=os.environ.get("PENGUIN_HOME"))
    ap.add_argument("--project-id", default="default_project")
    ap.add_argument("--meta-guidance", default=None)
    ap.add_argument("--failed-edits", default=None)
    ap.add_argument("--budget", type=int, default=None, help="override L_t (default: cosine schedule)")
    ap.add_argument("--dry-run-prompt", default=None, help="write the prompt and exit (no LLM call)")
    ap.add_argument("--reuse-reflection", default=None, help="re-apply an already recorded reflection (no LLM call)")
    ap.add_argument("--skill-version", default=None, help="bookkeeping: rewrite the Skill frontmatter version")
    args = ap.parse_args()

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    skill_doc = pathlib.Path(args.current_skill).read_text(encoding="utf-8")
    evidences = [build_evidence(pathlib.Path(p)) for p in args.evidence]

    l_t = args.budget if args.budget else cosine_budget(args.step, args.total_steps)
    meta = ""
    if args.meta_guidance and pathlib.Path(args.meta_guidance).is_file():
        meta = pathlib.Path(args.meta_guidance).read_text(encoding="utf-8")
    failed = []
    if args.failed_edits and pathlib.Path(args.failed_edits).is_file():
        failed = json.loads(pathlib.Path(args.failed_edits).read_text(encoding="utf-8"))

    successes = [e for e in evidences if e["group"] == "success"]
    failures = [e for e in evidences if e["group"] == "failure"]
    task_slugs = sorted({e["task"] for e in evidences})

    payload = {
        "step": args.step,
        "total_fast_steps_T": args.total_steps,
        "cosine_edit_budget_L_t": l_t,
        "current_skill_md": skill_doc,
        "successful_trajectories": successes,
        "failed_or_slow_trajectories": failures,
        "epoch_rejected_step_buffer": failed,
        "optimizer_meta_guidance": meta,
        "selection_rule": "the candidate must strictly beat the current accepted Skill on the fixed selection task set",
        "instructions": (
            f"Propose at most L_t={l_t} localized edits to the Skill. Failure corrections take "
            "priority; preserve behavior that already works. Merge duplicates and contradictions, "
            "drop task-specific advice, and rank by expected benefit supported by the transcripts. "
            "Every edit must carry: op (add|replace|delete), location (an existing Skill heading the "
            "rule belongs under, or the heading it replaces), title, rule_markdown (the exact text to "
            f"insert; for replace also give old_text copied verbatim from the Skill), rationale, and "
            "support (trial ids). Do not modify the protected slow-update block. Return JSON: "
            '{"failure_reflection": "...", "success_reflection": "...", "ranked_edits": '
            '[{"op": "add|replace|delete", "title": "...", "location": "...", "old_text": "...", '
            '"rule_markdown": "...", "rationale": "...", "support": ["trial-id"]}], '
            '"updated_meta_guidance": "..."}'
        ),
    }
    user_prompt = json.dumps(payload, indent=2)
    (out / "reflection_prompt.json").write_text(user_prompt, encoding="utf-8")

    if args.dry_run_prompt:
        pathlib.Path(args.dry_run_prompt).write_text(user_prompt, encoding="utf-8")
        print(f"prompt written to {args.dry_run_prompt} ({len(user_prompt)} chars)")
        return

    if args.reuse_reflection:
        reply = json.loads(pathlib.Path(args.reuse_reflection).read_text(encoding="utf-8"))
        usage = {"reused_from": args.reuse_reflection}
        calls = 0
    else:
        from official_rsi_engines import LLMOptimizerClient

        client = _make_client(LLMOptimizerClient, args.model, args.penguin_home, args.project_id)
        reply = client.complete_json(SYSTEM_PROMPT, user_prompt)
        usage = {
            "calls": client.calls,
            "input_tokens": client.total_input_tokens,
            "output_tokens": client.total_output_tokens,
            "model": args.model,
        }
        calls = client.calls
    (out / "reflection_and_merge.json").write_text(json.dumps(reply, indent=2) + "\n", encoding="utf-8")

    ranked = list(reply.get("ranked_edits") or [])
    chosen = ranked[:l_t]
    body, slow_block = split_slow(skill_doc)
    new_body, applied, skipped = apply_edits(body, chosen, task_slugs)
    if args.skill_version:
        new_body = re.sub(r"(?m)^version:\s*.*$", f"version: {args.skill_version}", new_body, count=1)
    candidate = f"{new_body.strip()}\n\n{slow_block}\n"
    (out / "candidate_SKILL.md").write_text(candidate, encoding="utf-8")
    (out / "patch_record.json").write_text(
        json.dumps(
            {
                "step": args.step,
                "cosine_edit_budget_L_t": l_t,
                "n_proposed": len(ranked),
                "n_applied": len(applied),
                "applied": applied,
                "skipped": skipped,
                "slow_block_preserved": slow_block.strip() in candidate,
                "optimizer_usage": usage,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "skill.diff").write_text(
        "".join(difflib.unified_diff(skill_doc.splitlines(True), candidate.splitlines(True),
                                     fromfile="SKILL.md (current)", tofile="SKILL.md (candidate)")),
        encoding="utf-8",
    )
    print(json.dumps({
        "L_t": l_t,
        "n_proposed": len(ranked),
        "n_applied": len(applied),
        "skipped": [s["reason"] for s in skipped],
        "optimizer_calls": calls,
        "prompt_chars": len(user_prompt),
    }, indent=1))


if __name__ == "__main__":
    main()
