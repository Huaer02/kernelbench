# PenguinHarness GitHub Issue & Pull Request Draft (Sanitized for Public Submission)

> **说明**：
> - **第 1 节**为脱敏后的专业 GitHub Issue 正文（严格遵循仓库 `.github/ISSUE_TEMPLATE/bug_report.yml` 模板，已去除所有本地绝对路径和业务信息），可直接复制提交到 [Prism-Shadow/penguin-harness Issues](https://github.com/Prism-Shadow/penguin-harness/issues/new/choose)。
> - **第 2 节**为已在远端仓库 `Huaer02/penguin-harness` 的 `fix/subagent-cross-task-status` 分支（Commit `f8af58bb0`）完成开发并通过两轮独立 Code Review 的 PR 正文（严格遵循 `.github/PULL_REQUEST_TEMPLATE.md`），可直接用于提交 PR：[Compare & Pull Request](https://github.com/Prism-Shadow/penguin-harness/compare/main...Huaer02:penguin-harness:fix/subagent-cross-task-status)。

---

## 1. GitHub Issue 正文（可直接复制提交）

### Title
`fix(web,core,server,trace): background subagent stays stuck in "running" state across later user tasks and subagent-prefixed handles fail on suffix-registered children`

---

### What happened / 问题描述

When delegating work to a background subagent (`run_subagent` with `run_in_background: true`, or a foreground/resumed subagent whose `input_subagent` follow-up round outlives `yield_time_ms`), two related defects occur across multi-turn conversations on latest `main` (`b96d53b83`):

1. **Agents panel / topology graph stays permanently stuck in "Running" state (`node.running === true`)**:
   - A background subagent is spawned in Task $T_1$.
   - While the subagent is working in the background (or before a follow-up round started via `input_subagent` finishes), the user sends one or more messages in the parent conversation (opening Task $T_2, T_3, \dots$).
   - When the subagent completes its round (`task_end` in the child trace) and the harness injects `[background_task_done]` (`kind: subagent, status: completed`) into the parent conversation in Task $T_2$ or $T_3$, the Agents panel and topology graph continue to show the subagent as **Running** (spinning status icon and running composer state) whenever the parent runtime is idle/unloaded or re-opened from history.
   - In addition, a foreground `run_subagent` call promoted at its soft deadline (`[subagent running with subagent_id ...]`), detached by the user (`[moved to the background by the user with subagent_id ...]`), or finished idle (`[subagent idle with subagent_id ...]`) and later revived by `input_subagent` (`[subagent still running with subagent_id ...]`, per [#1864](https://github.com/Prism-Shadow/penguin-harness/pull/1864)) is not matched by `BG_SUBAGENT_LAUNCH_RE` in `packages/web/src/features/chat/agent-topology.ts`.

2. **`input_subagent` fails to resolve `subagent-<suffix>` handles across suffix-registered and foreground-completed children**:
   - Since [#1766](https://github.com/Prism-Shadow/penguin-harness/pull/1766), `run_subagent` allocates the child's eight-character Session ID suffix (`<suffix>`) as its handle, while models and historical traces frequently pass `subagent-<suffix>` to `input_subagent`.
   - In `packages/core/src/environment/tools/subagent/session-manager.ts` (`releasedInfo` / `localTarget`) and `packages/server/src/runtime/session-manager.ts` (`resolveSubagent`), an address starting with `subagent-` only checks `this.registered.get(address)` / `child.alias === address`, failing to match a child registered or indexed under its bare eight-character `<suffix>`.
   - In `library/trace/src/trace-line-index.ts`, the `handle` regex only matches `subagent running(?: in background)?` and `moved to the background by the user` anchored at `\]$`, missing foreground-completed `run_subagent` outputs (`[subagent idle with subagent_id ...]`) and soft-deadline promotions followed by an `[subagent waiting for approval...]` hint.

---

### System info / 系统信息

```text
Version: v0.2.20 / main (b96d53b83)
Installed as: Desktop app & source checkout
OS: macOS (arm64) / Linux (x86_64)
```

---

### Steps to reproduce / 复现步骤

1. In a parent session, launch a background subagent in Task 1:
   `run_subagent({ prompt: "long task", run_in_background: true })` -> returns `[subagent running in background with subagent_id <id>; ...]`.
2. Before the background subagent finishes, send any plain user message in the parent session (starting Task 2).
3. Wait for the subagent to finish its round so `[background_task_done]` (`kind: subagent, id: <id>, status: completed`) is injected into the parent session (or start a follow-up round via `input_subagent` in Task 2 that yields `[subagent still running with subagent_id <id>]` and settles via `[background_task_done]` in Task 3).
4. Reload the conversation or inspect `extractTopology` / `extractTopologyForChild` once the runtime entry is idle/unloaded:
   - **Expected**: The subagent node in the Agents panel reads `running: false`.
   - **Actual**: `extractTopology` and `extractTopologyForChild` slice `model.items` to Task 1 (`items.slice(start, end)`) and pass only `slice` to `backgroundSubagentStates(slice)`. Because `[background_task_done]` landed in Task 2/3 (at index `>= end`), `backgroundSubagentStates` never sees the completion notice and leaves `node.running = true`.
5. Call `input_subagent({ subagent_id: "subagent-<8-char-suffix>", prompt: "follow up" })` on a child whose handle was recorded as `<8-char-suffix>` (or a child that finished inside its foreground `run_subagent` window):
   - **Expected**: Resolves and resumes the child session.
   - **Actual**: Fails with `[input_subagent error: unknown subagent_id subagent-<suffix> (no accessible subagent Session has this ID or suffix)]`.

---

### Error output / 报错信息

Sanitized trace excerpt:

```text
# Parent shard _001.jsonl:
L273: user_text (Task 2 begins)
L316: tool_call run_subagent (run_in_background: true)
L318: event_msg subagent pointer -> session-<timestamp>-7b23214d
L319: tool_call_output -> "[subagent running in background with subagent_id subagent-7b23214d; ...]"
L365: user_text (Task 3 begins while subagent is still running)
L397: user_text (sender: "harness") -> "[background_task_done]\n...\nkind: subagent\nid: subagent-7b23214d\nstatus: completed"
L447: tool_call input_subagent (subagent_id: "subagent-7b23214d", yield_time_ms: 180000)
L451: tool_call_output -> "...\n[subagent still running with subagent_id subagent-7b23214d]"
L459: user_text (Task 5 begins)
L483: user_text (sender: "harness") -> "[background_task_done]\n...\nkind: subagent\nid: subagent-7b23214d\nstatus: completed"

# Child trace session-<timestamp>-7b23214d_001.jsonl:
L725 (EOF): {"type":"event_msg","payload":{"type":"task_end"}}
```

---

### Others / 根因代码位置定位 (`main` @ `b96d53b83`)

1. **`packages/web/src/features/chat/agent-topology.ts`**:
   - `extractTopology` (lines 197–213) and `extractTopologyForChild` (lines 256–261) slice `model.items` to the single spawning Task `items.slice(start, end)`, and `extractFromSlice` (line 364) computes `backgroundSubagentStates(slice)` only over that slice rather than across `model.items`. Any `[background_task_done]` or `input_subagent` note in a later Task (`index >= end`) is ignored.
   - `BG_SUBAGENT_LAUNCH_RE` (line 265) and `backgroundSubagentStates` (line 287) only match `subagent running in background`, missing `subagent running with subagent_id` (soft-deadline promotion), `moved to the background by the user with subagent_id` (user detach), and `subagent idle with subagent_id` (foreground completion later revived by `input_subagent`).
   - `backgroundSubagentStates` (line 285) does not filter `tool_call` items by tool name (`run_subagent` / `input_subagent` / `kill_subagent`), allowing `exec_command` or `read_file` outputs that quote log lines to mutate subagent state.
2. **`library/trace/src/trace-line-index.ts` (lines 269–275)**:
   - The handle regex `/(?:^|\n)\[(?:subagent running(?: in background)?|moved to the background by the user) with subagent_id ([\w-]+);[^\n]*\]$/` misses `[subagent idle with subagent_id ...]` and fails when `approvalHint` follows the closing `]`, and is not gated on `run_subagent` `tool_call_id`s.
3. **`packages/server/src/runtime/session-manager.ts` (lines 1180–1183) & `packages/core/src/environment/tools/subagent/session-manager.ts` (lines 172–193)**:
   - `resolveSubagent`, `releasedInfo`, and `localTarget` do not normalize the `subagent-` prefix when matching against suffix-registered or live children.

---

## 2. Pull Request 正文（可直接复制提交）

### PR Title
`fix(web,core,server,trace): settle background subagents across tasks and resolve prefixed handles`

### PR Body

```markdown
## What this changes

Closes https://github.com/Prism-Shadow/penguin-harness/issues/1956

Settles and revives background subagents in the Agents panel when `[background_task_done]` notices or `input_subagent` follow-up rounds land in later user Tasks after the spawning Task, and resolves `subagent-`-prefixed handles against suffix-registered and foreground-completed child Sessions across `core`, `server`, and `library/trace`.

- **`packages/web/src/features/chat/agent-topology.ts`**:
  - Scans the full loaded item stream (`model.items` at the root level and `child.items` for nested spawns) in `backgroundSubagentStates` rather than only the single spawning Task slice `items.slice(start, end)`, so completions and `input_subagent` follow-up rounds in subsequent Tasks update the child's running state in both `extractTopology` and `extractTopologyForChild`.
  - Matches all four `run_subagent` handle forms (`subagent running in background`, soft-deadline `subagent running`, user-detached `moved to the background by the user`, and foreground `subagent idle`), reads only the trailing harness note on `run_subagent`, `input_subagent`, and legacy `kill_subagent` tool cards (ignoring unrelated tools such as `exec_command` and markers quoted earlier inside assistant text), and correlates normalized `subagent-` prefixes, unambiguous eight-character suffixes, and full Session IDs.
- **`library/trace/src/trace-line-index.ts`**:
  - Gates `kind: "handle"` entries on `tool_call_id`s belonging to `run_subagent` calls and matches the trailing handle note across background, soft-deadline (including those followed by an approval hint), user-detached, and foreground-idle outputs.
- **`packages/core/src/environment/tools/subagent/session-manager.ts` & `packages/server/src/runtime/session-manager.ts`**:
  - Normalizes the `subagent-` prefix in `releasedInfo`, `localTarget`, and `resolveSubagent` so `subagent-<suffix>` resolves owned suffix-registered and live children while preserving suffix-collision detection and parent-local scoping.

## Verification

- `@prismshadow/penguin-web`: `vitest run --coverage test/agent-topology.test.ts` — 50 passed (100% branch coverage on all added/modified lines in `src/features/chat/agent-topology.ts`), `typecheck` passed.
- `@prismshadow/penguin-core`: `vitest run --coverage test/subagent.test.ts test/background-execution.test.ts` — 74 passed (100% branch coverage on `releasedInfo` and `localTarget` in `src/environment/tools/subagent/session-manager.ts`), `typecheck` passed.
- `@prismshadow/penguin-server` & `@penguinharness/trace`: `vitest run test/trace-line-index.test.ts test/subagent-resume-history.test.ts test/session-subagents.test.ts` — 26 passed (100% branch coverage on the `resolveSubagent` filter in `src/runtime/session-manager.ts`), `typecheck` passed.
- `pnpm format:check`, `pnpm lint` (`oxlint`), `git diff --check`, and `node .agents/skills/penguin-harness-dev/reference/ai-slop/scan.mjs changelog/unreleased` — all clean (0 warnings, 0 errors, 0 slop signals).

## Checklist

- [x] Changelog entry pair under `changelog/unreleased/` — `2026-11-27-subagent-cross-task-status.md` and `2026-11-27-subagent-cross-task-status.zh.md`.
- [x] Docs updated where this changes documented behavior (restores documented `input_subagent` resume behavior).
- [x] No API key, bot token or other credential in the diff, the logs, or the screenshots.
```
