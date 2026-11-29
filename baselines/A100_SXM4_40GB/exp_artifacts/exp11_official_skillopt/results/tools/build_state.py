#!/usr/bin/env python3
"""Build a deterministic Penguin `agent_state` tar for the KernelBench Harbor adapter.

The tar root holds the state files (`AGENTS.md`, `skills/<name>/SKILL.md`), matching the
adapter's `agent_state_tar` contract (it unpacks into `agents/<agent_id>/agent_state`).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import pathlib
import tarfile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents-md", required=True)
    ap.add_argument("--skill", default=None, help="SKILL.md path; omit for a skill-free state")
    ap.add_argument("--skill-name", default="kernelbench-optimization")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {"AGENTS.md": pathlib.Path(args.agents_md).read_bytes()}
    if args.skill:
        files[f"skills/{args.skill_name}/SKILL.md"] = pathlib.Path(args.skill).read_bytes()

    with tarfile.open(out, "w:gz") as tar:
        for name in sorted(files):
            data = files[name]
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))

    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    skill_sha = (
        hashlib.sha256(files[f"skills/{args.skill_name}/SKILL.md"]).hexdigest()
        if args.skill
        else None
    )
    print(f"state_tar={out}")
    print(f"state_sha256={digest}")
    print(f"skill_sha256={skill_sha}")
    print("members=" + ",".join(sorted(files)))


if __name__ == "__main__":
    main()
