---
name: kernelbench-optimization
description: "GPU kernel optimization workflow for KernelBench Level 1 operators on NVIDIA A100 (sm_80) / H100 (sm_90): inspect, classify the workload, implement one correct custom kernel, gate it, tune within a bounded budget, and finalize."
version: 2026.11.28.3
---

# KernelBench GPU Kernel Optimization (v0 — Initial Draft)

## Objective

Replace the reference PyTorch operator in `/workspace/model.py` (`class Model`) with a
custom CUDA / Triton implementation in `/workspace/model_new.py`
(`class ModelNew(nn.Module)`) that is numerically equivalent in fp32 and faster than
PyTorch eager on the active GPU. Keep `/workspace/model_new.py` valid at every step.

## 1. Inspect before writing code

- Run `kb-eval info` first: input shapes, dtypes, GPU name / SM count / L2 size, and the
  live eager reference latency.
- Read `/workspace/model.py` and work out what the operator must move:
  `elements x dtype bytes x (reads + writes)`. A single-pass elementwise, reduction or
  normalization over large tensors is memory-bound; matmul / convolution is compute-bound.
- State the target explicitly: memory-bound -> practical memory bandwidth ceiling;
  compute-bound -> achieved vs peak FLOPs for the operator's arithmetic intensity.

### Use the evaluation CLI as a documented black box
- Use the documented CLI commands (`kb-eval info/compile/check/bench`) as a black box. Do not spend turns reading or reverse-engineering `/usr/local/bin/kb-eval`, the static checker, timing internals, or installed framework source; inspect internals only when a documented command fails in a way you cannot resolve from its output.

## 2. Implement one correct kernel first

- Keep `ModelNew` self-contained and independent of `Model`: no high-level compute calls
  (`torch.matmul`, `F.*`, `nn.Linear`, `nn.Conv2d`, ...), no `try/except` fallback to
  PyTorch, no empty or `pass`-only bodies, no dtype downgrade (fp32 is required), and no
  work left on a non-default CUDA stream when `forward()` returns.
- Memory-bound elementwise work: 128-bit packed loads/stores when alignment and the element
  count allow, `__restrict__` pointers, grid-stride loop, explicit scalar tail, one thread
  handling several contiguous elements. Triton: power-of-two `BLOCK_SIZE`, `tl.load` with a
  mask for the tail, `tl.store` of the full block.
- Row-wise reductions and normalizations: one block (or warp) per row, vectorized loads,
  a single pass over the input where the math allows, and block/warp-level reduction
  primitives instead of global-memory scratch.

### Write the scored deliverable before tuning or tooling exploration
- **Deliverable first.** Immediately after `kb-eval info` and reading `/workspace/model.py`, write a minimal correct `ModelNew` to `/workspace/model_new.py` before any sweep, profiler harness, or source-code exploration. A missing or non-importable candidate file scores zero regardless of later measurements.

## 3. Gate, then measure

- `kb-eval compile /workspace/model_new.py --backend <cuda|triton>` compiles and runs the
  static anti-bypass check; `kb-eval check ...` verifies numerical correctness;
  `kb-eval bench ...` reports cold-cache latency, speedup and the estimated score.
- Never claim an improvement without a passing `check`. Fix compile or correctness failures
  before any performance work.

### Reserve the final turns for a gated deliverable
- Reserve the last two turns of the turn budget for a final `kb-eval compile`,
  `kb-eval check` and `kb-eval bench` on `/workspace/model_new.py`, and leave that file
  importable and correct. If the candidate is not yet gated when the checkpoint arrives,
  stop exploring and make it pass `check` before any further tuning.

## 4. Bounded tuning

- Make at most one small bounded sweep (a handful of variants, not a general autotuner)
  over block size, vector width, launch shape and unroll factor, measured with CUDA events
  in a single script; select by median latency. If the sweep script fails to compile, fix it
  at most once; otherwise stop sweeping and finalize the best gated candidate.
- Stop when the kernel is within a few percent of the measured ceiling, or when two
  consecutive measurements stop improving; finalize instead of exploring further.
- Add fast-math intrinsics only after correctness passes, and re-run `kb-eval check`
  afterwards.

## 5. Finalize

- Leave `/workspace/model_new.py` importable, correct and benchmarked, then report the kernel
  design, the measured latency / speedup and the remaining gap to the ceiling.

<!-- SLOW_UPDATE_START -->
<!-- SLOW_UPDATE_END -->
