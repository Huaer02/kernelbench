---
name: kernelbench-optimization
description: "GPU kernel optimization workflow for KernelBench Level 1 operators on NVIDIA A100 (sm_80) / H100 (sm_90): inspect, classify the workload, implement one correct custom kernel, gate it, tune within a bounded budget, and finalize."
version: 2026.11.28.1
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

## 3. Gate, then measure

- `kb-eval compile /workspace/model_new.py --backend <cuda|triton>` compiles and runs the
  static anti-bypass check; `kb-eval check ...` verifies numerical correctness;
  `kb-eval bench ...` reports cold-cache latency, speedup and the estimated score.
- Never claim an improvement without a passing `check`. Fix compile or correctness failures
  before any performance work.

## 4. Bounded tuning

- Make at most one bounded sweep over block size, vector width, launch shape and unroll
  factor, driven by a plain Python loop over explicit parameter tuples; either edit the
  candidate and re-run `kb-eval compile` / `kb-eval bench` per point, or dispatch variants
  from one small script. Do not synthesize kernel source with nested preprocessor macros or
  generated code strings — silent expansion breakage burns turns; use explicit template
  arguments or a hand-written dispatch table. Select by median latency.
- Keep every sweep iteration end-to-end runnable: if a sweep script fails to build or run,
  repair it at most once, then abandon it and continue tuning against the last passing
  `model_new.py`.
- Stop when the kernel is within a few percent of the measured ceiling, or when two
  consecutive measurements stop improving; finalize instead of exploring further.
- Add fast-math intrinsics only after correctness passes, and re-run `kb-eval check`
  afterwards.

## 5. Finalize

- Leave `/workspace/model_new.py` importable, correct and benchmarked, then report the kernel
  design, the measured latency / speedup and the remaining gap to the ceiling.

### Time-boxed inspection and an early, always-present candidate file
- Time-box inspection: `kb-eval info` plus reading `/workspace/model.py` is enough to
  classify the operator. Do not spend turns reading harness/grader sources (`kb-eval`, the
  `kernelbench` package, the static checker, timing utilities) — they describe the scoring
  machinery, not the operator.
- Write `/workspace/model_new.py` as soon as the input shapes, dtypes and math are known,
  then run `kb-eval compile` and `kb-eval check` on it. A missing or unverified candidate
  file scores zero regardless of how much was learned; never end a turn sequence without a
  written, importable `model_new.py` in the workspace.
- Milestone: the candidate must exist and pass `kb-eval check` before any tuning work, and
  well before the turn budget runs out. If it does not pass yet, stop exploring and ship the
  simplest correct kernel (single-pass vectorized elementwise, or one block per row) first.
- Measure with `kb-eval bench` against `/workspace/model_new.py`. Build a private sweep
  script only after a passing check, keep it to one file runnable in a single call, and reuse
  the model's own inputs instead of allocating extra reference-sized GPU tensors — large
  operators can exhaust device memory.

<!-- SLOW_UPDATE_START -->
<!-- SLOW_UPDATE_END -->
