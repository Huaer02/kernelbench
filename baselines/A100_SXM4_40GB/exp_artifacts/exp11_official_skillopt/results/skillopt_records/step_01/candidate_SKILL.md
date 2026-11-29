---
name: kernelbench-optimization
description: "GPU kernel optimization workflow for KernelBench Level 1 operators on NVIDIA A100 (sm_80) / H100 (sm_90): inspect, classify the workload, implement one correct custom kernel, gate it, tune within a bounded budget, and finalize."
version: 2026.11.28.2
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

### Use the CLI as documented; do not reverse-engineer the harness
**Use the CLI as documented; do not reverse-engineer the harness.** Limit environment inspection to `kb-eval info`, `kb-eval --help`, reading `/workspace/model.py`, and at most one targeted command-behavior probe. Do not spend turns reading installed harness/scoring source under `/opt` or inspecting private checker internals; those turns are better spent producing and gating a candidate.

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

### Produce a candidate before optimizing
**Produce a candidate before optimizing.** After `kb-eval info` and reading `/workspace/model.py`, write the simplest correct `/workspace/model_new.py` and run `kb-eval compile` / `check` on it before building any separate tuning harness or experiment script. From then on, edit that file in place so a valid candidate always exists.

## 3. Gate, then measure

- `kb-eval compile /workspace/model_new.py --backend <cuda|triton>` compiles and runs the
  static anti-bypass check; `kb-eval check ...` verifies numerical correctness;
  `kb-eval bench ...` reports cold-cache latency, speedup and the estimated score.
- Never claim an improvement without a passing `check`. Fix compile or correctness failures
  before any performance work.

### Keep turn-budget checkpoints
**Keep turn-budget checkpoints.** Track requests against the available turn budget. At about the first third of the budget, `/workspace/model_new.py` must exist and have had at least one `kb-eval compile` attempt; if not, stop exploration and write the simplest correct implementation. Reserve the final turns for `kb-eval check`, `kb-eval bench`, and finalizing rather than starting new experiments.

## 4. Bounded tuning

- Make at most one bounded sweep over block size, vector width, launch shape and unroll
  factor, measured with CUDA events in a single script; select by median latency.
- Stop when the kernel is within a few percent of the measured ceiling, or when two
  consecutive measurements stop improving; finalize instead of exploring further.
- Add fast-math intrinsics only after correctness passes, and re-run `kb-eval check`
  afterwards.

### Tune only after correctness, with simple sweeps
**Tune only after correctness, with simple sweeps.** Run a bounded sweep only after `kb-eval check` passes on `/workspace/model_new.py`. Prefer a small number of explicit variants over large macro-generated or templated harnesses; if a sweep script fails to compile or OOMs, fix it at most once, then fall back to the simplest correct kernel and finalize. Release intermediate tensors and avoid holding multiple full-size candidate/reference outputs at once.

## 5. Finalize

- Leave `/workspace/model_new.py` importable, correct and benchmarked, then report the kernel
  design, the measured latency / speedup and the remaining gap to the ceiling.

<!-- SLOW_UPDATE_START -->
<!-- SLOW_UPDATE_END -->
