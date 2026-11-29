---
name: kernelbench-optimization
description: "Baseline GPU kernel optimization workflow for NVIDIA A100 (sm_80) / H100 (sm_90) on KernelBench."
version: 2026.11.27.0
---

# KernelBench GPU Kernel Optimization Skill (v0 — Baseline)

1. Run `kb-eval info` first to inspect tensor shapes, data types, and reference PyTorch Eager latency on the active GPU.
2. Write custom GPU kernels in `/workspace/model_new.py` (`class ModelNew(nn.Module)`) using either inline CUDA C++ (`load_inline`) or Triton (`@triton.jit`).
3. Verify compilation and numerical correctness with `kb-eval compile` and `kb-eval check`, then benchmark with `kb-eval bench`.

## SkillOpt Fast-Update Rules (Step 1, L_t=4)

## Roofline Calibration (do this before any micro-optimization)
- Classify the operation first: elementwise/activation/reduction/layout ops are bandwidth-bound; matmul/conv/attention are compute-bound.
- For bandwidth-bound kernels, estimate the achieved fraction of peak HBM bandwidth from `kb-eval info` (bytes moved / measured kernel time vs. the GPU's peak). If you are already near the roofline, stop rewriting the kernel — remaining gains are noise-level.
- Once near the roofline, the only legitimate remaining wins are eliminating redundant memory traffic (fusing producer/consumer, avoiding extra intermediates, in-place where the reference semantics permit) or removing per-call host overhead.
- Report the roofline estimate alongside the measured speedup so the decision to stop is evidence-based, not fatigue-based.

## Overhead Isolation Protocol
When a measured forward pass looks slower than a standalone kernel microbenchmark, decompose it before changing the kernel:
1. Time the raw kernel/extension call with a preallocated output buffer.
2. Time output allocation alone (fresh empty-like allocation per call).
3. Time the full `ModelNew.forward` (module attribute lookups, dtype/shape dispatch, contiguity handling, extension lookup/caching).
4. Use CUDA events around each call with a cache-flush buffer zeroed before every timed iteration, take the median of many iterations, and warm up first.
- Optimize whichever component actually dominates. If allocation and dispatch are negligible, do not add buffer reuse or caching hacks — they add correctness risk (aliasing, stale results across calls) for no measurable gain.
- Keep the extension handle and any preallocated scratch buffers as lazily-initialized module state so repeated calls do not repeat import/compile/JIT lookup cost.

## Correctness Parity Sweep (run before declaring success)
The custom kernel must match the reference for every input the reference itself accepts. Sweep, at minimum:
- All floating-point dtypes the reference supports: 16-bit float, bfloat16, 32-bit float, and 64-bit float. If the fast path is specialized for a subset, add an explicit fallback (dispatch to a generic/`AT_DISPATCH_FLOATING_TYPES_AND2`-style path or call the reference op) for the remaining dtypes rather than silently returning wrong values.
- Degenerate and edge shapes: zero-element tensors, single-element tensors, size-1 dimensions, non-power-of-two lengths, and high-rank tensors.
- Non-contiguous inputs and broadcasted views: either handle strides in the kernel or make contiguity explicit before launch.
- Compare with exact equality for elementwise ops, and with the tolerance used by `kb-eval check` for reductions/matmul.
- Run `kb-eval compile` and `kb-eval check` right after the first working version, then re-run the sweep after any kernel edit; reserve the final turn for a full verification pass rather than a new optimization attempt.

## Interpreting Benchmark Noise
- Reference Eager latency is itself measured on a shared, thermally variable GPU. Compare the reference latency reported by `kb-eval info` with the one reported during `kb-eval bench`; if they differ by a few percent, the whole run has drifted.
- Treat differences below roughly a few percent between standalone microbenchmarks and harness numbers as clock/thermal/harness noise. Do not redesign the kernel to chase them.
- Always report speedup as a ratio measured within a single bench invocation, use medians over many flushed iterations, and discard the first iterations as warmup.
- If a change does not move the median beyond the observed noise band, revert it and keep the simpler, more robust implementation.

<!-- SLOW_UPDATE_START -->
## Consolidated Slow-Update Guidance
- Keep `nn.Parameter` names and shapes aligned with `Model` so state dicts load cleanly across verification seeds.
<!-- SLOW_UPDATE_END -->
