---
name: kernelbench-optimization
description: "Baseline GPU kernel optimization workflow for NVIDIA A100 (sm_80) / H100 (sm_90) on KernelBench."
version: 2026.11.27.0
---

# KernelBench GPU Kernel Optimization Skill (v0 — Baseline)

1. Run `kb-eval info` first to inspect tensor shapes, data types, and reference PyTorch Eager latency on the active GPU.
2. Write custom GPU kernels in `/workspace/model_new.py` (`class ModelNew(nn.Module)`) using either inline CUDA C++ (`load_inline`) or Triton (`@triton.jit`).
3. Verify compilation and numerical correctness with `kb-eval compile` and `kb-eval check`, then benchmark with `kb-eval bench`.

## SkillOpt Fast-Update Rules (Step 1, L_t=3)

### Roofline and bandwidth-ceiling gate before tuning
Before deep tuning, classify the reference workload as compute-bound or memory-bound. For memory-bound pointwise/activation patterns, benchmark a pure copy kernel that moves the same bytes and treat its latency as the practical ceiling. If the candidate is within a few percent of that ceiling or of eager, stop tuning and finalize; do not spend turns chasing large speedups from an unfusible standalone memory-bound operation.

### Bounded single-script autotune and turn-budget discipline
Implement one correct vectorized kernel first. Then run at most one bounded sweep over block size, vector width, exact-grid versus grid-stride launch, and optional cache policy in a single standalone timing script using CUDA events with L2 flushing. Select by median latency, confirm numerical correctness, run the standard compile/check/bench commands, and finalize. Avoid inspecting evaluator internals or launching repeated manual sweeps after measurements stop improving.

### Packed coalesced accesses for streaming elementwise kernels
For memory-bound elementwise kernels, prefer 128-bit packed loads/stores when alignment and element count allow, use `__restrict__` pointers, handle scalar tails explicitly, and use grid-stride loops for shape robustness. Include a copy-kernel baseline in the same sweep to quantify non-memory overhead. Apply fast-math intrinsics only after correctness is established, and avoid shared memory, atomics, or cache hints for pure streaming unless measured to help.

<!-- SLOW_UPDATE_START -->
## Consolidated Slow-Update Guidance
- Keep `nn.Parameter` names and shapes aligned with `Model` so state dicts load cleanly across verification seeds.
<!-- SLOW_UPDATE_END -->
