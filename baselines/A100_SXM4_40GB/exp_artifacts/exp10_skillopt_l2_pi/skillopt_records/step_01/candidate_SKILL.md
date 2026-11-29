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

## Correctness-first staged workflow
- Before writing any custom CUDA/Triton kernel, implement a minimal correct `ModelNew` using PyTorch ops (e.g., `F.conv_transpose2d` plus elementwise ops) and run `kb-eval compile` then `kb-eval check` until it passes.
- Only after a passing baseline, replace one submodule at a time with a custom kernel; after each replacement re-run `kb-eval compile` and `kb-eval check`.
- Never run `kb-eval bench` until `kb-eval check` passes. If a custom kernel fails check, revert to the last passing version and isolate the failing transformation.
- If the check log is empty or ambiguous, run a direct numerical sanity test comparing `ModelNew` output to `Model` output on random inputs with matching shapes/dtypes and report max abs/rel error.

## Transposed-convolution custom-kernel safety
- For `ConvTranspose2d` with stride > 1, output pixels partition by the parity of `(oh + padding) mod stride` and `(ow + padding) mod stride`; each parity class receives a different subset of kernel taps. Do not hand-code this mapping without an assertion.
- Build the packed-weight layout programmatically and validate it against `torch.nn.functional.conv_transpose2d` on a small random tensor (one batch, small spatial size) for every parity class before launching the full kernel.
- Validate output addressing with a simple contiguous store first; only then add strides, vectorization, or wmma tile stores.
- Check that bias terms (conv bias and any extra bias) are added in the correct order relative to the fused elementwise chain.

## Safe algebraic fusion of clamp/scale chains
- For a chain `clamp(x, 0, 1) -> *s -> clamp(0, 1) -> /s`, simplify only when `s > 0`: the result equals `clamp(x, 0, min(1, 1/s))`. If `s` can be zero or negative, keep the exact operation order.
- Compute simplified bounds on the host or as a compile-time constant; verify the fused epilogue against the unfused reference on random inputs that include negative values, zero, and values above the clamp bounds.
- When in doubt, keep the exact sequence of clamp/multiply/divide operations; a wrong algebraic fusion is a correctness failure, not an optimization.

## Custom-kernel correctness debugging protocol
- If a custom kernel fails `kb-eval check`, bisect: first disable the fused epilogue and compare the raw convolution against `F.conv_transpose2d`; then add bias, clamp, scale, and divide one stage at a time, checking after each stage.
- Compare intermediate tensors stage by stage using `torch.allclose` with a documented tolerance; print max absolute and relative error and the index of the worst element.
- Verify dtype, device, contiguity, and output layout (NCHW vs NHWC) between the custom kernel and the reference; ensure `ModelNew` parameter names and shapes match `Model` so state dicts load cleanly.
- Use deterministic small inputs (fixed seed) for debugging, and only switch to full-size random inputs after the small case matches.

<!-- SLOW_UPDATE_START -->
## Consolidated Slow-Update Guidance
- Keep `nn.Parameter` names and shapes aligned with `Model` so state dicts load cleanly across verification seeds.
<!-- SLOW_UPDATE_END -->
