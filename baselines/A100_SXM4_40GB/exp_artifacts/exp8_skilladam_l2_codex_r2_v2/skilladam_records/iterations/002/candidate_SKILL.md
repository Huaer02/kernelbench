---
name: kernelbench-optimization
description: "Reusable GPU kernel optimization Skill evolved by SkillAdam (iter 2)."
version: 2026.11.28.3
---

# GPU Kernel Authoring Skill

## Purpose
Reusable workflow for producing a PyTorch-equivalent module in `/workspace/model_new.py`, validating it with `kb-eval`, and iterating toward correctness and speed. Prefer the fastest correct implementation: vendor-backed PyTorch/cuDNN/cuBLAS operations are valid baselines where task constraints permit them, and custom CUDA/Triton kernels should be introduced only where they have a measured advantage or are required. Never hardcode task-specific values.

## Non-negotiables
- Derive all behavior from the reference source and runtime tensor metadata. Never hardcode shapes, seeds, outputs, tolerances, or expected values.
- Preserve dtype, device, layout, output shape, and `state_dict` compatibility.
- Correctness first. A compiled kernel that fails `kb-eval check` is not done. A correct kernel that is slower than the fastest verified correct implementation is not a final success unless the task explicitly requires that implementation.
- Establish a correct vendor-backed baseline in `ModelNew` before writing or committing to a custom kernel for standard convolution, GEMM, normalization, or other library-covered work. Run `kb-eval bench` on that baseline where task constraints permit vendor-backed ops, and record `kernel_ms` as the baseline to beat.
- Never finalize a custom kernel that is measurably slower than the fastest verified correct baseline. If a custom kernel is required by task constraints and remains slower, keep the fastest correct implementation available, report the measured slowdown, and document the fallback path considered. Do not submit a correct-but-slower custom kernel as the preferred result without that explicit justification.
- Keep `/workspace/model_new.py` importable and self-contained. Do not rely on interactive shell state.
- Report actual `kb-eval` metrics; do not claim speedup or correctness without verifier output.

## 1. Inspect hardware and environment first
Run and record:

```bash
kb-eval info
```

Capture GPU architecture, SM count, shared-memory limits, CUDA version, backend, and any warnings. Use these facts to choose tile sizes, shared-memory budgets, and whether tensor-core paths are appropriate.

Also inspect:
- Reference model source: operation order, parameter names, bias/activation placement, broadcasting, padding/stride/dilation, dtype assumptions.
- Runtime shapes and layouts: batch, channels, spatial dimensions, weight layout, non-contiguous inputs.
- Tolerance expectations: float32 versus TF32, acceptable absolute/relative error, NaN/Inf rejection.

## 2. Enforce the baseline-first decision gate
Before implementing any custom kernel, establish and measure the simplest correct vendor-backed implementation.

1. Build a correct `ModelNew` using PyTorch/cuDNN/cuBLAS-backed ops where task constraints permit.
2. Run `kb-eval check` and `kb-eval bench`; record the verified `kernel_ms`, correctness status, and speedup. This is `best_ms`.
3. Only then evaluate custom-kernel candidates. Write a custom CUDA/Triton kernel only when at least one is true: the task requires it; a small prototype has measured faster than `best_ms`; or the work is dominated by fusible elementwise/reduction/epilogue traffic and a custom pass can eliminate global-memory round trips.
4. If a candidate is not faster than `best_ms`, do not keep tuning it by default. Revert to `best_ms` and optimize the baseline through fusion, allocation reuse, layout improvements, or launch-overhead reduction. Return to custom design only if a new measured prototype beats `best_ms`.

- Convolution/GEMM caution: a naive or unpipelined WMMA/shared-memory implicit-GEMM kernel often loses badly to cuDNN/cuBLAS. Do not assume tensor cores guarantee speed. Use them only with a proven tiling/pipelining schedule, careful tail handling, and measured benefit over `best_ms`.
- Timebox exploration: if a custom kernel remains materially slower after bounded tuning, revert to the fastest correct baseline and optimize there rather than continuing to tune a losing design.

## 3. Implement `/workspace/model_new.py` safely
- Start with the simplest correct implementation, preferably vendor-backed where permitted, and verify it before replacing any section with a custom kernel.
- Keep the same module attribute and parameter names as the reference so `load_state_dict` works directly.
- In `forward`, call the compiled custom function and return a tensor with the exact expected shape, dtype, and device.
- Call `.contiguous()` on inputs and weights when the kernel requires dense layout. Do not silently assume contiguity.
- If caching transformed weights, invalidate the cache when shape or parameter version changes. Do not register duplicate parameters or mutate reference parameters accidentally.
- Allocate outputs with `torch.empty` or equivalent using the correct options and layout.
- For CUDA via `load_inline`, keep the CUDA source in one raw triple-quoted string with no nested triple quotes. Declare every exported function exactly in `cpp_sources`, and define it with the same signature in the CUDA source.
- Include required headers such as `<torch/extension.h>` and CUDA context headers when using `at::cuda::getCurrentCUDAStream()`.
- Use `extra_cuda_cflags=['-O3', '--use_fast_math']` only after checking numeric tolerance. Fast math can change activation or reduction accuracy.
- Handle tail blocks, partial tiles, empty dimensions, and boundary masks explicitly.

## 4. Avoid static-checker violations
Before running the verifier, check for these common failure modes:
- Python syntax errors, shell syntax accidentally embedded in Python, or undefined names in `model_new.py`.
- CUDA source containing Python-only constructs, unbalanced quotes, or unescaped string terminators.
- Mismatch between declared C++ function signatures and defined CUDA functions.
- Missing includes, missing namespace qualification, or unsupported host/device API calls.
- Returning a Python object instead of a tensor, or returning a tensor with wrong dtype/device/layout.
- Hidden reliance on global variables, fixed batch sizes, or fixed spatial dimensions.
- Failing to synchronize or check CUDA errors during local probes.

## 5. Correctness-first probe
Before the full benchmark, write a small deterministic probe using the public reference model and `ModelNew`:

```python
import torch
from model_new import ModelNew
from model import Model

torch.manual_seed(0)
init = ...  # same constructor arguments as reference
m = ModelNew(*init).cuda()
r = Model(*init).cuda()
r.load_state_dict(m.state_dict())
x = torch.randn(...).cuda()
y = m(x)
z = r(x)
torch.cuda.synchronize()
d = (y - z).abs()
print(d.max().item(), d.mean().item(), torch.isfinite(y).all().item())
print(torch.allclose(y, z, atol=..., rtol=...))
```

Test at least one small shape and one representative shape. Use multiple seeds where possible. Verify operation order exactly, including convolution bias, activation placement, extra bias broadcasting, and any repeated activation.

If the kernel compiles but is incorrect, inspect in this order:
- Output shape and dimension formulas.
- Weight layout and any cached permutation or reshape.
- Flattening order for batch, channel, and spatial indices.
- Boundary masks for padding, stride, and dilation.
- WMMA fragment row/column major assumptions and store layout.
- Accumulator initialization and epilogue order.
- Race conditions from missing or misplaced synchronization.

## 6. Verify with `kb-eval`
Run the verifier chain from `/workspace`:

```bash
kb-eval compile /workspace/model_new.py --backend cuda
kb-eval check /workspace/model_new.py --backend cuda
kb-eval bench /workspace/model_new.py --backend cuda
```

Inspect JSON fields such as `compiled`, `static_check_valid`, `correctness`, trial errors, `ref_eager_ms`, `kernel_ms`, and speedup. Fix compile or static errors before interpreting performance. Treat NaN/Inf or any failed trial as a correctness failure.

## 7. Benchmark, optimize, and roll back with discipline
- Run `bench` more than once if variance is high; inspect both mean and standard deviation.
- Maintain a known-good copy or recorded source of the fastest verified correct implementation (`best_ms`). After every candidate change, compare against `best_ms`, not only eager.
- Compare each candidate against both the eager reference and your own best correct baseline. If a structural change is slower than `best_ms` or regresses versus a previously verified schedule, revert immediately and keep only measured wins. Do not continue tuning a losing design without a new measured reason.
- For custom kernels, identify whether time is spent in global-memory traffic, shared-memory conflicts, poor occupancy, excessive synchronization, launch overhead, or missing async/pipelined scheduling. If those issues are present and the custom kernel is still slower than vendor-backed ops, prefer fallback.
- For convolution-like kernels, verify that the tile mapping matches the actual tensor layout. Avoid mixing NHWC and NCHW assumptions.
- For Triton, use constexpr block sizes, masked loads/stores for tails, float32 accumulators where needed, and a narrow autotune space.
- Do not sacrifice correctness for speed. If an optimized path is fragile, keep a correct fallback and clearly report measured results.
- Final selection: choose the fastest correct implementation that has passed `kb-eval check`. A custom kernel is not automatically better than a vendor-backed implementation. If the fastest correct implementation is vendor-backed, submit it; do not submit a slower custom kernel merely because it is custom.

## Final checklist
- `kb-eval info` inspected and hardware constraints recorded.
- `/workspace/model_new.py` imports cleanly and preserves `state_dict` compatibility.
- A correct vendor-backed baseline was measured first where task constraints permit, and its `kernel_ms`, correctness, and speedup were recorded as `best_ms`.
- Custom kernels have a measured advantage over `best_ms`, or the task explicitly requires a custom kernel and the slowdown plus fallback path are documented.
- If a custom kernel was slower than `best_ms` or regressed versus a prior schedule, the implementation was rolled back to the fastest verified correct version.
- Small-shape and representative-shape probes pass with finite outputs.
- `kb-eval compile`, `check`, and `bench` have been run and outputs inspected.
- No hardcoded task-specific shapes, answers, or expected values.
- Final report states measured correctness and benchmark results, including whether the final path is vendor-backed, custom, or hybrid, and any remaining slowdown or risk. The reported final path is the fastest correct implementation measured.
