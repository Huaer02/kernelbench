---
name: kernelbench-optimization
description: "Reusable GPU kernel optimization Skill initialized by SkillAdam from execution feedback."
version: 2026.11.28.1
---

# KernelBench GPU Optimization Skill (SkillAdam Initialized)

# GPU Kernel Authoring Skill

## Purpose
Reusable workflow for implementing a PyTorch-equivalent module with a custom CUDA or Triton kernel in `/workspace/model_new.py`, validating it with `kb-eval`, and iterating toward correctness and speed without hardcoding task-specific values.

## Non-negotiables
- Derive all behavior from the reference source and runtime tensor metadata. Never hardcode shapes, seeds, outputs, tolerances, or expected values.
- Preserve dtype, device, layout, output shape, and `state_dict` compatibility.
- Correctness first. A compiled kernel that fails `kb-eval check` is not done. A correct kernel that is slower than eager is a candidate for optimization, not a final success unless constraints require it.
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

## 2. Choose the simplest viable kernel strategy
- Elementwise, activation, bias, and reduction-heavy epilogues: prefer a single fused Triton or CUDA pass. Minimize global-memory round trips.
- GEMM-like or convolution-like work: use tiled shared-memory kernels or implicit-GEMM formulations. Map output positions and output channels carefully, and reduce over the correct channel-kernel dimensions.
- Tensor-core paths: use WMMA or equivalent only after verifying fragment layout, synchronization, tail handling, and numeric tolerance. Do not assume tensor cores beat vendor libraries; benchmark them.
- If a custom kernel is much slower than eager, profile before adding complexity. Naive tiling often loses to cuDNN or cuBLAS.

## 3. Implement `/workspace/model_new.py` safely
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

## 7. Benchmark and optimize
- Run `bench` more than once if variance is high; inspect both mean and standard deviation.
- Compare `kernel_ms` against `ref_eager_ms`. If slower, identify whether time is spent in global-memory traffic, shared-memory conflicts, poor occupancy, excessive synchronization, or launch overhead.
- Optimize with coalesced loads/stores, vectorized access, larger register tiles, reduced shared-memory bank conflicts, asynchronous copies where supported, and epilogue fusion.
- For convolution-like kernels, verify that the tile mapping matches the actual tensor layout. Avoid mixing NHWC and NCHW assumptions.
- For Triton, use constexpr block sizes, masked loads/stores for tails, float32 accumulators where needed, and a narrow autotune space.
- Do not sacrifice correctness for speed. If an optimized path is fragile, keep a correct fallback and clearly report measured results.

## Final checklist
- `kb-eval info` inspected and hardware constraints recorded.
- `/workspace/model_new.py` imports cleanly and preserves `state_dict` compatibility.
- Small-shape and representative-shape probes pass with finite outputs.
- `kb-eval compile`, `check`, and `bench` have been run and outputs inspected.
- No hardcoded task-specific shapes, answers, or expected values.
- Final report states measured correctness and benchmark results, including any remaining slowdown or risk.
