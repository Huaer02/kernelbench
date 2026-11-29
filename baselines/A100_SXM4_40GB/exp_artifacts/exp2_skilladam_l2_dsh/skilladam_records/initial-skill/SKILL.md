---
name: kernelbench-optimization
description: "Reusable GPU kernel optimization Skill initialized by SkillAdam from execution feedback."
version: 2026.11.27.1
---

# KernelBench GPU Optimization Skill (SkillAdam Initialized)

# Skill: Custom GPU Kernel Authoring and Validation for Model Replacement

## Purpose
Reusable procedure for replacing a PyTorch model forward with a custom Triton or CUDA kernel in `/workspace/model_new.py`, then validating with `kb-eval`. Use when speedup is needed and the reference is a small set of tensor operations.

## Hard rules
- Only edit `/workspace/model_new.py` and scratch files under `/workspace`.
- Preserve the public `Model` class name, constructor signature, parameter names, and output contract.
- The final forward must execute the custom kernel for the core computation; do not ship a silent PyTorch fallback for that op if the checker forbids it.
- Never hardcode task-specific shapes, answers, or test values. Derive all dims from inputs and weights.
- Do not use `eval`, `exec`, `subprocess`, network, or file I/O in `model_new.py`.
- Keep module import side-effect free and fast; avoid compilation or GPU work at import if possible.

## 1. Inspect hardware and toolchain
Run:
```
kb-eval info
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'
python -c 'import triton; print(triton.__version__)'
which nvcc && nvcc --version
```
Record GPU architecture, shared-memory limits, CUDA/Triton versions, and whether `nvcc` exists. This determines tile sizes, `num_stages`, TF32 support, and whether CUDA C++ is a viable fallback.

## 2. Establish a baseline before optimizing
Create a minimal `model_new.py` that compiles and runs through the harness. Prefer a trivial custom kernel such as copy or elementwise add over a pure PyTorch forward, because the static checker may reject PyTorch core ops. Verify the wrapper, imports, and launch path end-to-end:
```
kb-eval compile
kb-eval check
kb-eval bench
```
If the baseline fails, fix environment and wrapper issues before writing the real kernel.

## 3. Wrapper skeleton
Keep the reference interface and launch only the custom kernel:
```python
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _kernel(x_ptr, w_ptr, out_ptr, M, N, K, ...):
    ...

class Model(nn.Module):
    def __init__(self, ...):
        super().__init__()
        # same submodules and parameters as reference

    def forward(self, x):
        # normalize layout, allocate output, launch kernel, return out
        return out
```
Validate shapes and strides on the host. Make tensors contiguous only when needed. Allocate outputs with the expected dtype and device.

## 4. Kernel implementation checklist
- Use `tl.cdiv` for grids and masks for non-divisible dimensions.
- Use int64 pointer offsets when element counts can exceed 2^31.
- Fuse epilogue operations such as bias, scale, residual, or activation into the kernel.
- For matmul-like kernels, start conservative: `BLOCK_M`/`BLOCK_N` around 64-128, `BLOCK_K` around 32-64, `num_warps` 4-8, `num_stages` 2-3. Increase one knob at a time.
- Use grouped program-id ordering for L2 reuse on large matmuls.
- Choose `input_precision` according to tolerance: `tf32` for speed if allowed, `ieee` or fp32 for strict correctness.
- Check register spills and shared memory after compilation if APIs are available.
- Avoid Python loops over tensor elements and avoid `.item()` in forward.

## 5. Handling segfaults and rc -11
A process that exits with signal 11 immediately after launch is not a performance result. Stop sweeping configs.
1. Reproduce with one config in an isolated subprocess and a timeout.
2. Set `CUDA_LAUNCH_BLOCKING=1` to surface asynchronous errors.
3. Reduce to smallest shape, one program, `num_stages=1`, `num_warps=4`, and a minimal tile.
4. Verify a trivial Triton kernel works on the machine. If it also segfaults, suspect Triton/toolchain/GPU compatibility and switch to CUDA C++.
5. Incrementally add features: load, dot, epilogue, masks, then increase tiles.
6. If available, run `compute-sanitizer --tool memcheck python ...` or inspect compiled kernel metadata such as `n_regs`, `n_spills`, and shared memory.
Common causes: shared-memory over-allocation, too many pipeline stages, invalid pointer arithmetic, unsupported precision or instruction, launch configuration exceeding limits, or a compiler/runtime mismatch.

## 6. Static checker avoidance
- Read the checker contract from the task or `kb-eval` output; run `kb-eval compile` early and often.
- Ensure `Model.forward` calls the custom kernel; remove dead PyTorch fallback paths for the core op if prohibited.
- Do not import the reference solution, test data, or harness internals.
- Do not monkeypatch PyTorch or Triton or mutate global state.
- Keep deterministic behavior; no random or time-dependent logic.
- Avoid banned high-level ops in forward, such as direct matmul or linear calls, when the checker requires a custom kernel.
- Return the exact expected dtype, shape, and device.
- Do not add required constructor arguments or rename parameters.

## 7. Verification loop
Use the harness in this order:
```
kb-eval compile   # syntax, static checks, extension or kernel compile
kb-eval check     # correctness against reference
kb-eval bench     # performance and speedup
```
Do not tune until `check` passes. If `compile` fails, fix the first error and rerun. If `check` fails, compare on a tiny shape and inspect maximum absolute or relative error before scaling up. If `bench` crashes, isolate the kernel as in section 5.

## 8. Performance tuning
- Correctness first; then warm up and time with CUDA events, not wall clock.
- Sweep a small principled grid; one process per risky config and stop on the first crash.
- Fuse adjacent elementwise operations into the kernel epilogue to avoid extra global-memory passes.
- Prefer fewer, larger, well-vectorized loads; keep the last dimension contiguous.
- Balance occupancy and tile size; watch spills and shared memory.
- For matmul-like kernels, grouped ordering, appropriate `num_stages`, and TF32 can matter, but only after a correct baseline.

## 9. CUDA C++ fallback
If Triton is unstable, replace the kernel with a CUDA extension compiled via `torch.utils.cpp_extension.load` or `load_inline`, or use a prebuilt `.cu` file. Use `-O3`, check `nvcc` architecture flags against the GPU capability, and keep the same `Model` wrapper and launch contract. Compile once and cache; avoid recompiling on every forward. Keep extension sources in `/workspace` and ensure `kb-eval compile` can see them.

## Final checklist
- [ ] `kb-eval info` inspected and recorded.
- [ ] Minimal custom-kernel baseline passes `compile`, `check`, and `bench`.
- [ ] No segfault on a single conservative launch config.
- [ ] Kernel handles arbitrary shapes via masks and runtime dims.
- [ ] `Model` signature, parameters, and output contract preserved.
- [ ] Final forward uses the custom kernel and no forbidden fallback.
- [ ] `kb-eval compile`, `kb-eval check`, and `kb-eval bench` all pass.
- [ ] No task-specific names, case IDs, or hardcoded answers.
