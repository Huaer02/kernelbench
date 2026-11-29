---
name: kernelbench-optimization
description: "Reusable GPU kernel optimization Skill evolved by SkillAdam (iter 1)."
version: 2026.11.27.2
---

---
name: kernelbench-optimization
description: "Reusable GPU kernel optimization Skill maintained by SkillAdam from execution feedback."
version: 2026.11.27.2
---

# KernelBench GPU Optimization Skill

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
- **One crash = stop.** A signal 11 / `rc -11` on a single config is a family-level verdict, not a data point. Never launch a second config of the same family before §5 triage clears it.
- **Smoke ladder before sweep.** Run §4a once per session/container. A tuning sweep is only legal after rung 3 of the ladder passes.
- **Switch toolchains, not configs.** If `tl.dot` dies on trivial inputs, the answer is the CUDA C++ path in §9 in the same turn — not another tile size, warp count, or precision flag.
- **Budget the sweep.** At most 6 configs per sweep, one isolated subprocess each, timeout enforced, abort on first crash (§8).

## 1. Inspect hardware and toolchain
Run:
```
kb-eval info
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'
python -c 'import triton; print(triton.__version__)'
which nvcc && nvcc --version
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
```
Record GPU architecture, shared-memory limits, CUDA/Triton versions, **driver version**, and whether `nvcc` exists. This determines tile sizes, `num_stages`, TF32 support, whether CUDA C++ is a viable fallback, and whether a Triton/driver mismatch is plausible before you ever launch.

## 2. Establish a baseline before optimizing
Create a minimal `model_new.py` that compiles and runs through the harness. Prefer a trivial kernel of the **same family you intend to ship** (copy or elementwise add for a likely-shippable Triton path) over a pure PyTorch forward, because the static checker may reject PyTorch core ops. Verify the wrapper, imports, and launch path end-to-end:
```
kb-eval compile
kb-eval check
kb-eval bench
```
If the baseline fails, fix environment and wrapper issues before writing the real kernel. If the baseline itself crashes on a `tl.dot` kernel, that is already the §4a/§5 signal — do not proceed to real kernels.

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
- **Derive the epilogue algebra on the host first.** Read the reference forward, then fold chains of elementwise ops applied to the same tensor into one expression inside the kernel. If the reference clones the op result, scales one copy, and adds both back, that collapses to a single multiply whose coefficient is computed from the module attribute at runtime — never hardcoded, never emitted as extra global-memory passes.
- Use `tl.cdiv` for grids and masks for non-divisible dimensions.
- Use int64 pointer offsets when element counts can exceed 2^31.
- Fuse epilogue operations such as bias, scale, residual, or activation into the kernel.
- For matmul-like kernels, start conservative: `BLOCK_M`/`BLOCK_N` around 64-128, `BLOCK_K` around 32-64, `num_warps` 4-8, `num_stages` 2-3. Increase one knob at a time.
- Use grouped program-id ordering for L2 reuse on large matmuls.
- Choose `input_precision` according to tolerance: `tf32` for speed if allowed, `ieee` or fp32 for strict correctness.
- Check register spills and shared memory after compilation if APIs are available.
- Avoid Python loops over tensor elements and avoid `.item()` in forward.

## 4a. Pre-sweep smoke ladder (costs one turn, saves the run)
Each rung runs in its own subprocess with a timeout, `CUDA_LAUNCH_BLOCKING=1`, and a print **before and after** the launch so a fault is attributable to a specific rung:
1. **Torch only:** small `torch.rand` matmul on `cuda`, `.cpu()`, print `ok`. Confirms CUDA context, driver, and cuBLAS.
2. **Triton elementwise:** a copy/add kernel over ~1024 elements. Confirms Triton runtime, JIT, and the launch path.
3. **Triton dot, trivial:** one program, `tl.dot` on dense 16x16 @ 16x16, no masks, `num_warps=4`, `num_stages=1`. Confirms the tensor-core codegen path.
4. **Triton dot, production tile:** one program at the intended tile, `num_stages=1`.

| Fails at rung | Meaning | Action |
|---|---|---|
| 1 | GPU / context / driver problem | Do not tune. Report status; retry after a trivial CUDA C++ kernel to separate Torch from device. |
| 2 | Triton runtime or JIT broken | §9 CUDA C++ immediately. |
| 3 | `tl.dot` / tensor-core codegen broken | §9 CUDA C++ immediately. Do not try other tiles, warps, stages, or `input_precision`. |
| 4 | Tile or resource bug in your kernel | Shrink to rung 3's config; re-add mask → load → dot → epilogue → larger tile one at a time (§5). |

Cache hygiene before declaring the toolchain broken: kill stray workers, remove `~/.triton/cache`, point `TRITON_CACHE_DIR` at a fresh `/workspace` directory, retry rung 3 once. If it still dies, it is broken — stop investigating.

## 5. Crash triage (signal 11 / `rc -11`)
A process killed by signal 11 is a crash, never a performance result. Execute this order **once**:
1. Locate the death point: output ending exactly at the pre-launch print means the fault is in launch / codegen / module load, not in your indexing math.
2. Re-run one config in one subprocess with `CUDA_LAUNCH_BLOCKING=1` and a timeout.
3. Run the §4a ladder top to bottom. The first failing rung names the culprit; take its action and stop investigating elsewhere.
4. If the culprit is Triton itself (`tl.dot` dies even at 16x16x16), switch to §9 in the same turn. Do not spend further turns on Triton flags or env vars.
5. Only if the culprit is your own kernel: reduce to one program, `num_stages=1`, `num_warps=4`, smallest tile, then reintroduce mask, load, dot, epilogue, larger tile — one change per run.
6. If available, run `compute-sanitizer --tool memcheck` on the reduced case and inspect compiled metadata (`n_regs`, `n_spills`, shared memory).
Common causes: shared-memory over-allocation, too many pipeline stages, invalid pointer arithmetic (int32 overflow on large tensors), unsupported precision or instruction for the arch, launch config over limits, Triton/ptxas/driver mismatch.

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
Do not tune until `check` passes. If `compile` fails, fix the first error and rerun. If the kernel crashes, you are in §5, not here. If `check` fails, compare on a tiny shape and inspect maximum absolute or relative error before scaling up.

## 8. Performance tuning (budgeted)
- Correctness first; then warm up and time with CUDA events, not wall clock.
- Sweep **at most 6 configs per sweep**, one isolated subprocess each with a timeout. **Abort the sweep on the first crash** and go to §4a/§5.
- If two consecutive configs crash identically, the family is broken: change family (CUDA C++, or a dot-free formulation), do not change knobs.
- Persist every config, crash, and timing to a scratch JSON ledger so later turns never re-run dead configs.
- Fuse adjacent elementwise ops into the kernel epilogue to avoid extra global-memory passes.
- Prefer fewer, larger, well-vectorized loads; keep the last dimension contiguous.
- Balance occupancy and tile size; watch spills and shared memory.
- For matmul-like kernels, grouped ordering, appropriate `num_stages`, and TF32 matter only after a correct, fast, crash-free baseline exists.

## 9. CUDA C++ fallback (default rescue path)
Use when §4a rung 2, 3, or 4 fails, or when Triton is otherwise unusable and `nvcc` was confirmed in §1. Correctness-first tiled kernel with a fused epilogue — adapt dims and epilogue terms:
```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

template <int BM, int BN, int BK>
__global__ void gemm_epilogue(const float* __restrict__ A, const float* __restrict__ B,
                              float* __restrict__ C, int M, int N, int K,
                              float alpha, float beta) {
  __shared__ float As[BM][BK];
  __shared__ float Bs[BK][BN];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * BM + ty;
  const int col = blockIdx.x * BN + tx;
  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += BK) {
    As[ty][tx] = (row < M && k0 + tx < K) ? A[(long)row * K + k0 + tx] : 0.f;
    Bs[ty][tx] = (col < N && k0 + ty < K) ? B[(long)(k0 + ty) * N + col] : 0.f;
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < BK; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  if (row < M && col < N) C[(long)row * N + col] = acc * alpha + beta * acc;
}

torch::Tensor gemm(torch::Tensor A, torch::Tensor B, double alpha, double beta) {
  TORCH_CHECK(A.is_cuda() && B.is_cuda(), "cuda tensors required");
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.size(1) == B.size(0), "shape mismatch");
  A = A.contiguous(); B = B.contiguous();
  auto C = torch::empty({A.size(0), B.size(1)}, A.options());
  const int M = A.size(0), K = A.size(1), N = B.size(1);
  constexpr int BM = 32, BN = 32, BK = 32;
  dim3 block(BN, BM);
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  gemm_epilogue<BM, BN, BK><<<grid, block>>>(
      A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
      M, N, K, (float)alpha, (float)beta);
  return C;
}
"""

_mod = load_inline(
    name="fused_kernel_v1",          # bump on every source change
    cpp_sources="torch::Tensor gemm(torch::Tensor, torch::Tensor, double, double);",
    cuda_sources=_SRC,
    functions=["gemm"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)
```
Rules:
- `alpha`/`beta` are epilogue coefficients **derived on the host from the reference algebra** at runtime (a clone + scale + add-back collapses to one multiply by `scale + 1`). Never hardcode numbers, shapes, or thresholds.
- Use `(long)`/`long long` index math wherever element counts can exceed 2^31.
- Bump `name=` on every source edit; `load_inline` caches by name and will silently reuse a stale binary.
- Set `TORCH_CUDA_ARCH_LIST` from the capability recorded in §1 if default arch flags misfire.
- Build once at import or first `__init__`, never per forward; keep sources under `/workspace` visible to `kb-eval compile`.
- This simple version is a correctness anchor, not a fast kernel. After `check` passes, add register tiling (each thread computes a TM x TN patch: `BM = TM*blockDim.y`, `BN = TN*blockDim.x`, `float acc[TM][TN]`) and optional double buffering, then re-bench.
- If the checker forbids `load_inline`/`cpp_extension` at runtime, precompile and import the built module instead, or revisit Triton with a dot-free formulation.

## Final checklist
- [ ] `kb-eval info` inspected and recorded (arch, CUDA/Triton versions, driver, `nvcc`).
- [ ] §4a smoke ladder run; any failing rung has an explicit action taken from its decision table.
- [ ] No config sweep started before the smoke ladder passed.
- [ ] One investigation per crash; zero repeated identical-crash configs.
- [ ] Minimal custom-kernel baseline passes `compile`, `check`, and `bench`.
- [ ] Kernel handles arbitrary shapes via masks and runtime dims; index math is 64-bit safe.
- [ ] Epilogue coefficients derived from the reference algebra at runtime, not hardcoded.
- [ ] `Model` signature, parameters, and output contract preserved.
- [ ] Final forward uses the custom kernel and no forbidden fallback.
- [ ] No task-specific names, case IDs, or hardcoded answers in the Skill or in `model_new.py`.
