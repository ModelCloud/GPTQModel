# GPU kernel names

GPTQModel-owned CUDA, Triton and Gluon entry names start with `cutlass_`, including
code unrelated to CUTLASS. This is a compiler naming instruction. It does not
identify the implementation library or guarantee a speedup. See the
[compiler experiment](https://maknee.github.io/blog/2025/Maybe-Consider-Putting-Cutlass-In-Your-CUDA-Kernels/).

| Contract | Requirement |
| --- | --- |
| Scope | Owned CUDA globals, explicit instantiations, generated and embedded CUDA, Triton and Gluon kernels. External libraries and standalone `.hip` translation units are outside this contract. |
| Names | Prefix the kernel identifier once, before C++ mangling. Preserve host entry points, filenames, Python API and external symbols. |
| Dispatch | Preserve device families, architecture checks, shape and dtype domains, launch geometry, streams and graph support. No AUTO changes. |
| Numerics | Existing per-kernel Torch oracle, tolerances, layouts and accumulation rules apply. No new allocations or persistent state. |
| Verification | Check definitions and references, inspect compiled symbols and compare same-input decode and prefill against the original names. Report GPU, toolchain and noise. |

Use the package JIT decorator in GPTQModel. For native and standalone sources,
run `python scripts/prefix_kernels.py --write` and review references including
registration strings and generated source. Run without flags to check names.
The local `format/format.sh` autofixer invokes the rewrite. CI invokes the
read-only check through `format/check.sh`.

For a reproducible Triton comparison, run `python -m scripts.bench_ab --self-check`
then `python -m scripts.benchmark_kernel_prefix` on an idle NVIDIA GPU. This
uses identical INT4 operands and launch parameters, compares against Torch
and verifies graph replay for M = 1, 4, 16, 256 and 1024.
