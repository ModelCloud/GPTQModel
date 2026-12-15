# JIT kernel builds

GPT-QModel compiles its CUDA/ROCm/CPU kernels on first use with torch's JIT
extension builder and caches the result under
`GPTQMODEL_TORCH_EXTENSIONS_DIR` (default `~/.cache/gptqmodel/torch_extensions`).
Each kernel's cache directory is fingerprinted by its sources, torch version,
Python ABI and target architectures, so a cached binary is only reused where it
is valid.

> **Requirement:** if `sccache` is on PATH it must be **0.18.0 or later**
> (`sccache --version`). Older sccache breaks every CUDA kernel build with
> nvcc 13.3+, so GPT-QModel will not compile through it and builds without
> the compile cache instead. Upgrade it, for example from the
> [sccache releases](https://github.com/mozilla/sccache/releases); distro
> packages such as Ubuntu's ship 0.13.

```mermaid
flowchart TD
    A[kernel needed] --> B{cached binary loads?}
    B -- yes --> R[use kernel]
    B -- no --> C{recent failure recorded<br/>for this environment?}
    C -- yes --> F[fallback path, no compile]
    C -- no --> L[take cross-process build lock] --> P{RuntimeConfig<br/>compiler_cache}
    P -- False --> N[build without launcher]
    P -- True --> W1[build through launcher]
    P -- None --> K{launcher is sccache &lt; 0.18<br/>or of unknown version?}
    K -- yes --> N
    K -- no --> W2[build through launcher]
    W2 -- failed --> N
    W2 -- ok --> R
    W1 -- ok --> R
    W1 -- failed --> M[record failure] --> F
    N -- ok --> R
    N -- failed --> M
```

## Compiler launchers (ccache/sccache)

torch 2.13 and later ([pytorch#175696](https://github.com/pytorch/pytorch/pull/175696))
put `ccache` or `sccache` in front of every C++ and nvcc compile when either
is on PATH. torch's opt-out is `TORCH_NO_COMPILER_WRAPPER=1`; GPT-QModel sets
it for a build when its policy says to skip the launcher. The policy is
`RuntimeConfig.compiler_cache`, passed as `runtime=` to a load or on
`QuantizeConfig.runtime`:

| Value | Behaviour |
| --- | --- |
| `None` (default) | Never compile through sccache older than 0.18.0, or one whose version cannot be read; the log names the version found. Use any other launcher, and retry a build that fails through it once without it. |
| `False` | Never use the launcher. |
| `True` | Always use torch's launcher. A failure is final, with no retry. |

```python
from gptqmodel.backend import RuntimeConfig
from gptqmodel.quantization import GPTQConfig

runtime = RuntimeConfig(compiler_cache=False)
# Inference: GPTQModel.load(model_id, runtime=runtime)
qcfg = GPTQConfig(bits=4, group_size=128, runtime=runtime)
assert qcfg.runtime.compiler_cache is False
```

### sccache < 0.18 and CUDA 13.3

sccache does not run nvcc as one command. It reads `nvcc --dryrun`, then runs
the steps itself so it can cache each one. A `.cu` compile has these steps:

| Step | Tool | Output |
| --- | --- | --- |
| host preprocess | `gcc -E` | `x.cpp4.ii` |
| CUDA front end | `cudafe++` | host stub `x.cudafe1.cpp` |
| device preprocess | `gcc -E -D__CUDA_ARCH__=…` | `x.cpp1.ii` |
| device compile | `cicc` | `x.ptx` |
| assemble | `ptxas` | `x.cubin` |
| package | `fatbinary` | `x.fatbin.c` |
| host compile | `gcc -c` | `x.o` |

sccache attaches each `cicc` to its device-preprocess step by looking up the
`cicc` input file, which sccache before 0.18.0 took to be the third argument
from the end. CUDA 13.3 added a `--simt-only` flag after that input:

```text
cicc ... "x.cpp1.ii" --simt-only -o "x.ptx"
```

The lookup now gets `--simt-only`, finds no group, and the `cicc` step is
dropped without an error. `ptxas` is attached to its `cicc`, so it is dropped
too. sccache then runs host preprocess, `cudafe++`, device preprocess,
`fatbinary` and host compile. `fatbinary` stops on the `.cubin` that was never
made: `fatbinary fatal : Could not open input file 'x.sm_80.cubin'`.
sccache 0.18.0 finds the input by its `.cpp1.ii` suffix
([mozilla/sccache#2722](https://github.com/mozilla/sccache/pull/2722)).
ccache runs nvcc as one command and is unaffected.

GPT-QModel reads `sccache --version` from the sccache on PATH once per
process and, with the default policy, compiles every JIT kernel (C++ and CUDA)
without it when it is older than 0.18.0. Upgrade sccache to 0.18.0 or later to
keep the compile cache, or set `compiler_cache=True` to use an older one
anyway.

## Failed builds are remembered

A build that still fails is recorded as `.gptqmodel_build_failed.json` in that
kernel's cache directory. Later processes take the fallback path at once
instead of spending the failed compile time again on every run. The record is
ignored, and the build retried, when any of these holds:

- the build environment changed: `PATH`, `CC`, `CXX`, `CUDA_HOME`,
  `CUDA_PATH`, `ROCM_PATH`, `TORCH_NO_COMPILER_WRAPPER`,
  `RuntimeConfig.compiler_cache`, or the installed
  `ninja`/`cmake`/compiler/launcher binaries;
- the record is more than 24 hours old;
- a rebuild is requested with `KernelConfig(kernel_rebuild=True)` or the kernel's own
  `*_FORCE_REBUILD` variable (the log line names it).

A successful build deletes the record.

## Build lock

Builds of one kernel are serialized across processes by a kernel-released
`flock` on `<kernel>.lock` next to its cache directory, so a killed builder
never leaves the cache locked. torch 2.14+ also leaves an inert `lock` file in
the build directory after every build; it is not a stale lock and is left in
place. On older torch, whose `lock` file blocks builds by merely existing, a
leftover one is removed (with a warning) while the cross-process lock is held.

## NFX CPU published binaries

The NFX CPU loader publishes a successfully built module under a source and
runtime fingerprint. The fingerprint uses the Python and Torch ABI so a new
worker can reuse a binary without a compiler or Ninja. Torch can give
subsequent builds in the same process a numeric suffix, such as
`gptqmodel_nfx_cpu_v1`. The published lookup accepts those names and passes
the original filename stem to the Python extension loader, which expects the
matching initialization symbol.

```mermaid
flowchart LR
    Build["Native JIT build"] --> Publish["Publish using the module's JIT name"]
    Publish --> Before["Before: probe only unversioned names"]
    Publish --> After["After: probe standard and versioned names"]
    After --> Import["Import using the matching filename stem"]
```
