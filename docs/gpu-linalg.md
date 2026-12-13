# CUDA and HIP linear algebra

GPT-QModel selects standalone kernels for measured input shapes on the NVIDIA
GeForce RTX 4090 and AMD Radeon AI PRO R9700. Both platforms compile the same
CUDA source at first use, with HIP translation for AMD. The integrated and
standalone wheels both include the source.

| Input | Previous route | Current route |
| --- | --- | --- |
| RTX 4090 or R9700 | PyTorch | `try_gpu` checks the operation's measured envelope |
| CPU or MPS with an eligible Metal operation | Metal dispatcher | Metal dispatcher |
| Other devices and shapes, autograd, and `torch.compile` | PyTorch | PyTorch |

```mermaid
flowchart TD
    Entry[_linalg_call or linalg_dispatch] --> Eligible{GPU and operator support}
    Eligible -- yes --> Load[load_kernel]
    Load -- loaded --> Kernel[Launch on the input device and current stream]
    Load -- build unavailable --> Torch[PyTorch operation]
    Eligible -- unsupported GPU input --> Torch
    Eligible -- CPU or MPS through _linalg_call --> Metal[Existing Metal dispatch]
    Metal -- unsupported --> Torch
```

The per-operation support predicates check the dtype, layout, dimensions and
options. The dispatcher keeps PyTorch's path for autograd, tensor subclasses,
and compilation. Build failures fall back to PyTorch. Errors reported by a
loaded kernel follow that operation's status and exception contract. A kernel
is enabled only for envelopes measured against the matching PyTorch operation
with accuracy and warmed performance checks on the target GPU.

## Symmetric Jacobi pivot cutoff

| Step | Previous | Current |
| --- | --- | --- |
| Candidate pivot | Compare to machine epsilon times the larger diagonal magnitude | Keep the same test |
| Pivot below the cutoff on an imbalanced pair | Skip the rotation | Estimate the smaller diagonal's correction as `(pivot / large_diagonal) * pivot` and rotate if it exceeds the smaller diagonal's rounding threshold |
| Finish | Return sorted diagonal entries and rotate the eigenvectors when a pivot is applied | Keep the same result layout and convergence status |

Dividing before multiplying keeps the correction estimate within range. For
`[[2**120, 2**65], [2**65, 256]]`, the relative pivot is `2**-55`, and a
rotation changes the smaller eigenvalue from the input diagonal of `256`
to `-768`.

```mermaid
flowchart TD
    Pair[symmetric_eigh reads one pivot and its two diagonals] --> Global{Pivot exceeds the larger diagonal cutoff}
    Global -- yes --> Rotate[Apply the Jacobi rotation]
    Global -- no --> Correction{Imbalanced pair with a significant smaller-diagonal correction}
    Correction -- yes --> Rotate
    Correction -- no --> Keep[Keep the current diagonal pair]
```

## Vector norm row coverage

The vector norm dispatcher selects supported row shapes separately for
the RTX 4090 and R9700 and for FP32 versus FP16/BF16. Qualification swept
11 batch row counts from 32 through 4096 and nine projection widths from
2048 through 14336. It also covered the row counts produced by 1 Mi-element
and 2 Mi-element calibration chunks for those widths. Each shape was tested
in FP32, FP16 and BF16, using both L2 and maximum absolute reductions.

| Device | Newly enabled shape, dtype and order combinations | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 | 72 | 1.12× | 1.25× | 1.45× |
| Radeon AI PRO R9700 | 242 | 1.12× | 1.46× | 2.60× |

The confirmation sweep measured warmed public dispatch against PyTorch on
resident operands, with nine alternating wall-time samples per combination.
Newly admitted results were checked against a FP64 reference. The
low-precision L2 cases produce FP32, and the low-precision maximum cases retain
their input dtype with autocast disabled.

```bash
PYTHONPATH=. python scripts/bench_gpu_vector_norm.py --sweep-rows --iterations 30
```

## Cholesky inverse at small aligned widths

For measured aligned widths from 256 through 1024, the Cholesky inverse
kernel merges pairs of 32-row diagonal tiles in shared memory. It then
combines the per-tile singularity status during the final symmetric Gram
launch. The RTX 4090 uses the separate merger at widths 320 and 384,
where the previous path benchmarked faster.

| Stage | Separate path | Fused small-width path |
| --- | --- | --- |
| Pivot status | Initialize a scalar, then update it atomically while inverting diagonal tiles | Each tile writes its status and the Gram launch selects the first nonzero pivot |
| First merge | Two tile-product launches stage an intermediate in global memory | One launch stages the intermediate in shared memory |

```mermaid
flowchart TD
    A["cholesky_inverse validates factor and output"] --> B{"Measured aligned small width?"}
    B -- yes --> C["Invert diagonal tiles and write per-tile status"]
    C --> D["merge_diagonal_pair"]
    B -- no --> E["Invert diagonal tiles with scalar status"]
    D --> F["Complete remaining inverse levels"]
    E --> F
    F --> G["Form Gram and reduce status on the fused path"]
```

The A/B sweep covered 24 aligned widths from 256 through 8192, each with
upper and lower factors and a preallocated output. Across the fused cases,
the median improvement over the previous native implementation was 1.02×
on RTX 4090 and 1.03× on R9700. Maximum normalized error across the sweep
was below `3.5e-7` against a FP64 PyTorch reference.

```bash
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --out --row-major
PYTHONPATH=. python scripts/bench_gpu_cholesky_inverse.py --out --row-major --upper
```
