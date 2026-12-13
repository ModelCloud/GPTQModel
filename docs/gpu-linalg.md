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
