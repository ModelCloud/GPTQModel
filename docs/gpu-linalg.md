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
