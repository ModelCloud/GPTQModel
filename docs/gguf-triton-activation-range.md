# GGUF Triton activation range

`GGUFTritonKernel.forward` accepts FP16, BF16, and FP32 activations. BF16 and
FP32 can represent finite values outside FP16's range. Before #3679,
`x_flat.to(torch.float16)` converted such values to infinity or zero before
the fused GGUF kernel read them. On an NVIDIA GB10, a BF16 row filled with
99,840 and a packed Q4_K weight of about 0.000507 yielded infinity; the FP64
packed-weight oracle gave 12,956.8.

FP32 inputs go directly to the FP32 IEEE dot, preserving values that the
previous FP16 row conversion rounded together. BF16 without bias uses the
BF16 tensor cores. Each reconstructed weight tile splits into two transient
BF16 fragments and contributes to the FP32 accumulator before the BF16
output store. BF16 with bias uses the FP32 IEEE dot to preserve small
differences under cancellation. FP16 retains its direct dot route.

Biased dispatch depends on the format and regime. Q5_K, Q4_K BF16/FP32 and
Q1_0 BF16 prefill (`rows >= 128`) add canonical FP32 bias in the matmul store
and write the public dtype directly; only non-finite entries are recomputed in
FP64. Q6_K, Q4_K FP16 and the remaining Q1_0 regimes keep the two-stage FP32
epilogue. For FP32 inputs there, the epilogue adds bias into the existing
output tensor instead of allocating a second FP32 plane. Two-stage BF16 keeps
the original FP32 activation copy because converting inside every matmul
output tile measured slower.

```mermaid
flowchart TD
    A["GGUF Triton forward"] --> B{"Supported nonempty CUDA input?"}
    B -- Empty --> E["Return empty output"]
    B -- Unsupported --> F["Raise RuntimeError"]
    B -- Yes --> C{"FP32 input or biased BF16?"}
    C -- Yes --> W["FP32 IEEE dot"]
    C -- No --> T["Native FP16 or BF16 dot"]
    W --> D{"Bias present?"}
    T --> D
    D -- Yes --> G["Fused bias store or two-stage FP32 epilogue"]
    D -- No --> H["Use dot result in output dtype"]
    G --> I["Adapter and reshape"]
    H --> I
```

On an RTX 4090, a Q4_K FP32 input alternating 1.0002 and -1 across 4096
columns produced zero through row normalization and 0.051239 through the
FP32 dot. The FP64 packed-weight oracle gave 0.051227. Historically, the
biased FP16 finalizer reduced the peak transient allocation from 4,194,304
to 3,145,728 bytes with 128 rows and K=N=4096; current scratch lifetimes and
measurements are in
[kernel scratch lifecycle](kernel-scratch-lifecycle.md#gguf-triton-biased-forward-scratch).

## Historical range measurements

On GB10 with Torch 2.15.0+cu132 and Triton 3.9.0, 34 packed-weight oracle
cases passed across Q1_0, Q4_K, Q5_K, and Q6_K, BF16/FP32, one/nine rows, and
large/tiny inputs, including bias and a sliced input. The warmed Q4_K graph
replayed with the same output. A 257-column activation also matched its
packed-weight oracle after GGUF block padding. Across the 32 unbiased
un-padded oracle cases, maximum
relative error against FP64 was 0.2297% for BF16, entirely from mandatory
output rounding; the difference from the once-rounded BF16 oracle was zero.
FP32 maximum relative error was 0.0574% against both FP64 and the rounded
oracle. The 256×64 Q4_K example retains 9,216 packed-weight bytes plus 10,240
bytes of compact packed metadata; the one-row BF16 forward creates 512 bytes
of FP16 input, a four-byte row scale, 256 bytes of FP32 dot output, and a
128-byte BF16 result. No expanded weight persists.

For normal Q4_K BF16/FP32 inputs at K=N=256,
the historical #3679 comparison used five alternating `triton.testing.do_bench` runs to measure these eager medians
(microseconds):

| Rows | Dtype | Prior conversion | Row scaling |
| ---: | --- | ---: | ---: |
| 1 | BF16 | 12.38 | 12.11 |
| 1 | FP32 | 11.37 | 12.04 |
| 32 | BF16 | 14.68 | 12.27 |
| 32 | FP32 | 12.87 | 12.27 |

The prior-conversion benchmark calls `_forward_triton(x.half()).to(dtype)`;
the row-scaling benchmark calls `GGUFTritonKernel.forward(x)`. Both use the
same packed Q4_K module on GPU. These are short-kernel measurements on one
device, not a performance claim for every GGUF geometry.

For biased Q4_K at K=256, N=64, BF16 input, five alternating eager medians
were 12.58 µs (the #3679 scaled-FP16 calls, replayed through the same private
helpers) versus 15.32 µs (`GGUFTritonKernel.forward` with the FP32 dot) at
M=1, and 12.81 versus 15.35 µs at M=32. The biased FP32 metadata cache is
12,288 bytes, compared with 10,240 bytes for the FP16 metadata cache. Each module receives one activation dtype. The 9,216
bytes of checkpoint-owned packed weight remain unchanged, and neither cache
contains a dense or expanded weight.
