# MixLLM

MixLLM assigns mixed precision across **output channels** of a linear layer.
The reference paper is arXiv:2412.14590v2. This implementation is a clean-room
port using GPT-QModel's own `mixllm-v1` checkpoint layout.

## Method

1. Run one calibration backward pass per sequence. For every quantized
   projection, form the weight gradient `G` from its input and output gradient,
   and evaluate the first-order plus second-order salience of each output row
   against the fixed 4-bit RTN delta:
   `S_c = mean_d |u_d + u_d^2 / 2|`, `u_d = g_d^T delta_c`.
2. Rank all output rows globally (stable descending order; ties resolve by
   module order and row index) and promote `high_percent` of them to 8-bit.
3. Quantize high rows with symmetric 8-bit group-128 grids. Quantize remaining
   rows with asymmetric 4-bit group-128 grids and a 0.80–1.00 clipping search
   scored by per-group weight error. One-sided groups pin their zero point at
   the interval boundary so distinct weights do not collapse.
4. Store both row sets in original row order: packed 4-bit codes, FP16 scales,
   uint8 zeros, int8 codes, and int32 original row indices.

This first version uses group-wise RTN with clipping on the 4-bit rows and
symmetric RTN on the 8-bit rows; it does not implement GPTQ error feedback.
The selection objective and the packed storage follow the paper's
output-channel mixed-precision design.

## Layout and size

`mixllm-v1` per projection with `L` low rows, `H` high rows, `K` inputs,
`J = K / 128` groups:

- `mixllm_w4_codes`: `uint8 [L, K/2]`, low nibble first (even column), high
  nibble second (odd column).
- `mixllm_w4_scales`: `float16 [L, J]`, `mixllm_w4_zeros`: `uint8 [L, J]`.
- `mixllm_w8_codes`: `int8 [H, K]`, `mixllm_w8_scales`: `float16 [H, J]`.
- `mixllm_w4_indices`, `mixllm_w8_indices`: `int32` original row indices.

Physical payload bytes are
`L*(K/2 + 3*J + 4) + H*(K + 2*J + 4)`. Metadata and file headers are excluded;
bias is stored once when present.

## Config and runtime

```python
from gptqmodel import GPTQModel
from gptqmodel.quantization.config import MixLLMConfig

model = GPTQModel.load(src, quant=MixLLMConfig(
    bits=4, high_bits=8, high_percent=10, group_size=128,
))
```

The runtime is portable Torch decode (`BACKEND.MIXLLM_TORCH`) over CPU, CUDA
and ROCm. Forward decodes bounded output-row tiles in FP64, accumulates in
FP32, adds the canonical bias once, and casts to the input dtype. No dense
weight copy is retained.
