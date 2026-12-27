# FTQ linear weights

[Flexible Trellis Quantization](https://github.com/lifeiteng/FTQ) by Feiteng Li defines a split-trellis weight format from 1 to 8 bits per weight in increments of 0.125. GPT-QModel implements the encoder and decoder from the [published v1 format](https://github.com/lifeiteng/FTQ/blob/main/docs/FORMAT.md). The encoder uses a bounded beam search with deterministic tie ordering.

New encodings use the canonical `(nc, fine_bits)` fine step from the FTQ format. `FTQConfig.fine_delta_mode` records that selection in model checkpoints: `"canonical"` is the default, while `"legacy"` keeps the earlier `1 / 2**fine_bits` step. Checkpoints that omit the field are read with the legacy step so existing payloads decode unchanged. Stand-alone Safetensors files always store the exact step.

## Quantize and reload a model

```python
from gptqmodel import FTQConfig, GPTQModel

model = GPTQModel.load(src="unsloth/Llama-3.2-1B", quant=FTQConfig(bits=4, device="cuda:0"))
model.quantize()
model.save(dst="llama-3.2-1b-ftq")

model = GPTQModel.load(src="llama-3.2-1b-ftq", device="cuda:0")
```

FTQ uses the weight-only looper to pack the projections declared by the model's module plan. It applies a signed 128-column Hadamard rotation before encoding and stores the signs with the packed weights. It needs no calibration set. The GPT-QModel checkpoint stores the packed payload and row scales in Safetensors. `BACKEND.FTQ` selects GB10 execution when available and uses the portable PyTorch path on other supported devices. `BACKEND.FTQ_TORCH` selects the portable path explicitly.

## Interchange individual projections

```python
import torch
from gptqmodel import FTQLinear

dense = torch.nn.Linear(384, 128, bias=True)
packed = FTQLinear.from_linear(dense, bits=3.125)
packed.save(dst="projection.safetensors", key="proj.weight")

projection = FTQLinear.load(src="projection.safetensors", key="proj.weight")
result = projection(torch.randn(2, 384))
```

Both `save` and `load` default to `key="weight"`. For a named projection, pass the same key to both calls.

The stand-alone reader accepts FTQ Safetensors v1 entries for 16×16 tiles, including per-band rates, custom codebooks, and input/output rotation. Binary blobs, row-lookup tiles, and tensor-parallel fragments are outside this interface. The `backend` argument accepts `"auto"`, `"torch"`, and `"gb10"` for individual and grouped projections.

## NVIDIA GB10 execution

- **Quantization** keeps one beam per tile on the GPU for both trellis passes. The CPU or PyTorch implementation remains available for reference.
- **Decode** uses a split-K reduction for one to four tokens. Each thread block reconstructs weights as it multiplies them.
- **Prefill** uses tiled tensor-core multiplication with FP32 accumulation. Weight reconstruction happens inside the matrix multiplication.
- **Grouped experts** take routed activations in expert order and a token count for each expert. Fixed-rate expert banks need matching projection shapes, layouts, and input rotations. Passing an up bank fuses the gate's SiLU and multiplication with the up projection in the FP32 epilogue. A second grouped bank can apply down projections to those activations.

```python
import torch
from gptqmodel import FTQGroupedLinear, FTQLinear

# Build tiny packed expert projections in router order.
def expert_bank():
    return [
        FTQLinear.from_linear(torch.nn.Linear(16, 16, bias=False), bits=4)
        for _ in range(2)
    ]

gates = expert_bank()
ups = expert_bank()
downs = expert_bank()
routed_tokens = torch.randn(3, 16)
counts = (1, 2)

gate_up = FTQGroupedLinear(gates, up=ups)
down = FTQGroupedLinear(downs)
out = down(gate_up(routed_tokens, counts), counts)
```

The fast paths accept FP32, BF16, and FP16 activations, with one final cast to the input dtype. A split-K launch stages FP32 partial outputs. Packed weights, codebooks, scales, and biases remain resident. The portable path decodes bounded output-row bands. `dequantize_weight()` explicitly returns a dense FP32 tensor for inspection.

```mermaid
flowchart TD
    A[FTQConfig or FTQLinear.from_linear] --> B[WeightOnlyProcessor or direct pack]
    B --> C[GB10 beam or portable beam]
    C --> D[Packed FTQ payload and row scales]
    E[FTQLinear.load] --> F[Validate manifest and packed sections]
    F -->|Invalid or unsupported| G[Raise error]
    F -->|Valid| D
    D --> H[FTQLinear or FTQModelLinear forward]
    H -->|GB10 fixed rate| I[SIMT decode or tensor-core prefill]
    H -->|Portable| J[Bounded row-band decode and projection]
    K[FTQGroupedLinear] -->|GB10 routed groups| I
    I --> L[FP32 bias and optional gated epilogue]
    J --> L
    L --> M[Return input dtype]
```

| Operation | Stand-alone FTQ | Model and GB10 integration |
| --- | --- | --- |
| Encode weights | Encode one PyTorch linear | Pack projections through the weight-only looper |
| Decode or prefill | Decode bands with PyTorch | Fuse weight reconstruction into GB10 projection kernels |
| Execute routed experts | Call each projection independently | Process grouped tokens with optional fused SiLU and multiply |
