# FTQ linear weights

[Flexible Trellis Quantization](https://github.com/lifeiteng/FTQ) by Feiteng Li defines a split-trellis weight format from 1 to 8 bits per weight in increments of 0.125. GPT-QModel implements the encoder and decoder from the [published v1 format](https://github.com/lifeiteng/FTQ/blob/main/docs/FORMAT.md). The encoder uses an independent bounded beam search and emits fixed-rate tiles.

```python
import torch
from gptqmodel import FTQLinear

dense = torch.nn.Linear(384, 128, bias=True)
packed = FTQLinear.from_linear(dense, bits=3.125)
packed.save_safetensors("projection.safetensors", "proj.weight")

# Pass the file that contains the manifest entry and its tensor components.
projection = FTQLinear.from_safetensors("projection.safetensors", "proj.weight")
result = projection(torch.randn(2, 384))
```

`FTQLinear` is a stand-alone PyTorch inference module. It can replace a projection in an existing model. This release covers individual projections, with whole-model integration through `GPTQModel.load` and `GPTQModel.quantize` pending. The import path accepts v1 Safetensors entries for 16×16 tiles, including per-band rates, custom codebooks, and input/output rotation. Binary blobs, row-lookup tiles, and tensor-parallel fragments are outside this interface.

The forward path accepts FP32, BF16, and FP16 inputs. It decodes up to 128 output rows at a time, accumulates the product and bias in FP32, and returns the input dtype. Packed bytes, scales, codebook, rotation signs, and optional bias remain resident. `dequantize_weight()` explicitly returns a dense FP32 tensor for callers that need one.

```mermaid
flowchart TD
    A[FTQLinear.from_linear] --> B[Closed-path search and fine-plane packing]
    C[FTQLinear.from_safetensors] --> D[Validate manifest and packed sections]
    D -->|Invalid or unsupported| E[Raise error]
    B --> F[FTQLinear packed buffers]
    D -->|Valid| F
    F --> G[Decode row bands during forward]
    G --> H[FP32 projection and bias]
    H --> I[Return input dtype]
```

| Operation | Before | With FTQLinear |
| --- | --- | --- |
| Use an FTQ v1 projection in PyTorch | External decoder or dense conversion | Load the named packed projection from FTQ Safetensors v1 |
| Encode a PyTorch linear in FTQ format | External encoder | Fixed-rate encoding and v1 Safetensors export |
