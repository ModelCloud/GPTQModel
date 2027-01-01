# FTQ linear weights

[Flexible Trellis Quantization](https://github.com/lifeiteng/FTQ) by Feiteng Li defines a split-trellis weight format from 1 to 8 bits per weight in increments of 0.125. GPT-QModel implements the encoder and decoder from the [published v1 format](https://github.com/lifeiteng/FTQ/blob/main/docs/FORMAT.md). The encoder uses a bounded beam search with deterministic tie ordering.

New encodings use the canonical `(nc, fine_bits)` fine step from the FTQ format. `FTQConfig.fine_delta_mode` records that selection in model checkpoints: `"canonical"` is the default, while `"legacy"` keeps the earlier `1 / 2**fine_bits` step. Checkpoints that omit the field are read with the legacy step so existing payloads decode unchanged. Stand-alone Safetensors files always store the exact step.

## Quantize and reload a model

```python
from gptqmodel import PlacementConfig
from gptqmodel import FTQConfig, Quantize

job = Quantize(FTQConfig(bits=4, device="cuda:0"), model="unsloth/Llama-3.2-1B")
artifact = job.Run().save("llama-3.2-1b-ftq")

model = artifact.load(placement=PlacementConfig(device="cuda:0"))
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

The GB10 projection writes an ungated single split directly to the output. For other projections, a native CUDA kernel sums FP32 partials on the current stream, adds expert bias, applies optional SiLU gating and casts once to FP16, BF16 or FP32. Torch handles reduction during graph compilation, when CUDA bindings are missing or when the launch exceeds grid limits. Beam search and the compressed product still require Triton.

### Bounded GB10 projection scratch

The GB10 projection no longer stages a whole-token FP32 split plane. It computes the split count and K tiling once from the full task list, then slices the token range (or the grouped task plan) into partial planes bounded by a 64 MiB budget. A single token row of an unusually wide layer can exceed that budget. The portable reduction fallback also processes bounded 16 MiB row slices. Block sizes, split order, bias and the FP32 SiLU/up epilogue stay unchanged, so chunked and single-launch outputs are bitwise equal. The encoder's beam history stays bounded by the 4096-tile encode batch. See [FTQ GB10 split partials](kernel-scratch-lifecycle.md#ftq-gb10-split-partials) for the old/new flow and measured peaks.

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

## Portable forward scratch

The portable PyTorch path decodes bounded row bands and projects them into the
logical output. Before this change it also materialized a full FP32 output,
another full FP32 tensor for the bias add, and a final cast copy. Input rotation
used an out-of-place Hadamard butterfly with four full-size activation copies,
and grouped experts collected FP32 results and concatenated them before casting.

The portable path now:

- rotates a single owned padded FP32 activation with a half-size butterfly
  temporary; the gradient-enabled path keeps the out-of-place butterfly,
- writes each projected chunk into the output tensor in the activation dtype,
  adding the bias in FP32 before that cast, and
- writes grouped expert results into one preallocated activation-dtype output
  instead of concatenating FP32 per-expert results.

The output dtype and rounding order are unchanged: bias and gated SiLU are still
evaluated in FP32 before the single cast to the input dtype, and output-side
rotations still use an FP32 tensor.

The shared `hadamard_blocks` helper protects the normalized rotation from
intermediate overflow. Rows whose unnormalized butterfly could overflow use
an exact power-of-two pre-scale and post-scale. Ordinary rows retain the
previous bitwise result.

```mermaid
flowchart LR
    subgraph OLD["Old portable forward"]
        X1["_FTQExecution._forward"] --> P1["F.pad(x.float(), ...)"]
        P1 --> H1["hadamard_blocks<br/>four full-size copies"]
        H1 --> L1["_linear_columns FP32 output"]
        L1 --> B1["output + bias FP32 copy"]
        B1 --> C1["output.to(x.dtype)"]
        G1["FTQGroupedLinear.forward"] --> R1["FP32 expert outputs in result"]
        R1 --> J1["torch.cat(result)"]
        J1 --> C1
    end
```

```mermaid
flowchart LR
    subgraph NEW["New portable forward"]
        X2["_FTQExecution._forward"] --> P2["_pad_to_fp32(x, _padded_cols)"]
        P2 --> H2["hadamard_blocks<br/>working copy plus half-size temp"]
        H2 --> L2["_linear_columns(..., out=output, bias=bias)"]
        B2["FP32 bias"] --> L2
        L2 --> C2["output in x.dtype"]
        G2["FTQGroupedLinear.forward"] --> L3["_project_fallback(..., out=output slice)"]
        L3 --> C2
    end
```

Measured on an idle RTX 4090 (SM89) with PyTorch 2.15.0+cu132 using
`scripts/benchmark_ftq_memory.py` (`--pack` for the encoding row):

| Case | Before | After | Change |
| --- | --- | --- | --- |
| `FTQLinear` rotated FP16/BF16, `M=2048, K=4096, N=8192`, bias on or off | 160.0 MiB | 85.6 MiB | -46.5% |
| `FTQLinear` plain FP16/BF16, `M=2048, K=4096, N=8192`, bias on | 160.0 MiB | 85.6 MiB | -46.5% |
| `FTQGroupedLinear` rotated FP16, 2 experts, `M=1024, K=2048, N=4096`, bias on | 56.0 MiB | 26.6 MiB | -52.5% |
| `FTQModelLinear.pack_original`, `2048x2048` FP16 source | 80.0 MiB | 71.9 MiB | -10.1% |

Peaks are `torch.cuda.max_memory_allocated()` deltas around one call, excluding
the resident packed buffers. The same-process alternating latency comparison in
`scripts/benchmark_ftq_memory.py --ab` measured 1.04x for rotated no-bias,
0.97x for rotated bias, 1.00x for plain bias, and 0.98x for grouped, against
4.2%–8.5% noise floors: all within noise. The `bench_ab` arms are bitwise equal
to the old implementation on the benchmark shapes.
