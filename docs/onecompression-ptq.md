# QEP, LPCD, and MDBF

GPT-QModel implements these algorithms from the published equations. QEP,
closed-form residual LPCD, and alternating LPCD use the existing GPTQ
checkpoint layouts. MDBF has its own packed format.

| Algorithm | Supported workflow |
| --- | --- |
| QEP | Sequential GPTQ or GPTQ with JointQ across model families. Routed experts qualify when the native MoE lifecycle supplies the same ordered batch to every expert. |
| LPCD | Sequential GPTQ with closed-form residual refinement and optional alternating Q/K, V/O, and up/down refinements. Can run with QEP. |
| MDBF | Calibration-free packing and accelerator inference for eligible affine projections in GPT-QModel model plans. Each projection has a budget covering signs and envelopes. |

## Model coverage beyond the reference implementation

The recipes plug into GPT-QModel's native model plan rather than a
model-specific quantizer. QEP and LPCD therefore apply to every supported
decoder whose dense projections expose the required native replay and residual
declarations. That includes dense and hybrid decoders, shared-expert paths,
and routed experts when the all-token lifecycle supplies matched replay rows.
LPCD pair support spans the native declarations listed under [Pair
coverage](#pair-coverage), including fused QKV, grouped-query attention,
partial or interleaved RoPE, sliding masks, and post-normalized output
branches.

MDBF is model-independent: any affine projection that fits the configured bit
budget is packed, including Conv1D storage and MoE expert projections.
Projections that cannot fit remain at their source dtype and are recorded by
the model plan. ARC is not a weight quantization transform, so its integration
point is the agent host's tool history rather than GPT-QModel's checkpoint or
inference paths.

## QEP and residual LPCD

```python
from gptqmodel import GPTQConfig, LPCDConfig, QEPConfig, Quantize

recipe = GPTQConfig(
    bits=4,
    group_size=128,
    qep=QEPConfig(perccorr=0.5, percdamp=0.01),
    lpcd=LPCDConfig(),
)
Quantize(recipe, model="your-llama-checkpoint", data=calibration_rows).Run().save("llama-gptq")
```

Use `qep` alone for GPTQ plus JointQ. Both options support `device` for
staging the dense calibration captures and default to CPU staging. Set
`perccorr=0` to disable an option. QEP applies to eligible projections by
default. Use `exclude_layer_keywords` to omit layers from QEP.

### Model coverage

QEP follows GPT-QModel's per-module calibration plan. Dense and shared-expert
projections qualify when the dense and replay inputs contain the same token
positions in the same order. Routed expert projections qualify when
`MoEConfig(routing=ExpertsRoutingBypass())` runs the model's supported all-token
expert lifecycle. This lifecycle still uses the original router for the layer
output. With ordinary routing, changing expert assignments makes the two
expert input sets incomparable, so those projections use the base quantizer.
Input embeddings use the base quantizer because they consume token IDs.

Closed-form LPCD checks each native block's forward declaration. Compatible declarations
cover shared sequential blocks such as Llama, Qwen2, Qwen3, Mistral, Mixtral,
OLMo, Gemma, Phi-3, and DeepSeek V2/V3, parallel Cohere and StableLM blocks,
scaled Granite residual paths, and full- and linear-attention paths in the
Qwen hybrid decoder. Dense MLP paths can qualify in mixed dense/MoE stacks.
For a routed MLP, an individual expert output is only one contribution to the
aggregate MLP output. LPCD therefore applies to eligible projections in the
surrounding block while expert projections follow QEP or base GPTQ.

For closed-form LPCD, a native forward registers each affine projection and
where its residual operands are available. Two parallel branches can share the block input, with the
first branch's output captured as an additional operand for the second branch.
A constant projection multiplier is handled by dividing the residual
difference by that multiplier before solving. Layers without a declared
affine path, such as Gemma 2's post-normalized outputs, continue with QEP or
base GPTQ. The native pass reports how many projections supplied LPCD
statistics.

For replay inputs `Xq`, dense inputs `X`, and row-major source weights
`W[out, in]`, form `H = Xq.T @ Xq` and
`C = (X - Xq).T @ Xq`. Residual LPCD also forms
`Γ = Xq.T @ (R - Rq)` from the corresponding dense and replay residuals.
The relaxed target is `W + ΔW`, with
`(H + λI) @ ΔW.T = α * C.T @ W.T + β * Γ` and
`λ = percdamp * mean(diag(H))`. Standalone residual LPCD uses its
`perccorr` for both coefficients. With QEP enabled on a residual projection,
QEP provides `α` and LPCD provides `β` and the solve damping.
GPTQ or JointQ projects the relaxed target onto its existing grid.

| Calibration flow | Statistics | Projection target |
| --- | --- | --- |
| Sequential GPTQ | Replay Gram matrix | Original weight |
| QEP | Replay Gram matrix and paired input cross-product | Weight corrected for input drift |
| Residual LPCD | Replay Gram matrix, paired input cross-product, and residual cross-product | Weight corrected for input and residual drift |

```mermaid
flowchart LR
    native["NativeProcessor captures dense rows"] --> pair["QEP pairs masked calibration rows"]
    replay["GPTQProcessor captures sequential replay"] --> pair
    pair --> solve["corrected_weight solves the relaxed target"]
    solve --> projector["GPTQ or JointQ projects onto its grid"]
    projector --> pack["Existing GPTQ replay and packing"]
```

## QEP and LPCD scratch

`corrected_weight` streams output-row chunks of the damped Gram solve so full
`[in, out]` RHS and correction planes do not coexist, and checks finiteness per
chunk. `QEP._prepare_target` writes the correction into its owned weight clone
and reuses the first LPCD residual product instead of allocating a second full
residual plane; caller inputs to `corrected_weight` remain unchanged. See
[QEP, LPCD and QESC quantization scratch](kernel-scratch-lifecycle.md#qep-lpcd-and-qesc-quantization-scratch).

## Alternating LPCD

Enable the scopes individually or together. `enable_residual` defaults to
`True`. Set it to `False` to benchmark the paired updates in isolation.

```python
recipe = GPTQConfig(
    bits=4,
    group_size=128,
    lpcd=LPCDConfig(enable_qk=True, enable_vo=True, enable_ud=True),
)
```

| Optimization scope | Reconstruction target | Held fixed |
| --- | --- | --- |
| Q/K | Dense attention scores before softmax on valid query/key positions. The score includes native Q/K normalization, position encoding, and logit transforms where declared. | Other attention projections and any output gate. |
| V/O | Dense attention output after residual addition. | Attention probabilities from the current Q/K and any attention output gate. |
| Up/down | Dense MLP output after residual addition. | The gated MLP's gate projection and its activation. |

The initial GPTQ pass fits the grid for each projection. For each requested
pair, LPCD alternates between the two weights, takes FP32 Adam steps on a
copy, then projects candidates onto the existing group scales and zero
points. It accepts a projected coordinate only when it improves that
scope's calibration objective. V/O takes the current Q/K, and a change to
attention triggers a fresh capture before up/down. The final layer replay
propagates the accepted weights through the calibration stream and GPTQ
packs the same integer codes.

### Alternating LPCD scratch

The solver releases the full Adam offset and moments before projecting a
candidate. It caches current codes once for weights up to 4M elements and
otherwise streams row chunks through `_candidate_weight`, allocating a
candidate weight only when a projected code actually differs. Attention
losses use `_MaskedSquaredError` for the non-softcap Q/K path and a consumed,
query-row-chunked softmax for V/O probabilities. The full optimizer state and
`attn_context` product are intentionally unchanged because exact coupled-loss
Adam needs the state and row-chunking the context matmul changed the low
bits. See [Alternating LPCD scratch](kernel-scratch-lifecycle.md#alternating-lpcd-scratch)
for the old and new tensor lifetimes and measured peaks.

`alt_steps` is the number of sweeps over each pair. `gd_steps` is the
number of optimizer steps per coordinate. `gd_base_lr * perccorr` is the
Adam learning rate in units of each weight's GPTQ grid spacing. By default,
the solver uses one sweep, 12 steps, and up to four calibration batches with
128 tokens per sample, via `gd_batches` and `gd_tokens`. The solver defaults
to CPU. These are GPT-QModel tuning defaults.

```mermaid
flowchart LR
    teacher["PairCapture records dense scope targets"] --> select["GPTQProcessor.refine_layer_before_replay"]
    gptq["GPTQProcessor fits and installs GPTQ weights"] --> select
    select --> eligible{"Both coordinates have GPTQ grids?"}
    eligible -->|Yes| replay["Bounded replay captures current scope inputs"]
    eligible -->|No| next["Normal layer replay and GPTQ packing"]
    replay --> solver["alternating_projection accepts projected improvements"]
    solver --> next
```

### Pair coverage

- The same loop serves every decoder with a compatible native declaration.
  Q/K needs a declared attention score layout. V/O also needs an output
  branch with a declared residual. Up/down needs a gated MLP and a declared
  residual. Each coordinate must be present in the selected GPTQ module
  plan, including when multiple coordinates share one fused tensor.
- End-to-end pair fixtures cover Llama, Mistral, Qwen2, Qwen3, Qwen3-Next,
  Phi-3, StableLM, Cohere and Cohere2, Gemma and Gemma 2, Granite, OLMo,
  OLMo 2, OLMo 3, and SmolLM3. The native declarations also cover compatible
  inherited forwards.
- Supported layouts include full and sliding attention, split and fused
  QKV, partial and interleaved RoPE, and gated query projections. Pair
  optimization can apply a declared output normalization in V/O or up/down,
  including in Gemma 2 and OLMo 2.
- Linear-attention blocks and routed experts receive the base quantizer or
  the applicable QEP or closed-form corrections. A hybrid decoder can use
  Q/K and V/O on its full-attention blocks and up/down on its compatible dense
  MLPs. A pair with a skipped coordinate uses the base recipe on that block.

QEP and LPCD require sequential replay. Their native calibration pass does
not support durable calibration resume. Rotation, weighted sink tokens,
and overlapping calibration refinements are unsupported. Alternating LPCD
requires a run without EoRA adapters.

[QEP paper, sections 5.1–5.3](https://arxiv.org/html/2504.09629v3) ·
[LPCD paper, sections 3.4 and 4.3](https://arxiv.org/html/2512.01546v1) ·
[OneCompression LPCD options](https://fujitsuresearch.github.io/OneCompression/algorithms/lpcd/)

## MDBF

```python
from gptqmodel import PlacementConfig
from gptqmodel import MDBFConfig, Quantize

recipe = MDBFConfig(target_bits=1.25, envelope_rank=2, paths=1, device="cpu")
artifact = Quantize(recipe, model="your-dense-checkpoint").Run().save("model-mdbf")
reloaded = artifact.load(placement=PlacementConfig(device="cpu"))
```

Each path encodes a source matrix of shape `[N, K]` as `U @ V.T`.
The encoder initializes the two factors with a balanced truncated SVD,
projects their magnitudes onto low-rank envelopes, and alternates ADMM updates.
Additional paths fit the residual left by the preceding packed paths.
The default runs 16 outer updates with three inner updates per factor. Use
`admm_steps=0` for initialization only. The seed belongs to the encoder.
The fitter scores candidates after converting their envelopes to FP16.
This implementation optimizes weight reconstruction. Activation-aware and
gradient refinement modes are outside this implementation.

### Encoder scratch

The final ADMM iteration releases both FP32 operands as soon as it forms
the projection input. Earlier iterations still need them for dual updates.

```mermaid
flowchart LR
    A[Form projection input] --> B{Final iteration?}
    B -->|Yes| C[Release relaxed and dual] --> D[Project and return factors]
    B -->|No| E[Project] --> F[Update dual and repeat]
```

`encode_mdbf` orthonormalizes randomized-subspace bases with Cholesky
triangular solves and falls back to Householder QR only for rank-deficient
bases. It obtains the truncated singular subspace from `eigh` on the smaller
Gram matrix instead of a rectangular cuSOLVER SVD, applies sign masks in
bounded row chunks, and packs sign bits in 1M-bit tiles. Only factor output
planes remain full-size; no encoder scratch survives the call. Reconstruction
error is preserved within `5.3e-6` on `512x1024` and `1024x2048` FP32
fixtures, while factor bytes can differ in low bits because the singular
subspace basis differs. See [Residual quantizer encode and solver
scratch](kernel-scratch-lifecycle.md#residual-quantizer-encode-and-solver-scratch)
for measurements and limits.

### Storage and dispatch

| Contract | MDBF v1 |
| --- | --- |
| Routing | `METHOD.MDBF`, `FORMAT.MDBF` (`mdbf_v1`). `BACKEND.MDBF_TORCH` is the portable reference; `BACKEND.MDBF_TRITON` runs on CUDA and ROCm. `BACKEND.MDBF_NATIVE` runs handwritten CUDA/HIP kernels on RTX 4090 (SM89), RTX 5090 (SM120), and Radeon AI PRO R9700 (gfx1201). AUTO selects native on those validated devices when the JIT toolchain or prebuilt extension is available, then Triton on other CUDA/ROCm devices, and keeps the Torch reference elsewhere. |
| Geometry | Fixed one-bit sign carriers, `group_size=-1`, arbitrary positive dimensions that fit at least one envelope-ranked path. One or two paths. No alignment requirement on dimensions. |
| Payload | `mdbf_u_signs` and `mdbf_v_signs` store flattened row-major, low-bit-first sign masks. A set bit represents a negative sign. Each path and each sign stream ends at the next byte boundary. Four FP16 envelope buffers store shapes `[P, N, l]`, `[P, r, l]`, `[P, K, l]`, `[P, r, l]`. Optional bias uses FP32. |
| Inference | For each path, decode local factors and compute `(X @ V) @ U.T`. Sum in FP32, add bias once, then round to the FP16, BF16, or FP32 input dtype. Empty batches return the corresponding empty output. |
| Runtime | Torch on CPU, CUDA, ROCm, and MPS; Triton on CUDA and ROCm. On MPS the encoder runs on CPU. The same kernel handles decoding and prefill. Inference retains packed signs and envelopes and reconstructs local factor scratch within each forward. Graph capture and compilation are not declared. |
| Checkpoint | Safetensors with GPT-QModel's `mdbf_v1` layout and an MDBF recipe in the quantization config. OneCompression checkpoint interchange is outside this format. |

The encoder chooses the largest inner rank `r` that fits `target_bits`.
For `P` paths and envelope rank `l`, the weight payload occupies
`P * (ceil(N*r/8) + ceil(K*r/8) + 2*l*(N + K + 2*r))` bytes. Multiply
by eight and divide by `N*K` for the physical bits per weight of that
projection. The budget excludes bias, untouched tensors, and file headers.
Linear and transposed-storage Conv1D projections use the same factorization
across model families. The weight-only pipeline retains incompatible operators
and projections too small for the budget at their source dtype, records the
exclusions, and carries them through save, reload, and resume. Calling the
projection packer directly with an impossible budget raises a shape and budget
error.

The saved one-layer Llama fixture uses 30,416 bytes for 139,264 projection
weights, or 1.747 BPW at a 1.75 BPW budget. This count includes each sign
stream's trailing byte and all four envelope buffers. In a CPU microbenchmark
on a 1024 × 1024 FP32 projection, eager MDBF took 0.54 ms for one token and
2.33 ms for 2,048 tokens. The same decoded weights in a dense linear took
0.011 ms and 1.45 ms respectively. Native CUDA/HIP kernels and the Triton
fallback replace eager factor reconstruction while retaining the same packed
checkpoint and output dtype. The native dispatch contract, architecture
coverage, scratch bounds, and measured A/B results are in the
[MDBF native kernel contract](mdbf-native-kernel.md); the
[MDBF Triton kernel contract](mdbf-triton-kernel.md) covers the fallback and
non-native CUDA/ROCm targets.

[MDBF paper, section 4](https://arxiv.org/html/2512.24545v1) ·
[OneCompression MDBF options](https://fujitsuresearch.github.io/OneCompression/algorithms/mdbf/)

## Quality checks

The offline end-to-end tests compare held-out logits from tiny native models
with their dense references. They cross-check mean `KL(dense ‖ quantized)`
against an independent FP64 calculation, compare QEP and each LPCD scope
against the matching GPTQ recipe, and require identical logits after
reloading. The alternating tests also verify the selected coordinates, the
fixed GPTQ grid, and improvement of each accepted calibration objective.

The quality gate runs the same comparison on a pretrained model and reports
held-out perplexity, KLD, top-k overlap, RMSE, and greedy token agreement.
Use WikiText-2 or provide separate calibration and evaluation text files. This
command reproduces the short MPS check on SmolLM2-135M-Instruct.

```sh
python -m scripts.benchmark_quantization_quality_gate \
  --model HuggingFaceTB/SmolLM2-135M-Instruct --device mps \
  --configs gptq4,qep4,lpcd4,qep_lpcd4,lpcd_qk4,lpcd_vo4,lpcd_ud4,lpcd_pairs4,mdbf \
  --calibration-text README.md --eval-text docs/weight-loader.md \
  --calibration-tokens 1024 --calibration-seq-len 256 --eval-tokens 512 \
  --window 128 --stride 64 --positions 16 --max-batches 4 --max-new-tokens 8 \
  --mdbf-target-bits 1.5 --mdbf-admm-steps 4 \
  --output artifacts/onecompression-quality.json
```

GPTQ uses four bits and group size 128 for every calibration variant below.
The holdout uses 64 sampled logit positions across four windows. Perplexity
and KLD are both lower-is-better.

| Recipe | Perplexity | KL divergence | Top-1 agreement |
| --- | ---: | ---: | ---: |
| Dense FP16 | 73.42 | 0.0000 | 100.0% |
| GPTQ | 84.62 | 0.2308 | 76.6% |
| GPTQ + QEP | 79.28 | 0.1892 | 79.7% |
| GPTQ + closed-form LPCD | 96.20 | 0.2768 | 70.3% |
| GPTQ + QEP + closed-form LPCD | 87.82 | 0.1811 | 70.3% |
| GPTQ + Q/K | 83.31 | 0.2373 | 75.0% |
| GPTQ + V/O | 84.94 | 0.2671 | 71.9% |
| GPTQ + up/down | 84.18 | 0.2315 | 73.4% |
| GPTQ + all three alternating pairs | 83.86 | 0.2496 | 70.3% |

All three pairs together lowered perplexity and increased KLD in this run.
The paired solver guards each calibration reconstruction objective.
Held-out metrics reflect how those layer updates affect the language model.

MDBF at a 1.5 BPW projection budget and four outer ADMM updates measured
14.5665 KLD and zero top-1 agreement on this holdout. Initialization alone
and the default 16 updates produced the same scores. Setting
`--mdbf-admm-reg 1.0` with 16 updates reduced KLD to 12.9224 and top-1
agreement remained zero. The packed reconstruction checks passed. These
pretrained results indicate poor quality at this budget. Rate–quality
comparisons require matched physical bits per weight.

## ARC

Addressable Recall Compaction stores agent tool results and retrieves them by
reference. Its integration point is the agent host's tool history.
[OneCompression ARC guide](https://fujitsuresearch.github.io/OneCompression/user-guide/arc-compaction/)
