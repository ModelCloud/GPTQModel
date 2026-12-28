# QEP, residual LPCD, and MDBF

GPT-QModel implements these algorithms from the published equations. QEP and
LPCD change the calibration target and use the existing GPTQ checkpoint layouts.
MDBF has a separate packed format.

| Algorithm | Supported workflow |
| --- | --- |
| QEP | Sequential GPTQ or GPTQ with JointQ. Calibration pairs dense and replay activations. Routed experts and embeddings use the base quantizer. |
| Residual LPCD | Sequential GPTQ on native Llama and Qwen3. Refines the attention output and MLP down projections. Can run with QEP. |
| MDBF | Calibration-free weight-only packing and eager Torch inference. Each projection has a budget covering signs and envelopes. |

## QEP and residual LPCD

```python
from gptqmodel import CalibrationConfig, GPTQConfig, GPTQModel, LPCDConfig, QEPConfig

recipe = GPTQConfig(
    bits=4,
    group_size=128,
    qep=QEPConfig(perccorr=0.5, percdamp=0.01),
    lpcd=LPCDConfig(),
)
model = GPTQModel.load("your-llama-checkpoint", quant=recipe)
model.quantize(CalibrationConfig(dataset=calibration_rows))
model.save("llama-gptq")
```

Use `qep` alone for GPTQ plus JointQ. Both options support `device` for
staging the dense calibration captures and default to CPU staging. Set
`perccorr=0` to disable an option. QEP applies to eligible projections by
default. Use `exclude_layer_keywords` to omit layers from QEP.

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

Residual LPCD uses the single-update residual objective from Section 4.3 of
the paper. Support covers the default closed-form residual mode. Alternating
Q/K, V/O, and up/down sweeps are outside this implementation. The paired
calibration recipes require sequential replay. The native pass prevents
durable calibration resume. Rotation, weighted sink rows, and other
calibration refinements with overlapping objectives are unsupported.

[QEP paper, sections 5.1–5.3](https://arxiv.org/html/2504.09629v3) ·
[LPCD paper, sections 3.4 and 4.3](https://arxiv.org/html/2512.01546v1) ·
[OneCompression LPCD options](https://fujitsuresearch.github.io/OneCompression/algorithms/lpcd/)

## MDBF

```python
from gptqmodel import GPTQModel, MDBFConfig

recipe = MDBFConfig(target_bits=1.25, envelope_rank=2, paths=1, device="cpu")
model = GPTQModel.load("your-dense-checkpoint", quant=recipe)
model.quantize()
model.save("model-mdbf")
reloaded = GPTQModel.load("model-mdbf", device="cpu")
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

### Storage and Torch dispatch

| Contract | MDBF v1 |
| --- | --- |
| Routing | `METHOD.MDBF`, `FORMAT.MDBF` (`mdbf_v1`), `BACKEND.MDBF_TORCH`. AUTO selects the same Torch implementation for this format. |
| Geometry | Fixed one-bit sign carriers, `group_size=-1`, arbitrary positive dimensions that fit at least one envelope-ranked path. One or two paths. No alignment requirement on dimensions. |
| Payload | `mdbf_u_signs` and `mdbf_v_signs` store flattened row-major, low-bit-first sign masks. A set bit represents a negative sign. Each path and each sign stream ends at the next byte boundary. Four FP16 envelope buffers store shapes `[P, N, l]`, `[P, r, l]`, `[P, K, l]`, `[P, r, l]`. Optional bias uses FP32. |
| Inference | For each path, unpack local factors and compute `(X @ V) @ U.T`. Sum in FP32, add bias once, then round to the FP16, BF16, or FP32 input dtype. Empty batches return the corresponding empty output. |
| Runtime | Eager Torch on CPU, CUDA, ROCm, and MPS. On MPS the encoder runs on CPU. The same path handles decoding and prefill. Inference retains packed signs and envelopes and reconstructs factors within each forward. There is no custom kernel, architecture dispatch, or graph-capture contract. |
| Checkpoint | Safetensors with GPT-QModel's `mdbf_v1` layout and an MDBF recipe in the quantization config. OneCompression checkpoint interchange is outside this format. |

The encoder chooses the largest inner rank `r` that fits `target_bits`.
For `P` paths and envelope rank `l`, the weight payload occupies
`P * (ceil(N*r/8) + ceil(K*r/8) + 2*l*(N + K + 2*r))` bytes. Multiply
by eight and divide by `N*K` for the physical bits per weight of that
projection. The budget excludes bias, untouched tensors, and file headers.
A projection that cannot fit the requested envelope rank raises a shape
and budget error. Dynamic exclusions can leave small projections dense.

The saved one-layer Llama fixture uses 30,416 bytes for 139,264 projection
weights, or 1.747 BPW at a 1.75 BPW budget. This count includes each sign
stream's trailing byte and all four envelope buffers. In a CPU microbenchmark
on a 1024 × 1024 FP32 projection, eager MDBF took 0.54 ms for one token and
2.33 ms for 2,048 tokens. The same decoded weights in a dense linear took
0.011 ms and 1.45 ms respectively. Eager unpacking trades latency for
persistent weight storage.

[MDBF paper, section 4](https://arxiv.org/html/2512.24545v1) ·
[OneCompression MDBF options](https://fujitsuresearch.github.io/OneCompression/algorithms/mdbf/)

## ARC

Addressable Recall Compaction stores agent tool results and retrieves them by
reference. Its integration point is the agent host's tool history.
[OneCompression ARC guide](https://fujitsuresearch.github.io/OneCompression/user-guide/arc-compaction/)
