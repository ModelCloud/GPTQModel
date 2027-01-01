# EXL3 Hessian conditioning, output-channel scaling and proxy error

GPT-QModel's EXL3 quantizer couples weight regularization (`regularize`), the
FP64 Hessian congruence (`regularize_and_transform_hessian_` +
`restore_hessian_symmetry_`), block-16 LDLQ (`block_ldl` + `ldlq`) and the
post-quantization error metrics (`block_trace` + `reconstruction_error_metrics`).

`quantize_exl3` prepares the normalized covariance `H_mean` first, runs
`regularize` to choose bounded output scales `sv` and input scales `su`, and
then builds the search-space Hessian `H_t` and its factor `L` conjugated by the
unit-RMS signed input scales `su_norm`. LDLQ therefore minimizes, and the
reported `hessian_weighted_relative_error` measures, error in dequantized weight
space (before the FP16 cast of `suh`/`svh`) instead of unscaled search-space
residuals. The serialized EXL3 tensors (`trellis`, `suh`, `svh`, `mcg`/`mul1`)
and every inference kernel are unchanged.

## 1. Previous flow: sign-only Hessian and unfloored output scales

`finalize_capture_H` transformed `H` and factored `L` using sign-only `su`
before `regularize` computed the channel magnitudes `|su|` and `|sv|`. On
matrices with dead ReLU² output columns and strongly skewed input activations
(for example Ergo's non-gated `relu2` experts), `sqrt(H_diag)` hid single-channel
variance spikes, the unfloored `weight /= sv` amplified dead columns before the
right Hadamard transform smeared them into live ones, and both LDLQ and the proxy
omitted `D_u` and `D_v`.

```mermaid
flowchart TD
    A["quantize_exl3 (before)"] --> B["finalize_capture_H<br/>sign-only S_u, H_t = Q_k S_u (H_mean + reg I) S_u Q_k<br/>L = block_ldl(H_t)"]
    B --> C["regularize<br/>skew on sqrt(H_diag)<br/>sv = rms / mean(rms), guard only 1e-30"]
    C --> D["ldlq(weight_r, L)<br/>optimizes unscaled E^T H_t E"]
    D --> E["block_trace(E, H_t) / block_trace(W_r, H_t)<br/>omits D_u and D_v"]
    C -. "dead cols < 1e-3 + spike" .-> F["Blown-up su + FP16 svh subnormals<br/>proxy blind to the real error"]
    style F fill:#fee,stroke:#b22
```

## 2. Current flow: prepared H, bounded `sv`, `D_u`-conjugated `H_t`, weight-space proxy

```mermaid
flowchart TD
    Entry["quantize_exl3"] --> Body["_quantize_exl3_body"]
    Body --> P1["prepare_capture_H<br/>_prepare_capture_H_locked:<br/>H_mean = H / count, raw_diag, su signs, raw_q_fallback<br/>keep H_mean on CPU unless single_use"]
    P1 --> P2["regularize(weight_r, su_signs, sv_signs, raw_diag)"]
    P2 --> Skew{"apply_out_scales is None<br/>and not raw_q_fallback?"}
    Skew -- "Yes" --> Energy["top-2% share of H_diag energy<br/>(no sqrt) < 0.15"]
    Skew -- "No" --> Explicit["explicit bool<br/>(False on raw_q_fallback when None)"]
    Energy --> OutScale["live-column mean:<br/>ref = sum(r^2) / sum(r)<br/>live >= 0.10 * ref, clamp >= 0.10<br/>exact-zero columns -> sv = 0"]
    Explicit --> OutScale
    OutScale --> NormSu["_normalize_su_for_hessian<br/>su_norm = su / rms(su)"]
    NormSu --> P3["finalize_capture_H(..., su_scale=su_norm)<br/>regularize_and_transform_hessian_ (FP64):<br/>H_eff = D_u S_u H_mean S_u D_u<br/>H_t = Q_k (H_eff + sigma_reg * mean(diag(H_eff)) I) Q_k"]
    P3 --> CheckFB{"raw_q_fallback or<br/>effective diag mean < 1e-20?"}
    CheckFB -- "No" --> LDL["block_ldl(H_t, 16)"]
    CheckFB -- "Yes" --> FB["fallback_quant(weight_r)"]
    LDL --> RunLDLQ["ldlq(weight_r, L)"]
    RunLDLQ --> Proxy["_resolve_hessian_proxy_metrics:<br/>E_out = E Q_n diag(sv), W_out = W_r Q_n diag(sv)<br/>subtract reg_addend * _chunked_frobenius_sq(.), scale by su_rms^2"]
    Proxy --> Cancel{"den_unreg > 1e-4 * den_reg<br/>and num_unreg >= 0?"}
    Cancel -- "Yes" --> OkMetric["hessian_metric_status = ok<br/>hessian_domain = dequantized_weight_space"]
    Cancel -- "No, regularized trace valid" --> RegFB["hessian_metric_status = regularized_fallback<br/>hessian_domain = regularized_dequantized_weight_space"]
    Cancel -- "No, trace non-finite or negative" --> Bad["hessian_metric_status = unreliable_trace<br/>proxy_err = -1.0"]
    FB --> FBMetric["unweighted reconstruction MSE<br/>hessian_metric_status = not_applicable_fallback"]
    OkMetric --> Pack["pack_trellis + suh/svh (FP16)"]
    RegFB --> Pack
    Bad --> Pack
    FBMetric --> Pack

    P3 -. "invalid tensor / sigma / symmetry" .-> Err["ValueError / RuntimeError"]
    Proxy -. "CUDA OOM" .-> OOM["hessian_metric_status = out_of_memory<br/>proxy_err = -1.0"]
    style Err fill:#fee,stroke:#b22
    style OOM fill:#fee,stroke:#b22
    style Bad fill:#fee,stroke:#b22
    style RegFB fill:#fff4e5,stroke:#c77700
    style FB fill:#fff4e5,stroke:#c77700
```

## 3. Replaced mechanisms

Line numbers refer to `gptqmodel/exllamav3/modules/quant/exl3_lib/quantize.py`
before and after this change.

| Mechanism | Before | After |
|---|---|---|
| Skew test for `apply_out_scales=None` | `:1460`: top-2% share of `sqrt(H_diag)` `< 0.15`, which compresses a single-channel variance spike by `1/sqrt(k)` | `:1749-1790`: top-2% share of `H_diag` energy (FP64, clamped `>= 0`) `< EXL3_OUT_SCALE_SKEW_CUTOFF` |
| Output-channel scale normalization | `:1475-1486`: divide by the all-column `mean(out_rms)`, guard only `< 1e-30`; dead ReLU² columns were amplified by up to ~1e5x and produced FP16 subnormals in `svh` | `:1792-1810`: normalize by the mean of live columns (`ref = sum(r^2)/sum(r)`, live `>= 0.10 * ref`), floor at `EXL3_OUT_SCALE_MIN = 0.10`; exact-zero columns keep `sv = 0` |
| Hessian scaling and regularizer placement | `:965` + `:998-1013`: `finalize_capture_H` ran before `regularize`, with sign-only `su`, and added `reg * I` before the sign flips | `:924-990`, `:1008-1090`, `:2004-2080`: `prepare_capture_H` -> `regularize` -> `_normalize_su_for_hessian` -> `finalize_capture_H(..., su_scale=su_norm)`. `D_u S_u H_mean S_u D_u` is formed before `sigma_reg * mean(diag(H_eff)) * I` is added and before the FP64 Hadamard congruence, so `cond(H_t) <= k / sigma_reg + 1` even with dead input rows |
| Reused `H_data` (Q/K/V share one capture) | `:1013`: returned the first projection's `H_t` and `L` verbatim | `:1129-1255`: unless `single_use`, keep `H_mean` on CPU and re-conjugate it with each projection's `su_norm`. The raw-capture fallback (`raw_q_fallback`) is kept separate from a projection's low-effective-energy fallback (`_cached_q_fallback`), so one degenerate projection never forces the others onto `fallback_quant` |
| Hessian-weighted proxy | `:1779-1786`: `block_trace(E, H_t) / block_trace(W_r, H_t)` in unscaled search space | `:1618-1747`, `:2120-2190`: transform `E` and `W_r` by `Q_n diag(sv)` (skipped when orthogonal), subtract `reg_addend * _chunked_frobenius_sq(.)` (1024-row blocks), scale by `su_rms^2` and resolve through `_resolve_hessian_proxy_metrics` |

## 4. Failure and fallback contracts

| Condition | Contract |
|---|---|
| Raw capture `count == 0` or `diag_mean < 1e-20` | `H_data["raw_q_fallback"] = True`; every projection sharing `H_data` takes `fallback_quant` with `hessian_metric_status="not_applicable_fallback"` and `hessian_proxy_precision=None`. |
| One projection's effective diagonal mean `< 1e-20` on shared `H_data` | Only that projection takes `fallback_quant`. `H_data["raw_q_fallback"]` and `H_data["q_fallback"]` stay `False`, so later projections still get the skew test and full LDLQ from `H_data["H_mean"]`. |
| Non-square or wrong-dtype `H`, invalid `sigma_reg`, missing symmetry contract | `regularize_and_transform_hessian_` / `restore_hessian_symmetry_` raise `ValueError` or `RuntimeError`. |
| Undamped cancellation (`den_unreg <= 1e-4 * den_reg`) or negative undamped numerator | Never reported as `status="ok"` in `dequantized_weight_space`. With a positive, finite regularized trace: `hessian_metric_status="regularized_fallback"`, `hessian_domain="regularized_dequantized_weight_space"`, `reported_metric_kind="regularized_hessian_weighted_relative_error"`. Otherwise `hessian_metric_status="unreliable_trace"`, `None` metrics and `proxy_err=-1.0`. `validate_exl3_hessian_metrics` accepts `regularized_fallback` for calibrated modules (the quantization is complete; only the proxy is regularized) and rejects `unreliable_trace`. |
| Proxy vs packed FP16 scales | `hessian_proxy_precision="fp32_pre_fp16_cast"`: the proxy uses FP32 `su`/`sv` before the FP16 `suh`/`svh` cast. At `K=8` (~2e-6 trellis NMSE) the FP16 scale rounding (~2.4e-4 relative step) adds a ~9e-7 replay floor outside the proxy. |
| CUDA OOM during the proxy traces | `hessian_metric_status="out_of_memory"`, `proxy_err = -1.0`, packing continues. |

## 5. Measured GPU validation

NVIDIA RTX PRO 6000 Blackwell (SM120), `mul1`, `sigma_reg=0.025`, `seed=787`,
real `Amazon-FMR/Ergo-bf16` weights. `L56 E167` uses 29,215 calibration rows and
5,837 held-out rows. "Cal" is the FP64 direct-GEMM output NMSE on the calibration
rows; "held-out" is the BF16 direct output NMSE on held-out rows.

| Projection | Arm (`apply_out_scales`) | Used out_scales | Proxy | Cal NMSE | Held-out NMSE | Proxy / cal | `svh` subnormals |
|---|---|---|---:|---:|---:|---:|---:|
| `L56 E167 up_proj` (K4) | Before (`None`) | `True` | 0.01965% | 2.30515% | 2.38634% | 0.0085x | 848 |
| `L56 E167 up_proj` (K4) | After (`None`) | `False` | 0.06811% | 0.06824% | 0.10136% | 0.9980x | 0 |
| `L56 E167 up_proj` (K4) | After (`True`) | `True` | 0.03437% | 0.03451% | 0.05133% | 0.9958x | 0 |
| `L56 E167 down_proj` (K4) | Before (`None`) | `True` | 0.08221% | 0.04959% | 0.08540% | 1.6577x | 0 |
| `L56 E167 down_proj` (K4) | After (`None`) | `False` | 0.04864% | 0.04879% | 0.07359% | 0.9968x | 0 |
| `L01 E0 up_proj` (K4) | Before (`None`) | `True` | 0.24762% | 0.25478% | 0.88572% | 0.9719x | 75 |
| `L01 E0 up_proj` (K4) | After (`None`) | `True` | 0.06880% | 0.06910% | 0.26558% | 0.9956x | 0 |
| `L53 shared_up_proj` (K6) | Before (`None`) | `True` | 0.00214% | 0.01370% | 0.01586% | 0.1560x | 653 |
| `L53 shared_up_proj` (K6) | After (`None`) | `False` | 0.00287% | 0.00299% | 0.00488% | 0.9584x | 0 |
| `L53 shared_up_proj` (K8) | Before (`None`) | `True` | 0.00015% | 0.00110% | 0.00175% | 0.1409x | 653 |
| `L53 shared_up_proj` (K8) | After (`None`) | `False` | 0.00020% | 0.00029% | 0.00081% | 0.7050x | 0 |

## 6. Contracts preserved

- `hessian_numerical_contract` stays `"signed-block-hadamard-congruence-fp64-v1"`
  and `hessian_regularization_placement` stays `"before-fp64-congruence"`.
- `reconstruction.domain` stays `"regularized_exl3_search_space"`.
- Serialized EXL3 tensors and all EXL3 inference kernels are unchanged, so
  existing checkpoints load as before.

### Reusing a capture across damping policies

| Transition | Previous behavior | Current behavior |
|---|---|---|
| Same signed input scales, different `sigma_reg` | Reused the first factor and its diagnostic addend | Rebuilds the factor and regularized diagonal from the retained covariance |
| Different signed scales on a reusable capture | Recomputed the factor without updating the cache | Replaces the single cached projection result under the capture lock |
| Private factor consumed by quantization | Caller inspected and cleared the cached factor | Finalization transfers the working factor directly to its consumer |

```mermaid
flowchart LR
    A[prepare_capture_H] --> B[regularize weights and normalize input scales]
    B --> C{Matching scales and damping?}
    C -->|Reusable cache hit| D[Return cached factor and metric metadata]
    C -->|Miss| E[Transform normalized covariance and factorize]
    E -->|Reusable| F[Publish one host-backed result]
    E -->|Private| G[Transfer factor to LDLQ]
```

The MLX projection pipeline applies the live-channel scale floor and energy skew test before factorization. For calibrated projections it uses the shared host FP64 congruence before MLX block LDL. Its proxy measures FP64 quadratic forms on the reconstruction in the original coordinates. An invalid trace raises a diagnostic error.

## 7. Bounded solver scratch

The solver metrics and FP64 congruence in `quantize.py` now stream bounded row,
column and tile chunks instead of staging full `K x N` or `C x C` planes; see
[EXL3 quantization solver scratch](kernel-scratch-lifecycle.md#exl3-quantization-solver-scratch)
for the old and new flows, peak-memory measurements and tests. The tiled
`regularize_and_transform_hessian_` computes the same FP64 congruence and
symmetrization per 1024 x 1024 tile pair and differs from the full-plane FP64
result by at most FP32 round-off (measured <= 3.7e-9 absolute on RTX 4090 and
RTX 5090). Quantized weights, `trellis`, `suh` and `svh` remain bitwise
identical, and the diagnostic metadata keys are unchanged.
