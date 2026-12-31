# QESC router calibration

[Documentation index](README.md) · [Project overview](../README.md)

QESC adds router calibration for MoE models on top of the ordinary GPTQ expert
solve. GPT-QModel independently implements the method from sections 4 and 6.1
of the paper. No official reference implementation was identified.

Yuanteng Chen, Yuantian Shao, Peisong Wang, and Jian Cheng,
*EAC-MoE: Expert-Selection Aware Compressor for Mixture-of-Experts Large Language Models*,
[ACL 2025](https://aclanthology.org/2025.acl-long.633/) · [arXiv:2508.01625v1](https://arxiv.org/abs/2508.01625v1) · [BibTeX](citations.md).

## Configuration

```python
from gptqmodel import QuantizeConfig

qcfg = QuantizeConfig(
    method="qesc",
    bits=4,
    group_size=128,
    qesc_top_k=20,   # required: teacher Top-K width K
    qesc_steps=20,
)
```

`qesc_top_k` is the teacher mask width `K`, not the runtime top-k count `k`.
It must be supplied explicitly; Mixtral's unlisted `K` is never inferred from
its runtime `k=2`.

QESC exports standard GPTQ checkpoints and reuses GPTQ packing and kernels.
Router weights stay unquantized in their original dtype and are saved as
ordinary dense tensors.

## Objective

For router inputs `X` from the original model and `Xq` from the quantized
prefix, with original router weight `W0` and candidate weight `W`:

```
T = X W0ᵀ
S = Xq Wᵀ
M[t, e] = 1{e ∈ TopK(T[t, :])}
L = ||M ⊙ (S - T)||²_F / (N K)
```

The optimizer starts at `W0`, runs fixed-step full-batch gradient descent on
an FP32 copy (or an FP64 copy for FP64 router weights), and writes the rounded
result back in the original dtype after checking that it is finite. QESC
disables ambient autocast for calibration and replay. The step size is
`N K / (2 ||Xq||²_F)`. Zero student input leaves the weight unchanged. Ties
resolve to the lower expert index. Padding rows are excluded from teacher
and student calibration.

When the router is on MPS, calibration ranks FP64 teacher logits on their
source device and casts the selected values to FP32 before transfer.

Equation 5 in the paper uses the same `W` notation on both sides. The
production objective above freezes the teacher at `W0`. The internal
`shared_w` control uses `(Xq - X) Wᵀ` and sets the step size from the norm of
that input difference.

## Lifecycle

1. Before any model weight is quantized, the original model runs the prepared
   calibration batches and records each router's teacher Top-K values and
   expert indices. Padding rows are excluded.
2. The layer's attention subset is quantized first.
3. Before the routed-expert subset captures inputs, QESC runs one serial
   calibration replay with Hessian capture suppressed. Each router's inputs
   are paired with the corresponding teacher batches and validated.
4. The normal routed-expert capture pass then runs under the updated router,
   and the experts use the ordinary GPTQ solve.

```mermaid
flowchart TD
    A["BaseQModel.quantize"] --> B["collect_qesc_teacher_cache"]
    B -->|Valid router logits| C["GPTQProcessor quantizes attention"]
    B -->|Unsupported router or capture| X["Raise before quantizing layers"]
    C --> D["QESCProcessor.prepare_subset_forward_capture"]
    D -->|Matched batches| H["qesc_calibrate_from_batches"]
    D -->|Batch mismatch| Y["Raise before router write-back"]
    H -->|Valid captures| I["_qesc_solve_batches"]
    H -->|Invalid capture| Y
    I -->|Invalid loss or weight| Y
    I -->|All router updates ready| J["Write router weights and release teacher captures"]
    J --> E["Replay experts with calibrated routing"]
    E --> F["GPTQ solve and pack"]
    F --> G["Save GPTQ tensors and dense router weights"]
```

| Stage | GPTQ | QESC |
| --- | --- | --- |
| Before layer processing | Prepare calibration batches | Also capture frozen teacher Top-K targets |
| After quantizing layer attention | Capture routed-expert inputs | Calibrate the router, then capture routed-expert inputs |
| Export | Pack GPTQ tensors | Pack the same GPTQ layout and save the calibrated dense router |

Each router's teacher tensors are released after calibration. Checkpoints
contain the calibrated router weights and the QESC configuration.

## Calibration scratch

| Stage | Previous prepass | Current prepass |
| --- | --- | --- |
| Solver inputs | Concatenate all student rows and teacher fields | Read ordered slices of the captured batches, staging rows that cross a batch boundary |
| Teacher data on the solver device | Transfer the entire prepared Top-K mask | Transfer the current chunk from CPU captures and validate precomputed masks in chunks |
| Optimizer step | Accumulate across all valid token rows | Accumulate across the same global row order and update the weight copy once per step |

Router calibration reuses a chunk-sized logits buffer for the sparse gradient
mask. The `shared_w` control prepares expert indices from the original teacher
precision and uses a zero target. Teacher Top-K selection, projection
verification, and finiteness checks use bounded chunks. See
[QEP, LPCD and QESC quantization scratch](kernel-scratch-lifecycle.md#qep-lpcd-and-qesc-quantization-scratch).

## Router support

QESC accepts routers whose selection is plain Top-K over logits derived from
the router input and a 2-D router weight. Router discovery recognizes modules
with `Router`/`Gate` class names, modules exposing `top_k`, and linear modules
named `router`.

The teacher verifies that the router exposes its bias-free linear projection.
The implementation rejects probability-only outputs, router bias, non-zero
correction bias, group-limited Top-K, and unsupported extra tensor inputs.

## Limitations

- The checkpoint uses the existing GPTQ word-packed layout. The paper's compact
  per-row bitstream and its `2.14`/`3.15`/`4.16` BPW layout are not implemented;
  do not report those rates for QESC checkpoints.
- The teacher Top-K cache scales with calibration tokens, Top-K width, and
  router count. Per-router entries are released as each layer calibrates.
- Layer checkpoint resume is not supported because teacher capture runs before
  the first layer is quantized.
- Expert dead-column handling and decomposition failure policy follow the
  existing GPTQ implementation.
- `desc_act`, activation quantization, rotation, preprocessors, and MoE routing
  overrides are rejected. Disk offload and data-parallel replay are disabled.
- `true_sequential=False`, embedding quantization (`embed=`), `requantize()`,
  attention-sink exclusion, and native floatx source checkpoints are rejected.
  Dynamic overrides are limited to GPTQ expert-grid fields such as `bits`,
  `group_size`, `sym`, damping, `static_groups`, `mse`, and `fallback`.
- Attention quantization must run before the routed-expert subset for each
  layer, which is the normal ordering in the model definitions used here.

## Validation

The original validation run measured these end-to-end scores by reloading
saved checkpoints and evaluating causal-LM loss on fixed WikiText-2
(`wikitext-2-raw-v1`) test windows. Dense, GPTQ, and QESC used the same
4-bit symmetric configuration with group size 128 and `desc_act=False`.

| Model | Calibration | Eval windows | Dense PPL | GPTQ PPL | QESC PPL |
| --- | --- | ---: | ---: | ---: | ---: |
| TinyMoE-100m-2x8 | 32 x 256 tokens | 64 x 256 tokens | 210.94 | 213.40 | 212.23 |
| OLMoE-1B-7B-0924 | 16 x 256 tokens | 128 x 256 tokens | 14.370 | 15.394 | 15.251 |

For OLMoE, QESC used `qesc_top_k=20` and 20 steps. Across the 128 evaluation
windows, the paired mean NLL difference (QESC minus GPTQ) was `-0.00933` with
paired standard error `0.00261` (80 of 128 windows improved). For the TinyMoE
fixture, QESC used `qesc_top_k=4` and 20 steps.

These are held-out validation slices rather than a full benchmark suite; they
show that the router calibration improves over the same GPTQ expert solve
without changing the checkpoint layout.
