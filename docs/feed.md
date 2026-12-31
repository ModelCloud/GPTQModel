# FEED: router-derived calibration for MoE GPTQ

[Documentation index](README.md) · [Project overview](../README.md)

FEED ("No Expert Left Behind: Calibrating MoE Quantization from the Router
Itself", Houji Wen, Jiangyong Yu, Yuan Cheng, Zukang Xu, Zhixuan Chen, Xing Hu,
Jian Yang, Jun Li, and Dawei Yang,
[arXiv:2612.29854v1](https://arxiv.org/abs/2612.29854v1)) augments a sparse MoE
calibration set with synthetic tokens constructed from the router's own weight
differences. It is a calibration option for GPTQ, not a new quantization format
or inference kernel. FEED changes the calibration statistics used to fit the
packed weights. It uses the existing GPTQ checkpoint layout and records the
calibration policy in `meta.feed`.

This implementation follows the paper's Eqs. 5–16 and Algorithm 1. See
[Attributions and citations](citations.md) for the BibTeX entry and
[CREDITS](../CREDITS.md) for the project credits.

## Configuration

```python
from gptqmodel import GPTQModel, QuantizeConfig
from gptqmodel.quantization.config import FeedConfig

qcfg = QuantizeConfig(
    bits=4,
    group_size=128,
    desc_act=False,
    feed=FeedConfig(
        tau=64,                  # augment experts with fewer than 64 real rows
        chunk_rows=2048,         # synthetic rows per deterministic chunk
        reject_target_miss=False,
    ),
)
model = GPTQModel.load("Qwen/Qwen3-30B-A3B", quantization=qcfg)
model.quantize(calibration_config)
```

`tau=None` means infinity: every routed expert is augmented. `tau=0` augments
nothing and produces the same packed tensors as plain GPTQ.
`reject_target_miss=True` enables the strict Eq. 13 retention rule and drops a
pair when its target expert is not selected by the router; the default follows
Algorithm 1 and Eq. 16, adding each synthetic vector to every expert selected
by the router.

## Algorithm

For router rows `w_i`, `w_j` of the linear router weight matrix `W`, FEED builds
the ordered difference direction

```text
u = w_i - w_j
v = RMSNorm(u) = (u / sqrt(mean(u^2) + eps)) * gain
```

in FP32, where `gain` is the model's pre-MoE RMSNorm weight. Zero difference
vectors are skipped and counted. The vector is cast to the model activation
dtype, passed through the model's actual router (including any router bias),
and its selected experts are resolved with deterministic top-k tie breaking
(lower expert index wins).

Real calibration rows are always retained. After the native calibration
forward, each routed expert with fewer than `tau` real rows receives every
synthetic vector whose top-k selection contains that expert. Because a vector
may be selected by several experts, the same vector is delivered once to each
selected expert.

Gate and up projections consume the synthetic vector directly. The down
projection consumes the expert's real intermediate activation computed from the
original gate/up projections and the model's own activation rule; it never
consumes the raw router-derived vector. If gate/up and down are processed in
different subsets, the intermediate rows are staged until the down subset.

The synthetic rows are added after the native forward and before coverage
checks and quantization. They participate in the same unweighted Hessian
accumulation as real rows. When an expert was augmented, the original
low-coverage threshold fallback is bypassed so the synthetic Hessian is not
discarded; zero-sample, zero-trace, and Hessian decomposition failures still
fall back to RTN and are reported through the normal GPTQ diagnostics.

## Calibration flow

| Stage | Plain GPTQ | GPTQ with FEED |
| --- | --- | --- |
| Expert capture | Collect real routed rows | Collect real routed rows and count them against `tau` |
| Down-projection capture | Use the inputs from native replay | Append staged synthetic inputs from the expert's gate/up activation |
| Coverage | Apply the configured low-coverage fallback | Use augmented Hessians when synthetic rows contributed |
| Export | Pack the fitted GPTQ grid | Pack the fitted GPTQ grid and record `meta.feed` |

```mermaid
flowchart TD
    A["GPTQProcessor captures real rows"] --> B["FeedRuntime.complete_subset"]
    B --> C{"Gate/up expert below tau?"}
    C -- No --> G["GPTQ coverage check and solve"]
    C -- Yes --> D["iter_feed_chunks builds and routes FP32-normalized vectors"]
    D --> E["Add selected rows to gate/up Hessians"]
    E --> F["Stage the expert intermediate for the down subset"]
    E --> G
    F --> H["Add staged rows after real down capture"]
    H --> G
    G --> I["clear_cache_data releases layer tasks and staged rows"]
```

## Runtime diagnostics

After quantization, `model.feed_diagnostics["layers"]` contains one record per
routed-expert container and layer:

```python
{
    "layer_index": 0,
    "container": "mlp.experts",
    "model_type": "qwen3_moe",
    "real_samples": {"mlp.experts.0": 42},
    "augmented_experts": [0, 1],
    "candidate_pairs": 12,
    "zero_differences": 0,
    "target_hits": 12,
    "synthetic_rows": 24,
}
```

The payload is runtime-only and is not written into the checkpoint config.

## Supported models and limits

FEED currently supports GPTQ with native routing on `qwen3_moe`, `qwen2_moe`,
`mixtral`, and `gpt_oss`. Quantization rejects other model families before
preparing the calibration dataset.

Configuration validation rejects:

- non-GPTQ methods, `desc_act=True`, W4A activation streams, preprocessors and
  smoothers, mock quantization, GSQ, and GPTQ solver variants that replace the
  plain GPTQ solve, and DRQ code refinement;
- MoEQuant AGQ row weighting, which conflicts with FEED's unweighted rows;
  EBSS calibration remains compatible;
- routing bypass or routing override, which remove the native router from
  calibration;
- per-module `dynamic` overrides for `feed`;
- quantization with `checkpoint=`, because the resume state does not contain
  the staged down-projection rows.

## Scratch behavior

`iter_feed_chunks` casts only the selected `(i, j)` router pair rows to FP32
and subtracts them in place instead of materializing the entire router weight
in FP32. It also processes each pair chunk in row tiles of at most 2M elements
(8 MiB in FP32), so the pair differences and the caller's norm never expand to
the full synthetic chunk; `norm` must preserve each row independently. Pair
order, zero-difference skips, FP32 differences, cast vectors and deterministic
top-k tie order are unchanged. See
[quantization helper scratch](kernel-scratch-lifecycle.md#quantization-helper-scratch)
and
[calibration capture and producer amax scratch](kernel-scratch-lifecycle.md#calibration-capture-and-producer-amax-scratch).

FEED adds no persistent checkpoint tensors and no inference-time work.
