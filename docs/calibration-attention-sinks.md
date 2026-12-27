# Calibration attention-sink policy

`CalibrationConfig.attention_sink` is a sequence of `SinkTokenPolicy` entries.
Each policy selects one token and either drops its attended calibration rows
(`exclude`) or keeps them with a larger GPTQ Hessian row weight (`weight`).
`token_id=None` (the default) selects the tokenizer's BOS token: the leading
BOS and every document-boundary BOS of concatenated calibration. An explicit
non-negative `token_id` (for example `128009` for a model whose sink is another
special token) selects that token wherever it is attended. An explicit
`token_id` requires an explicit `exclude` or `weight`, because the per-model
default exclusion below is defined for BOS only. The default config is
`(SinkTokenPolicy(),)`, a single BOS policy that defers to the model; an empty
sequence disables sink handling. Several policies may be listed for different
sink tokens, but each token id may appear only once.

Exclusion removes the selected attention-sink tokens from every calibration
statistic: Hessians (GPTQ, GPTAQ/FOEM `H` and `dXXT`, QQQ, MACaQ, the EXL3
capture), AWQ activation features (token-row sample, `x_mean`, scale-search
loss), and the token totals used for averaging and the zero-sample fallback
threshold. The tokens still run through every forward, so later tokens keep
attending to them.

## Default: per model, off unless measured (#6498)

`SinkTokenPolicy.exclude` defaults to `None` on the default BOS policy, which defers to the model
definition. A definition opts in by listing quantization methods in
`attention_sink_exclusion_methods` in its **own** class body (subclasses do not
inherit it) and may narrow it with an `attention_sink_exclusion_applies(config)`
predicate. Every other model resolves to `False` and writes the same checkpoint
as before (digest-identical: Qwen2.5-0.5B-Instruct GPTQ). An explicit `True` /
`False` always wins; weight-only runs and staged GSQ resolve to `False`.

Llama opts in for GPTQ and QQQ on Llama 3 checkpoints only (`rope_type == "llama3"`).
4-bit g128 GPTQ, 128 wikitext2 train rows, wikitext2 test perplexity:

| checkpoint | sinks kept | sinks excluded |
| --- | --- | --- |
| Llama-3.2-1B-Instruct (`desc_act=True`) | 53.85 | **15.05** |
| Llama-3.2-1B (`desc_act=True`) | 130.05 | **12.51** |
| Llama-3.1-8B-Instruct (`desc_act=True`) | 14.01 | **7.46** |
| TinyLlama-1.1B-Chat (Llama 2 architecture, not opted in) | **9.02** | 9.14 |

QQQ builds the same calibration Hessian without group-aware ordering, so Llama
3 opts in for QQQ as well. Llama-3.2-1B, QQQ 4-bit g128, 128 C4 rows,
wikitext2 test perplexity over 2048-token windows (fp16: 9.75):

| checkpoint | sinks kept | sinks excluded |
| --- | --- | --- |
| Llama-3.2-1B (QQQ) | 1105.22 | **11.55** |

The Llama 3 BOS row dominates the GPTQ Hessian of layer 0 `down_proj` (its
diagonal is ~40,000x the median), and the error GPTQ propagates from it
saturates that module. A row-norm rule cannot replace the BOS-id rule: Qwen's
large first-token rows carry useful signal, and dropping them costs Qwen2.5-0.5B
about 0.4-0.5 perplexity.

```mermaid
flowchart TD
    A["SinkTokenPolicy.exclude"] --> B{"value"}
    B -- "True / False" --> Z["use it"]
    B -- "None (default)" --> C{"definition's own<br/>attention_sink_exclusion_methods<br/>has the run's method?"}
    C -- no --> F["False: unchanged quantization"]
    C -- yes --> D{"calibrated run, not staged GSQ,<br/>attention_sink_exclusion_applies(config)?"}
    D -- no --> F
    D -- yes --> T["True: drop every attended BOS<br/>(logged; meta records it)"]
```

## Which tokens are sinks

Measured at the input of `layers.1.mlp.down_proj` (fp32, 8 C4 documents,
`tests/test_calibration_attention_sinks.py` pins the rule, not these numbers):

| model | leading BOS | leading text token | BOS inside a row | median token |
| --- | --- | --- | --- | --- |
| Llama-3.2-1B-Instruct | 1161 | 445 | 755 | 1.7 |
| Llama-3.2-1B | 624 | 1124 | 515 | 1.9 |
| Qwen2.5-0.5B-Instruct (no BOS token) | - | 10.5 | - | 5.9 |

A BOS token is a sink wherever it appears. Concatenated calibration
(`CalibrationConfig.concat_size`) tokenizes every document with its own BOS: on 32 C4
documents packed into 2048-token windows with the Llama tokenizer, 1 of 8
windows starts with BOS and the windows hold 31 more BOS tokens at document
boundaries. The excluded set is therefore every attended position whose token
is `tokenizer.bos_token_id`: the leading BOS of a row (the first non-pad token
of a left-padded row) and every BOS inside a row.

Nothing else is excluded. A tokenizer without a BOS token (Qwen2/2.5/3) has no
sink to drop: the run logs a warning and its checkpoint is bitwise identical to
the default one. An earlier rule also dropped the first token of every row
whatever its id; on Qwen2.5-0.5B-Instruct that removed a real text token and
raised GPTQ wikitext-2 perplexity from 21.17 to 23.26 (issue #4459).

## Flow

```mermaid
flowchart TD
    Q["BaseQModel.quantize(CalibrationConfig(attention_sink=[SinkTokenPolicy(exclude=True)]))"] --> C["BaseQModel._quantize_with_calibration<br/>CalibrationConfig.bind(prepare_dataset)"]
    C --> P["LoopProcessor.__init__<br/>_compute_attention_sink_positions: per-batch [B,S] BOS positions<br/>total_calibration_tokens -= excluded"]
    P --> F["ForwardExecutor / forward_batch_worker<br/>keep_mask = normalize_seq_mask(attention_mask)"]
    F --> K["LoopProcessor.calibration_keep_mask<br/>utils.attn_mask.exclude_attention_sinks"]
    K --> T["ModuleLooper._set_processor_mask<br/>_mask_tls.value = calibration mask<br/>_mask_tls.padding_value = padding mask"]
    T --> G["GPTQProcessor hook (GPTQ, GPTAQ, FOEM)<br/>NativeProcessor per-sample split"]
    T --> W["ModuleLooper._masked_hook_wrapper<br/>QQQ, MACaQ, EXL3 capture"]
    W --> R["LoopProcessor.calibration_rows<br/>flattened [B*S, H] inputs"]
    T --> A["AWQProcessor._apply_active_keep_mask_to_feature<br/>_token_row_source_structure"]
    T --> S["FP8GSQProcessor capture mask"]
    T --> D["active_padding_mask: MoE padding zeroing,<br/>NVFP4 activation amax, EXL3/DeepSeek-V4 router evidence"]
    K -. "option off, no BOS in the batch,<br/>or no BOS token" .-> I["returns keep_mask unchanged (same object)"]
    style D fill:#e8f0ff,stroke:#3366cc
    style I fill:#e8ffe8,stroke:#339933
```

## Before and after

Before, the option was `GPTQConfig.exclude_attention_sinks` (#4440) and only the
plain GPTQ Hessian honoured it (`GPTQ._attention_sink_row_keep`, called from
`GPTQ.process_batch`): it dropped position 0 of a 3-D batch when the
calibration `input_ids` showed BOS there (#4459). That lookup read
`processor.calibration_dataset` from the forward hook, after `ModuleLooper` had
already released it, so in a real `quantize()` run nothing was ever excluded
(#4568); #4610 then cached that per-batch decision inside `GPTQProcessor`.
Every other method rejected the field (#4447), so GPTAQ, FOEM, QQQ,
AWQ, MACaQ and EXL3 had no remedy, and a document-boundary BOS inside a
concatenated window was never excluded. The BOS positions are now resolved
from the prepared `input_ids` and `tokenizer.bos_token_id` when the processor
is built, before the dataset is released, and the run logs how many tokens it
drops.

```mermaid
flowchart LR
    subgraph Before
      B1["GPTQConfig.exclude_attention_sinks"] --> B2["GPTQ.process_batch<br/>drop position 0 when it is BOS"]
      B1 -. rejected .-> B3["GPTAQ / FOEM / QQQ / VPTQ / AWQ<br/>Paro / EXL3 / MACaQ / ..."]
    end
    subgraph After
      A1["SinkTokenPolicy.exclude"] --> A2["LoopProcessor.calibration_keep_mask<br/>drop every selected attended token"]
      A2 --> A3["every calibration processor hook"]
      A1 -. rejected .-> A4["VPTQ / Paro / staged GSQ"]
    end
```

`GPTQConfig(exclude_attention_sinks=...)` is no longer accepted (`TypeError`),
and neither is a `dynamic` override of it: the option describes the calibration
rows, not a module. When the option is on, the saved `quantize_config.json`
records `meta.calibration_exclude_attention_sinks: true` (including when the
model default turned it on); a run that resolves to off writes nothing.

## Failure and ambiguity paths

* **Rejected methods.** VPTQ raises a `ValueError`: dropping the sink rows from
  its Hessian made perplexity 4.5-4.7x worse (table below). Paro optimizes
  whole replayed layer outputs, not per-token rows, and raises too. Staged GSQ
  rejects it with its other unsupported `quantize()` arguments. The EoRA pass
  binds a copy with `attention_sink=()` and is unaffected; weight-only methods warn that it has
  no effect.
* **Natively routed MoE experts** see `[routed_rows, H]` inputs whose rows
  cannot be mapped back to a sequence position, so their statistics keep the
  sink rows. The all-expert bypass path (`[B*S, H]`) is row-aligned and drops
  them. MoE padding zeroing (`GPTQProcessor.register_moe_root_capture_hook`)
  uses the padding-only mask so the sink token's forward is never altered.
* **Inputs the mask wrapper cannot place** (`LoopProcessor.calibration_rows`,
  used by QQQ, MACaQ and the EXL3 capture) lose only their selected sink rows; their
  padding rows stay, as with the option off.
* **VLMs that expand placeholders inside the forward** produce a layer sequence
  longer than `input_ids`. The selected positions cannot be placed, so that batch
  keeps its default mask (`SinkTokenPolicy.exclude` shape check).
* **NVFP4 activation ranges** keep the sink rows: inference sees them.

## Weighting the sinks instead (`weight`)

`quantize(CalibrationConfig(dataset=..., attention_sink=[SinkTokenPolicy(weight=w)]))` keeps every
attended sink-token row in the GPTQ Hessian and multiplies its contribution by `w`:
`H = 2 X^T diag(r) X / n`, with `r = w` on the sink rows and `1` on every other
row. `n` still counts rows, so the padding mask, the token totals and the
zero-sample threshold do not change. The positions are the ones that
[exclusion](#which-tokens-are-sinks) would drop.

Exclusion and weighting treat the same rows in opposite directions. Every later
token attends to the sink, so the sink's projections reach every output.
Exclusion leaves the quantized sink outputs unconstrained; a weight `w > 1` asks
GPTQ to keep them close to the original. This is the token-weighted layer
objective of [RSQ](https://arxiv.org/abs/2503.01820) applied to the sink tokens;
[IntactKV](https://arxiv.org/abs/2403.01241) shows that keeping the pivot
tokens' KV cache lossless helps quantized models.

* **Plain GPTQ only.** `resolve_calibration_attention_sinks` raises a
  `ValueError` for any other method (ADMM-Q and TWLA included), a weight-only
  run and staged GSQ. A GPTQ run with GPTAQ, FOEM, JointQ, G2PTQ or MoEQuant
  AGQ raises too: the option is validated for the plain GPTQ Hessian only.
* **Not with exclusion on the same policy.** `exclude=True` and a weight on
  one `SinkTokenPolicy` raise a `ValueError`. A weight resolves the model
  default (`None`) to `False`, so the Llama 3 default exclusion is off for that
  token. Different policies may mix exclusion and weighting for different
  tokens.
* **Every row-aligned capture is weighted.** A batch without padding gets an
  all-`True` keep mask over its grid, so `[B, S, H]` inputs, flattened
  `[B*S, H]` rows (all-expert MoE bypass, shared experts) and MLA latents get
  the same weights as in a padded batch.
* **Rows that cannot be placed keep weight 1**: natively routed MoE expert rows
  (one warning per run), embedding captures and VLM batches whose layer
  sequence is longer than `input_ids`. With `desc_act=True` the sink-row norm
  cap applies first.
* **Provenance.** The checkpoint records `meta.calibration_exclude_attention_sinks`
  when any policy excludes, and `meta.calibration_attention_sink_policies` (a
  list of `token_id`/`exclude`/`weight` entries) for policies with an explicit
  `token_id` or `weight`.

```mermaid
flowchart TD
    A["SinkTokenPolicy(weight=w)"] --> B{"__post_init__: finite, > 0, not bool,<br/>exclude is not True?"}
    B -- no --> X1["TypeError / ValueError"]
    B -- yes --> C{"resolve_calibration_attention_sinks:<br/>calibrated METHOD.GPTQ, not staged GSQ?"}
    C -- no --> X2["ValueError"]
    C -- yes --> D["exclude: None resolves to False"]
    D --> E{"processor.supports_attention_sink_weight?<br/>(GPTQProcessor only; not MoEQuant AGQ)"}
    E -- no --> X3["ValueError at construction"]
    E -- yes --> P{"GPTQProcessor.preprocess:<br/>task is plain GPTQ?"}
    P -- no --> X4["ValueError (GPTAQ, FOEM, JointQ)"]
    P -- yes --> F["LoopProcessor.calibration_row_weights(batch)<br/>[B, S]: w at weighted token rows, 1 elsewhere"]
    F --> K["LoopProcessor.calibration_keep_mask:<br/>no padding mask: all-True grid mask"]
    K --> G{"GPTQProcessor._sink_row_weights:<br/>grid matches the keep mask?"}
    G -- "no, or routed experts" --> W1["weight 1 (routed experts: one warning)"]
    G -- yes --> I["GPTQ.add_batch(row_weights=r)<br/>H = 2 X^T diag(r) X / n"]
    classDef fail fill:#fde2e2,stroke:#b42318,color:#000
    class X1,X2,X3,X4 fail
```

## Measured effect

Wikitext-2 perplexity (80 windows of BOS + 511 tokens), 128 C4 calibration
documents, `batch_size=1`, no concatenation, fp16, quantize -> save -> reload,
CUDA RTX 4090 unless marked ROCm. Every CUDA "off" value equals the pre-change
main result bit for bit. Without concatenation each Llama row is one document
that starts with BOS, so the BOS is the only token excluded.

| method | Llama-3.2-1B-Instruct off → on (Δ%) | Llama-3.2-1B off → on (Δ%) | Qwen2.5-0.5B-Instruct |
|---|---|---|---|
| gptq4 | 25.06 → 22.21 (-11.4%) | 15.22 → 17.12 (+12.5%) | 21.17, identical |
| gptq4_asym | 26.07 → 21.54 (-17.4%) | 14.68 → 16.29 (+11.0%) ROCm | no BOS: unchanged |
| awq4 | 21.88 → 21.76 (-0.6%) | 15.82 → 16.22 (+2.5%) | 24.50, identical |
| awq4_asym | 20.98 → 20.90 (-0.4%) | 15.52 → 15.36 (-1.0%) ROCm | no BOS: unchanged |
| gptaq4 | 22.17 → 21.66 (-2.3%) | 15.17 → 16.73 (+10.3%) ROCm | no BOS: unchanged |
| foem4 | 24.10 → 22.57 (-6.4%) | 15.29 → 16.38 (+7.1%) ROCm | no BOS: unchanged |
| qqq4 | 30.30 → 22.70 (-25.1%) | 15.51 → 16.55 (+6.7%) ROCm | no BOS: unchanged |
| exl3_4 | 19.40 → 19.19 (-1.1%) | 14.14 → 15.05 (+6.5%) ROCm | no BOS: unchanged |
| macaq | 22.34 → 22.59 (+1.1%) | 16.39 → 18.34 (+11.9%) ROCm | no BOS: unchanged |
| vptq (now rejected) | 59.79 → 282.18 (+372.0%) | 47.96 → 217.62 (+353.8%) ROCm | - |

"identical" means the saved tensors are bitwise identical to the option-off
checkpoint. The non-GPTQ Llama cells were measured with the earlier rule, which
excludes exactly the same tokens on these unconcatenated rows; the GPTQ cells
were re-measured with the shipped code (Llama-3.2-1B-Instruct reproduced to
every digit).

Concatenated calibration (`CalibrationConfig(concat_size=2048)`, GPTQ 4-bit, CUDA):

| model | off | on (every BOS) |
| --- | --- | --- |
| Llama-3.2-1B-Instruct | 26.54 | 26.27 (-1.0%) |
| Llama-3.2-1B | 15.27 | 15.34 (+0.5%) |

Most concatenated windows start mid-document, so their leading token is text
and is kept; only the document-boundary BOS tokens are excluded, and the effect
is small. The earlier rule that also dropped each window's leading text token
moved Llama-3.2-1B-Instruct much further (26.29 → 22.69 on ROCm) but cost
Qwen2.5-0.5B-Instruct 10% (#4459), so it is not used.

Peak quantization memory (`torch.cuda.max_memory_allocated`) is unchanged
within 0.03 GiB for every method except MACaQ, which drops 0.04-0.35 GiB. AWQ
quantization takes about 5-40% longer with the option on; other methods are
within the run-to-run noise of a shared host.

The option helps where the sink-dominated Hessian made the quantizer worse
than RTN (Llama-3.2-1B-Instruct GPTQ: 25.06 off vs 24.49 RTN) and hurts
models whose sink rows carry information the quantizer should preserve (base
Llama-3.2-1B). Keep it off by default and validate per model.
