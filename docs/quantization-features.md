# Quantization features: dynamic exclusions, endpoint requantize, post-quant EoRA, rotation, and GSQ

This page describes the feature-level contracts fixed for issue #4077. Every
flow below is fail-closed: a checkpoint, model shape, or training step that
cannot be handled exactly raises before it can leave a partially converted
model behind.

| Feature | Entry point | Contract |
| --- | --- | --- |
| GPTQ `dynamic` `-:` exclusions | `_save_quantized` / `GPTQModel.load` | The saved checkpoint declares the exact quantized module set so Optimum does not build uninitialized layers for excluded modules. |
| Endpoint requantize | `model.requantize(embed=...)` | The endpoint module is re-resolved from the model tree before its forward and before replay; no detached META source is materialized. A fresh `quantize()` refuses `INPUT`/`BOTH` and refuses `OUTPUT`/`BOTH` on a tied head before calibration ([details](embed-endpoint-quantize.md)). |
| Post-quant EoRA | `GPTQModel.adapter.generate` | The generator runs on dense native weights; checkpoint `-:` rules are honored by the dequantize stage. |
| Rotation | `GPTQConfig(rotation=...)` | Only `llama` and `qwen2` opt in; every other definition fails with a `ValueError` before any weight is rotated, as do unsupported widths. |
| Staged GSQ | `train_stage_update` | Losses reduce in FP32 and a nonfinite step raises a Python error instead of a device-side assert. |

## 1. GPTQ `dynamic` `-:` exclusions and plain HF loading

Optimum decides which modules to quantize from
`quantization_config.modules_in_block_to_quantize` and matches each entry with
`name.endswith`. A GPTQ checkpoint produced with `dynamic={"-:...": {}}` used
to carry only the exclusion regex, so Optimum quantized every block layer and
built a `MarlinLinear` with an uninitialized `qweight` for each excluded dense
module.

```mermaid
flowchart TD
    A["GPTQ checkpoint with dynamic -: rules"] --> B{"modules_in_block_to_quantize"}
    B -- absent (old) --> C["Optimum quantizes every block layer"]
    C --> D["excluded module becomes MarlinLinear<br/>with uninitialized qweight"]
    D --> E["garbage logits / PPL 689.8"]
    B -- present (new) --> F["Optimum keeps only name.endswith entries"]
    F --> G["excluded module stays dense"]
    G --> H["matches GPTQModel.load"]
```

The save path computes the set from the live model
(`find_modules(model, layers=[BaseQuantLinear])`) and writes it as one group:

```json
"modules_in_block_to_quantize": [["model.layers.0.self_attn.q_proj", "..."]]
```

The same list is written when the model definition itself keeps a decoder-block
`nn.Linear` dense with `:!` (for example LFM3's `self_attn.g_proj`). Those
exclusions come from the compiled module plan, not from a hard-coded name list,
so they stay in sync with the definition that decided not to quantize them.

One group is required because Optimum flattens the field with
`sum(..., [])`; a flat list of strings raises `TypeError`. Full names are
suffix-matched by Optimum, and `GPTQModel.load` accepts either a block-relative
name or a full name (`relative.endswith(entry) or name.endswith(entry)`).

## 2. Endpoint requantize under AUTO_NF12

The input-embedding pseudo-layer *is* the projection. AUTO_NF12 replaces
`NamedModule.module` with an `AutoNF12Embedding`, and deferred dense-source
materialization later replaces it again with a dense `nn.Embedding`. The layer
reference captured before those swaps points at a detached module, so
direct-state materialization chased META tensors that were no longer in the
model tree.

```mermaid
stateDiagram-v2
    state "dense Embedding in tree" as Dense
    state "AutoNF12Embedding in tree" as Packed
    state "dense quant_source in tree" as Source
    state "detached dense Embedding (META)" as Stale
    Dense --> Packed: subset planning (AUTO_NF12)
    Packed --> Source: quant_source materialization
    Packed --> Stale: local layer reference
    Stale --> Stale: direct-state materialization fails
    Source --> Source: replay uses live endpoint
```

`_resolve_live_endpoint_module` re-reads `get_input_embeddings`,
`get_output_embeddings`, or the `lm_head` after planning and again after the
subset passes. The second read is what keeps the replay from forwarding the
released AUTO_NF12 wrapper, whose packed buffers are empty by then.

The endpoint flow is requantize-only: a fresh `quantize()` starts from a
CheckpointSource shell, not a loaded quantized endpoint. `INPUT`/`BOTH` and a tied
`OUTPUT`/`BOTH` are refused before calibration; `OUTPUT` on an untied head and
`requantize()` on a loaded checkpoint keep their existing behavior. The
before/after flow and failure paths are in
[embed-endpoint-quantize.md](embed-endpoint-quantize.md).

## 3. Post-quant EoRA

The EoRA generator needs dense native weights twice: to build `w - wq` and to
install `wq + BA` back into the module. AUTO_NF12's
`AutoNF12HookedLinear` has no `weight` attribute, so `adapter.generate` now
disables AUTO_NF12 for that pass and logs why. The saved adapter dtype and the
quantized checkpoint are unchanged.

```mermaid
sequenceDiagram
    participant C as adapter.generate
    participant Q as GPTQModel.load quantized
    participant N as GPTQModel.load native
    participant D as DequantizeProcessor
    participant E as EoraProcessor
    C->>Q: find TorchLinear modules
    C->>N: load with checkpoint qcfg
    C->>N: AUTO_NF12 -> OFF (logged)
    C->>D: process modules
    D->>D: skip qcfg.dynamic_get(name) is False
    D->>D: dense source weight (NF12 decode fallback)
    D->>E: w_wq_diff + wq
    E->>E: wq + B@A
    E->>C: save adapter
```

`DequantizeProcessor` now receives the checkpoint's `qcfg`. A module that the
checkpoint's `-:` rules left dense is skipped instead of popping a missing
entry from the quantized-weight map. If a packed module is still supplied
directly, `_dense_source_weight` decodes it through `dequantize_weight`; NF12
stores BF16 bit patterns exactly.

## 4. Rotation validation

`rotate_model` rotates embeddings, the head, norms, and attention in place
before it reaches the MLP output. `get_hadK` then rejected a width such as
Qwen2.5's `intermediate_size=4864` with a bare `AssertionError`, leaving a
half-rotated model.

```mermaid
flowchart TD
    A["GPTQConfig(rotation=...)"] --> M["validate_rotation_model_support"]
    M -- "not opted in" --> N["ValueError naming the model and supported model types<br/>no weights modified"]
    M -- "opted in" --> B["validate_rotation_dimensions"]
    B --> C{"hadamard_supported(hidden_size)<br/>and hadamard_supported(intermediate_size)"}
    C -- no --> D["ValueError naming the dimension<br/>no weights modified"]
    C -- yes --> E["fuse_layer_norms"]
    E --> F["rotate_model"]
    style N fill:#fde2e1,stroke:#dc2626
```

`hadamard_supported` asks the same `get_hadK` contract used by the transform,
so the predicate cannot drift from the code it guards. A supported width is a
power of two, or a power-of-two multiple of one of 172, 156, 140, 108, 60, 52,
36, 28, 40, 20, or 12.

Model support is a separate, earlier gate: a definition opts in with
`supports_rotation` and the lookup is non-inheriting, so `Gemma2QModel`,
`Gemma3QModel`, and the other `LlamaQModel` subclasses are rejected instead of
being silently corrupted. See [rotation model support](rotation-model-support.md)
for the exact model list and the audit of every definition.

## 5. Staged GSQ precision and failure mode

A staged loss used `F.mse_loss` in the model dtype. An FP16 residual of 300
squares to `inf`, and `torch._assert_async` then fired a device-side assert
that poisons the CUDA context for the rest of the process.

```mermaid
flowchart TD
    A["student / teacher outputs"] --> B["cast both to FP32"]
    B --> C["mse_loss"]
    C --> D["finite flag = isfinite(loss) and isfinite(grad)"]
    D --> E{"distributed?"}
    E -- yes --> F["GSQDistributed.check_finite<br/>all_reduce MAX"]
    E -- no --> G["read flag once"]
    F --> H{"any nonfinite?"}
    G --> H
    H -- yes --> I["RuntimeError (recoverable)"]
    H -- no --> J["optimizer.step()"]
```

The forward stays in the model dtype; the reduction is widened to FP32. Two
other half-precision overflows in the same path are also avoided: the relaxed
assignment exponent (`logits * multiplier`, with a multiplier in the hundreds)
is evaluated in FP32, and the trainable logits themselves are stored in FP32.
Without the last two, a real FP16 Llama run reaches NaN logits before the loss
can be reduced. The finiteness check is read once per stage update, so the cost
is one synchronization rather than one per loss and trainable tensor.

Staged GSQ also bounds its orchestration scratch: `GSQLion.step` updates large
contiguous parameters through 16 MiB direction chunks, `hard_weight()` selects
codes in bounded row chunks, and best-checkpoint refresh copies into one
existing snapshot. The persistent training state and packed export are
unchanged; see [staged GSQ training orchestration](gsq-staged-training.md).

## Related pages

- [Checkpoint interop](checkpoint-interop.md) for the producer-side module
  filter grammar.
- [Quantization memory and tensor lifetimes](quantization-memory.md) for the
  replay and cache ownership rules.
- [AWQ dynamic group size](awq-dynamic-group-size.md) for `dynamic` resolution
  outside GPTQ.
