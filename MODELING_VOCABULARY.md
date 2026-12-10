<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Modeling vocabulary

This is the shared vocabulary for model internals in `gptqmodel/models/ports`
and `gptqmodel_torch`. It covers config fields, modules, tensor operands, and
operations. Native and standalone implementations use the same term for the
same concept.

Use the canonical identifier when adding or editing modeling code. If a
concept is missing, amend this file in the same PR that introduces it. Define
the role and, where relevant, its shape, axis, or unit. Use a new term when the
difference affects shapes, parameter ownership, cache behavior, or semantics.
Search the existing implementations and reuse the shared operation when its
contract fits.

## Checkpoint and framework boundaries

| Boundary | Rule |
| --- | --- |
| Config load | Resolve published keys, legacy aliases, defaults, and layout choices before constructing their modeling consumers. Use `model_dimensions` for standalone model dimensions and `ModelingConfig` for typed ports. Use the existing config-group machinery for structured runtime config and its wire mapping. |
| Config save | Emit the model's published schema, including any supported distinction between omitted and explicitly null values. `checkpoint_dimensions` is the standalone dimension export boundary. |
| Parameter load and save | Preserve tensor layout and the meaning of each stored weight, including fused layouts. Register each projection under its canonical runtime name and save that name in new checkpoints. Accept earlier names such as `q_proj.weight` and `query_key_value.weight` through the checkpoint loader. Calibration, packing, and replacement use the registered names. Follow the [re-fusion contract](contracts/model/refusion.md) when a container is split or rebuilt. |
| Framework integration | Keep required names such as `inputs_embeds`, `attention_mask`, `past_key_values`, and `hidden_states` at the API boundary. Adapt them when handing off to internal methods. |

Modeling consumes resolved config and uses direct field access. Keep checks
for alternate key names and optional attribute presence in the config or
checkpoint boundary. An explicit disabled value in a normalized config
represents a valid feature state.

## Module identity

Give each module a `node_name` and a root-relative `node_path` when assembling
the model tree. The name is the registered leaf, such as `q` or `qkv`.
The path starts with a dot. Use `.` for the model root and `.text` for its text
tower. Use `layer` followed by the zero-based physical index for the layer
stack. For example, the first text layer's query projection has
`node_name="q"` and `node_path=".text.layer.0.attention.q"`.

Keep the identity on the module. Build it once from the assembled tree and
retain it during replacement at the same slot, including when packing
replaces a linear. Treat the identity as runtime metadata. Tensor keys still
follow the registered module hierarchy, e.g.
`model.layers.0.self_attn.q.weight`.

## Common dimensions

| Identifier | Meaning |
| --- | --- |
| `layers_hidden` | Number of physical hidden layers in one stack. Use a qualified layer name for a distinct stack or execution count. |
| `vocab` | Token cardinality for a model with one vocabulary dimension. |
| `vocabulary.embedding_rows`, `vocabulary.output_rows`, `vocabulary.visible_tokens` | Token embedding rows, physical LM head rows, and visible token logits when these dimensions differ. |
| `hidden_size` | Width of the residual stream. |
| `intermediate_size` | Inner width of the feed-forward block. `ffn_width` is the resolved Liquid feed-forward width. |
| `attention_heads`, `key_value_heads` | Query head count and the number of KV heads before repetition. |
| `head_dim`, `value_head_dim` | Channels per query/key head and the separate value-head dimension when it can differ. |
| `batch`, `length` | Batch size and sequence length in a scope with one sequence. Qualify lengths when multiple sequences are present. |

Use the established geometry field when it already identifies the quantity.
For new count fields, name what is counted without a `num_` prefix. Preserve
an explicit dimension or axis when it distinguishes two quantities.

## Attention and position

| Identifier | Meaning |
| --- | --- |
| `q`, `k`, `v` | Query, key, and value. Use these for split projection modules and projected operands in modeling code. Use qualified forms such as `q_norm`, `k_norm`, `q_rope`, and `k_rope` for distinct operations or components. |
| `qkv` | A single fused query/key/value projection or its result. `project_qkv` returns the logical `(q, k, v)` tuple in that order. The checkpoint mapping defines stored row order. |
| `project_heads`, `split_heads` | Project and arrange attention operands for the attention backend, or split the last dimension of one projection into heads and channels. `split_heads` preserves the preceding axes. |
| `position_qk`, `rotary_embeddings` | Apply position information to Q and K, or build the rotary tables used by that operation. Use `position_ids` for token positions and `cos`, `sin` for rotary tables. |
| `repeat_kv` | Repeat KV heads for grouped-query attention. Use the existing expansion helpers where their layout contract applies. |
| `attention_mask`, `scores`, `weights`, `context` | Attention visibility or additive bias, pre-softmax scores, normalized attention weights, and the weighted sum of V. Document boolean mask polarity and tensor axis order at each operator boundary. |
| `attend`, `project_output` | Calculate attention context and apply the attention output projection, respectively. |
| `sliding_attention` | Geometry specific to sliding-window attention. `sliding_window` counts tokens in the window. |
| `latent_projection` | MLA geometry. Use `rotary_dim`, `content_dim`, `value_dim`, `key_value_rank`, and `query_rank` for the shared projection config. A resolved `query_rank=None` selects a direct query projection. |
| `indexer`, `candidate_selection` | An auxiliary operator that selects attention positions or groups, and the DeepSeek V4.1 policy for reusing selected blocks. |

Register `self.q`, `self.k`, and `self.v` directly for split projections.
Register `self.qkv` for a fused projection. The registered module is the
single owner of its parameters and yields the path written on export.

```python
def project_qkv(self, hidden):
    return self.q(hidden), self.k(hidden), self.v(hidden)
```

## Blocks, embeddings, and routing

| Identifier | Meaning |
| --- | --- |
| `encoder`, `decoder`, `layers` | An encoding stack, a decoding stack, and the sequence of physical blocks in a stack. |
| `hidden` | Hidden activations in a block or between blocks. Use `residual` for the saved residual branch. |
| `token_embedding`, `embed` | The token embedding module and the operation that embeds `input_ids`. Use `get_input_embeddings` for the framework hook. |
| `lm_head`, `project_logits`, `logits` | The token output head, the operation that applies it, and its scores before softmax. |
| `input_layernorm`, `post_attention_layernorm`, `rms_norm_eps` | Norm of the block input, norm at the attention/MLP boundary where used, and epsilon for RMS normalization. |
| `mlp`, `gate`, `up`, `down` | The feed-forward block and the logical projections used in it. Use `gate_up` for a fused gate/up projection with a defined layout. |
| `router`, `experts`, `shared_experts`, `experts_per_token` | The routing operation or module, the routed and shared expert populations, and the number of selected experts per token. |
| `expert_selection` | Settings that control grouped routing. The shared config uses `groups`, `selected_groups`, `experts_per_token`, `normalize_weights`, and `scale`. |
| `ple`, `engram`, `ngram_embedding` | Per-layer embeddings, DeepSeek Engram hashing and embeddings, and Nanbeige n-gram embeddings. Keep each embedding algorithm's geometry under its feature group. |

## Cache, recurrence, and decoding

| Identifier | Meaning |
| --- | --- |
| `cache`, `layer_idx`, `cache_slot` | Request-owned model state, physical layer index, and selected cache location when it differs from the layer index. |
| `cached_kv`, `update_kv` | Obtain the K/V tensors for attention using the cache, and write K/V to the owning cache entry. |
| `conv`, `kernel_size`, `stride` | Convolution, kernel extent, and stride along its documented axes. |
| `conv_state`, `recurrent_state` | Short-convolution history and the state updated by a recurrent scan or recurrence. |
| `mixer`, `delta_net`, `recurrent_attention` | State-space mixer settings, shared gated DeltaNet settings, and Raon recurrent-attention settings. The recurrence determines the state layout. |
| `prefill`, `decode` | Process a prompt to establish cache state, and continue from the state as new tokens arrive. |
| `loop`, `dspark` | Inkling's physical repeated-layer interval and DeepSeek V4.1's draft settings. |

## Vision, audio, and nested towers

| Identifier | Meaning |
| --- | --- |
| `text_config`, `vision_config`, `audio_config` | The config of each tower, kept separate from composite-model settings and other towers. |
| `patches`, `patch_embedding`, `patch_grid` | Image patch geometry at preprocessing/encoding, the dimensions of the learned patch embedding, and the grid consumed by embedding and merging. Share these values between steps when their meanings agree. |
| `patch_size`, `temporal_patch_size` | Spatial patch extent in pixels and temporal patch extent in frames. |
| `attention_window`, `audio_window`, `streaming_audio_window` | Window geometry for a particular encoder or streaming cache. Give each field a defined unit at the owning config boundary. |
| `subsampling_conv`, `conformer_attention` | Gemma 3n audio subsampling convolution and Conformer attention settings. |
| `speech_tokens` | Token IDs for the talker's codec prompt and stopping rules. |

## Review and amendments

- Check the vocabulary before introducing names in any shared helper or
  model family. A PR that touches an existing implementation applies the
  vocabulary to the modeling it changes.
- Verify terms against the actual operator and its callers. When an
  amendment renames an existing concept, update affected consumers with
  the amendment.
- For a migration across a checkpoint or framework boundary, verify the
  public loader, module inventory, and save/reload under the existing
  schema. Review packed and cached paths when affected.
