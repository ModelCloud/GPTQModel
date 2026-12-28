# IQuest-Q1 reference replay

IQuestLab/IQuest-Q1 at `5c21b0630586ef77d38cff1094b8cf37a417fcd8`.
Primary reference: `vllm-iquest-q1==0.1.1` with `vllm==0.30.0`.
Secondary cross-check: SGLang `286042aafb91db688e226d264a2781d3927d56d0`.
The model artifacts are under the Modified MIT License, Copyright (c) 2026
IQuest Research; commercial products or services using them must display
`IQuest-Q1`. See `LICENSE`.

This fixture freezes observable behavior for a synthetic five-layer `m5`
configuration. It is not a trained checkpoint and does not contain released
weights. `weights.safetensors` was initialized with random seed 20261225:
BF16 tensors, normal matrix and vector draws, non-unit RMSNorm gains spanning
0.8 to 1.2, random router and sink keys. The released full config and
generation config are copied as `release_config.json` and
`release_generation.json`; `release_index.json` is the released tensor index
metadata (no payload bytes).

The reference prefill ran on CUDA in BF16 with `eval=True`, batch 1, input
ids `[3, 4, 5, 6, 7]`, positions 0 through 4, and a fresh single prefill.
The vLLM engine allocates its normal paged KV cache internally; no prior
cache state was reused and prefix caching was disabled. The reference used
FlashAttention v2 with the publisher's Triton learned-sink correction and
FusedMoE TritonExperts with FusedTopKRouter. On the generation architecture
the router ran in FP32; the LM head produced FP32 logits from BF16 hidden
states and BF16 weights. Full execution details and per-step rounding are in
`prefill.json`.

Two fresh reference processes reproduced every prefill tensor bit for bit.
Two fresh cached-generation processes also reproduced every tensor bit for
bit. The prefill generated token 47. Cached greedy generation produced
`[47, 47, 47, 36]`; four independently fresh uncached prompts produced the
same sequence. Cached versus uncached logits matched exactly for the first
three steps and differed by at most 0.00198 at the final step, without
changing the argmax. This is a GPU-only BF16 reference; CPU replay can
validate metadata, shapes, dtypes, checksums and algebraic consistency but
cannot reproduce bitwise logits. Replay the numerical targets on CUDA BF16
or accept the documented BF16 tolerances.

## Files

- `config.json`: tiny `m5` configuration (5 layers, hidden 256, 2 query
  heads, 1 KV head, 16 experts, top-8, dense intermediate 256, expert
  intermediate 128, sliding window 4, partial RoPE 32/128).
- `weights.safetensors`: synthetic `m5` BF16 weights in released tensor names.
- `inputs.safetensors`: `input_ids`, `positions`, `attention_mask`.
- `expected.safetensors`: all prefill observations for layers 0 through 4 and
  the final model outputs.
- `prefill.json`: reference execution, dtype boundaries, tensor semantics,
  observed reconstruction errors and acceptance tolerances.
- `generation.safetensors` and `generation.json`: cached and uncached greedy
  generation logits and step metadata.
- `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`,
  `chat_template.jinja`: released tokenizer assets.
- `tokenizer_cases.json`: exact encoding, chat-template, tool-call and error
  cases rendered by the released tokenizer assets.
- `release.json`: provenance and license summary.
- `SHA256SUMS`: checksums for every sibling payload file.

## Tensor layout and semantics

All layer tensors use the prefix `layers/<i>/` and token-major shape `[5, ...]`.
`hidden_states_in`, `attention_norm`, `attn_out_norm`, `residual_after_attn`,
`feed_forward_norm`, `mlp_raw`, `layer_output`, `attn_out_scaled` and
`ffn_out_scaled` are `[5, 256]` BF16. `q_pre` is `[5, 2, 128]`; `k_pre` and
`v_pre` are `[5, 1, 128]`. `q_norm` and `k_norm` are per-head RMSNorm outputs.
`q_rope` and `k_rope` are the post-RoPE tensors. `attention_raw_output` is the
attention module output before `o_proj` (`[5, 256]`); `o_proj_output` and
`self_attn_output` are the projected result. `attention_context` is the
reference sink-corrected context `[5, 2, 128]`; `attention_context_pre_sink`
is the FlashAttention output before sink correction.

Attention details for each layer: `attention_scores` is FP32 `[5, 2, 5]` with
masked entries `-inf`; `attention_mask` is boolean `[5, 2, 5]`;
`attention_sink_logits` and `attention_phi` are FP32 `[5, 2]`;
`attention_weights` is FP32 `[5, 2, 6]` with the sink column last; `attention_lse`
is the captured FlashAttention FP32 LSE `[2, 5]`. FlashAttention does not return
attention weights, so `attention_scores`, `attention_sink_logits`,
`attention_phi` and `attention_weights` are derived from the captured post-RoPE
Q/K, sink key and LSE using the exact sink formula. Their weighted-value
reconstruction agrees with captured context within the BF16 rounding recorded
in `prefill.json` (maximum 0.015625 in this run). The reference context tensors
remain authoritative.

Layer 0 is the only dense layer: `dense_gate` and `dense_up` split the captured
gate/up projection, `dense_act` is `silu(gate) * up`, `dense_down` is the down
projection, and `ffn_out_norm` exists only for layer 0. Layers 1 through 4 are
MoE: `router_logits` is FP32 `[5, 16]`; `router_topk_ids` is int32 `[5, 8]`;
`router_topk_weights` is FP32 `[5, 8]`; `expert_gate`, `expert_up` and
`expert_act` are BF16 `[5, 8, 128]`; `expert_down` is BF16 `[5, 8, 256]`;
`expert_weighted_sum_fp32` and `expert_weighted_sum_bf16` are `[5, 256]`;
`experts_output_captured` is the authoritative fused-kernel output.
The per-slot expert tensors are reconstructed from captured router inputs and
reference weights, not captured from inside the fused Triton kernel; the
captured weighted sum differs by at most 0.00586 in this run.

`mlp_raw` is the pre-scale dense/MoE result. `ffn_out_scaled` is
`ffn_out_norm(mlp_raw) * first_layer_ffn_out_scale` for layer 0 and
`mlp_raw * ffn_out_scale` for layers 1 through 4; `ffn_out_scale` is
`0.53881590608`. `layer_output` is `residual_after_attn + ffn_out_scaled`.
`residual_after_attn` is `hidden_states_in + attn_out_scaled` for layer 0 and
`attention_norm + attn_out_scaled` for later layers.

`model/embedding_output` is the token lookup for the input ids;
`model/final_norm_output` is the final RMSNorm output and the model output;
`model/final_logits_all_tokens` is FP32 `[5, 64]`; `model/final_logits_last_token`
is the sampled-token logits `[1, 64]`.

## Generation cases

`generation.json` records cached generation with prefix `[3, 4, 5, 6, 7]` and
four new tokens, and four uncached single-token runs with growing prefixes.
`generation.safetensors` stores per-call logits, final-norm outputs, compute
inputs, input ids and positions. Greedy argmax tokens are in `generation.json`.
The first-step logprob ranking is `47 > 57 > 0 > 20 > 58`.

## Tokenizer and chat cases

The tokenizer is a ByteLevel BPE `TokenizersBackend` with NFC normalization,
160,000 vocabulary entries, 512 added tokens, no BOS or UNK, and shared EOS/PAD
ID 0 (`<|iquest_end|>`). `tokenizer_cases.json` freezes raw encoding, decoding,
chat-template renders, token IDs, assistant masks, tool calls, tool references,
media reminders, unknown-role omission and two error cases. Chat rendering
requires a `fromjson` filter in the template environment and no-op
`generation`/`endgeneration` tracking tags. The pinned reference wrapper drops
message keys whose value is `None`; therefore `reasoning_content=None` is
treated as absent and embedded `<think>` tags in `content` are parsed, while an
explicit empty string emits an empty think pair without parsing `content`.
The pinned Transformers 5.27 environment lacked `fromjson`; the fixture
generator registered it only to render the released template, and GPT-QModel's
package chat-template environment must provide the same filter.

## Tolerances

Integer tensors, masks, token ids, top-k ids and argmax tokens must match
exactly. Floating comparisons are elementwise absolute plus relative:

| Target | atol | rtol |
| --- | ---: | ---: |
| BF16 activations, norms, projections and attention contexts | 0.03125 | 0.02 |
| FP32 attention weights and `phi` | 0.02 | 0.02 |
| FP32 attention scores and sink logits | 0.05 | 0.02 |
| FP32 router logits | 0.05 | 0.02 |
| FP32 top-k weights | 0.02 | 0.02 |
| FP32 final logits | 0.125 | 0.03 |

These allowances cover BF16 storage and accumulation-order differences between
FlashAttention/Triton and eager or SDPA paths. They do not permit changed
routing, changed tokens or missing components. Per-layer reference outputs
make the first diverging layer observable.
