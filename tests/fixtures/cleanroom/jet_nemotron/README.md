# Jet-Nemotron synthetic replay

See the pinned model and recurrence revisions in the [port notice](../../../../gptqmodel/models/ports/jet_nemotron/NOTICE). GPU replay requires CUDA BF16, FlashAttention 2 and Triton-compatible recurrence, convolution and gated normalization. CPU can inspect files and replay chat. CPU numerical parity is unverified. Reference seed 983, one Torch host thread, evaluation without gradients or sampling. Load frozen tensors directly, with strict key translation and tied lm_head.weight supplied by model.embed_tokens.weight. BF16 parameters and computation except FP32 A_log, recurrence and wide reductions. CPU safetensors preserve original dtypes. The tiny config retains 96/256 Jet and 128 attention head widths. It shrinks the window to exercise eviction. The real tokenizer and tiny vocabulary are separate cases.

## Cases

Use inputs.safetensors ids and binary mask [1,68]. Indices start at zero. Use the entire mask through the requested end, including cached positions. Start each case fresh except decode.

* short uses the first 16 tokens with caching. Snapshot states before decode.
* decode consumes only token index 16 using short's cache. The window retains positions 1 through 16. Full attention retains 17. Compare to decode outputs independently of full.
* full consumes the first 17 without caching. The maximum last-logit difference from decode was 0.015625. Distinct kernel shapes can round differently.
* chunk consumes all 68 with caching, crossing the 64-token switching threshold.
* padded uses the first 16 with the first three mask values set to zero and caching off. Compare valid rows. Padded rows are included for inspection.
* cached and uncached are independent greedy generations from the first 16, all visible, four new tokens, pad and EOS 2. Compare the entire returned sequence.
* chat.json uses the pinned release tokenizer and chat template with a generation prompt. Match the rendered string, IDs and attention mask exactly.

In expected.safetensors hidden is final normalized output, logits cover all supplied queries, lengths count logical tokens by layer. Numbered k and v are per-layer retained key and value arrays. conv_state and recurrent_state belong to layer zero. Compare snapshots immediately, without holding mutable views. Require exact shapes, dtypes, integer outputs, finite values and cache retention order.

## Floating comparisons

For repeated reference executions require bitwise equality of stored values. For independent BF16 replay compare elementwise with absolute plus relative bounds against the corresponding path. For hidden use 0.03125 absolute and 0.0078125 relative, for logits including padded use 0.015625 and 0.0078125, and for k and v use 0.015625 and 0.0078125. Absolute budgets correspond to one BF16 spacing at the next power-of-two scale near observed peaks (4 for hidden and 2 for logits and KV). Relative budget is one BF16 spacing at unity. Raw convolution history precedes the nonlinear recurrence, so require exact projected BF16 values on the same backend. For FP32 recurrent_state use 0.000244140625 absolute and 0.0078125 relative, allowing one BF16 input spacing near the observed 0.03 state scale. These are prospective cross-implementation limits. Never compare one path against another as a replacement for its golden result.

Three fresh reference loads gave exact discrete agreement and zero maximum absolute variation for every floating output.
