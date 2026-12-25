# SDAR block-diffusion support

`sdar` registers the `JetLM/SDAR-1.7B-Chat` architecture as a package-owned
decoder port. The local configuration, model and definition are independent of
Transformers model code; `GPTQModel.load` reads the released checkpoint without
`trust_remote_code`, a safety bypass or checkpoint Python.

## Loading and configuration

The port accepts the released BF16 configuration and the tiny replay
configuration. It normalizes `rope_scaling` (or a null value) into default
`rope_parameters`, maps `torch_dtype` to `dtype`, and treats every layer as full
attention. Null `num_key_value_heads` follows `num_attention_heads`. Sliding
window, non-default rotary scaling, unsupported activation values and malformed
dimension combinations are rejected.

Released keys are translated at ingress to canonical module names:
`embed_tokens` becomes `token_embedding`, `q_proj`/`k_proj`/`v_proj`/`o_proj`
become `q`/`k`/`v`/`out`, and `gate_proj`/`up_proj`/`down_proj` become
`gate`/`up`/`down`. The final norm is the only family-specific rename:
`model.norm.` maps to `model.final_layernorm.`. Export writes canonical keys.

## Attention and cache contract

SDAR has no implicit causal triangle. Every forward requires an explicit
visibility mask: Boolean or numeric input is converted to `[B, A, T, P+T]`,
where `P` is the committed cache length and nonzero means visible. A query sees
its own block and earlier blocks; an all-visible current block attends
bidirectionally. Missing or incompatible masks raise `ValueError`.

Attention groups query rows by visibility pattern. All-visible rows use
noncausal FlashAttention on CUDA BF16/FP16; other rows use grouped SDPA. RMS
normalization is applied to the residual inputs and to each Q/K head, while RoPE
uses BF16 inverse frequencies and a split-half rotation.

`use_cache` accepts package `Cache` objects. Reads concatenate cached and current
K/V without mutating the prior bytes or length. `store_kv=True` appends rotated
K and raw V once per layer; it defaults to false. Position IDs are absolute and
default to consecutive indices starting at the committed prefix length.
`logits_to_keep` supports zero (all), a positive tail length, and a tensor of
positions.

## Block generation

`model.generate(...)` implements batch-one block diffusion:

```python
ids = model.generate(
    prompt_ids,
    max_new_tokens=128,
    block_size=8,
    rounds=8,
    mask_token_id=151669,
    temperature=1.0,
    top_k=None,
    top_p=1.0,
    strategy="sequential",
    confidence_threshold=0.85,
    stop_token_ids=None,
    use_cache=True,
)
```

The prompt plus requested length is rounded up to whole blocks; free slots use
the mask token. Completed prompt blocks prefill the cache, and partial prompt
tokens are preserved. Each round samples every current-block position after
temperature, tie-preserving top-k and top-p filtering. Confidence is the drawn
token probability. The per-round quota is the integer quotient of the block
length by `rounds`, plus one for each earliest remainder round.

`sequential` selects the first unresolved slots, `static` selects the highest
confidence unresolved slots, and `dynamic` takes every unresolved slot above
`confidence_threshold` when at least a quota qualifies, otherwise it falls back
to the highest confidence slots. Unknown strategies and exhausted rounds with
unresolved slots raise `ValueError`. A resolved block is committed to the cache
when caching is enabled. Stop token IDs are checked only in generated positions
after a complete block; the returned allocation keeps unfilled future slots as
the mask token. `use_cache=False` recomputes the full block-visible sequence.

The release `generation_config.json` is separate metadata: sampling enabled,
temperature 0.6, top-k 20, top-p 0.95, EOS 151645/151643 and pad 151643. It does
not replace the publisher generation defaults above.

## Tokenizer and chat

The definition uses the shared Qwen2-compatible tokenizer provider. The
released `tokenizer_config.json` wins over the stale `added_tokens.json`, so
`<|MASK|>` encodes as token 151669 and `<MASK>` remains literal text. The
released chat template renders a single user `Hi` message with the assistant
generation prompt as the fixture records. No multimodal processor is loaded.

## Quantization limits

The module tree declares the seven layer projections (`self_attn.q`, `k`, `v`,
`out`, `mlp.gate`, `up`, `down`) and keeps the four norms
(`input_layernorm`, `post_attention_layernorm`, `self_attn.q_norm`,
`self_attn.k_norm`) explicit and unquantized. Embeddings and `lm_head` remain
outside the layer plan.

AWQ scaling is not qualified. `awq_fold_declarations` returns an empty list, so
plain GPTQ quantization applies to every supported linear without folding.
Projection fusion is also unqualified (`fusable = None`). Sliding-window and
training variants are outside scope. Calibration converts a 2-D attention mask
into block visibility and derives absolute positions from the mask when absent.

## Fixture replay

The frozen fixture lives in `tests/fixtures/cleanroom/sdar`. Inventory,
tokenizer, chat and `filter_scores` checks run on CPU. Numerical replay covers
`full`, `tail`, `prefix`, `trial`, `commit`, `step16` through `step23`,
`uncached`, `cached`, `dynamic` and `filtered`, and requires CUDA BF16 with one
host thread, deterministic algorithms in warning mode, disabled convolution
benchmarking and TF32 disabled. Every BF16 hidden state, logit, K and V tensor
is compared bitwise (zero tolerance) against its own golden. ROCm runs do not
provide this CUDA FlashAttention numerical path.

Run the port tests with:

```bash
python -m pytest tests/test_sdar_local_port.py \
  tests/module_tree/test_sdar_local_port.py
```
