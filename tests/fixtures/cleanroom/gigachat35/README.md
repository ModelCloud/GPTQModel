# GigaChat 3.5 clean-room fixtures

These portable fixtures freeze observable behavior for `gptqmodel/models/ports/gigachat35` on the Transformers 5.26 ABI. They are synthetic compatibility evidence generated from the frozen pre-change GPT-QModel port at base revision `43f970c14fb1c74faa63d1f9c86539d8a5880854`; they are not an independent numerical run of the publisher modeling code. No publisher weights, checkpoint Python, tokenizer assets, or reference source are included.

## Files

- `defaults.json`: unnormalized family field defaults.
- `direct.json`, `hybrid.json`: constructor overrides for the two tiny four-layer configurations.
- `inputs.safetensors`: `ids`, `mask`, and `positions`, each `int64` shape `(2, 6)`. The first row is left-padded at position 0; the second row is unpadded.
- `direct.weights.safetensors`, `hybrid.weights.safetensors`: synthetic FP32 weights in canonical runtime names. Load strictly into the corresponding model; do not rename or drop keys.
- `direct.expected.safetensors`, `hybrid.expected.safetensors`: expected outputs for the calls below.
- `SHA256SUMS`: checksums for all other fixture files.

`direct` uses `q_lora_rank=None` (direct query projection), `LlamaRMSNorm`, `layernorm_type=pre`, `linear_gating_type=sigmoid_gate`, `use_shared_expert_sigmoid=true`, and `n_group=2, topk_group=1`. `hybrid` uses `q_lora_rank=16`, default zero-centered gated norms and `pre_post`, and default zero-centered gated linear output. Both use four layers with full MLA attention at indices 1 and 3 and Gated DeltaNet at 0 and 2, a dense MLP at layer 0 and MoE MLPs at layers 1–3. Both configs provide legacy `rope_scaling` with `type=yarn`; config parsing must normalize it without mutating the input.

## Generation and replay requirements

Generation backend: CPU FP32, evaluation/inference mode, one intra-op and one inter-op thread, deterministic algorithms enabled, no CUDA kernel dependency. Weight tensors are FP32; integer states and tokens are `int64`; outputs preserve the dtypes recorded in the files. `direct` weight seed is 401 and sample seed is 900; `hybrid` weight seed is 402 and sample seed is 901. Model weights were freshly constructed for each case. Replay must load the weights strictly, use the supplied ids/mask/positions, and follow the call descriptions below. The reference run was repeated in two independent fresh processes and produced byte-identical JSON and safetensors files.

## Calls and expected fields

1. Full uncached forward: call the causal-LM model with `ids`, `mask`, `positions`, `labels=ids`, `output_hidden_states=true`, and `use_cache=true` (the returned cache is ignored). Compare `logits` `(2, 6, 64)`, `hidden` `(2, 6, 32)` (the final normalized hidden state), and scalar `loss`. Labels include the padded token position; ignore index is `-100`.
2. Cached chunks: start from an empty enabled cache and call at exclusive end offsets 1, 5, and 6. Each call supplies only the new `ids` slice and its `positions` slice, plus the cumulative `mask[:, :end]`. Compare `chunk1` `(2,1,64)`, `chunk5` `(2,4,64)`, `chunk6` `(2,1,64)`. After each call, cache length must equal the offset. For full-attention layers 1 and 3, compare `stepN.1.keys`/`values` and `stepN.3.keys`/`values` shapes `(2,4,N,16)` and `(2,4,N,8)`. For linear-attention layers 0 and 2, compare `stepN.0/2.conv` `(2,32,4)`, `.recurrent` `(2,4,4,4)`, and scalar `.cumulative_length_linear`.
3. Greedy generation: prompt is the first four columns of `ids` and `mask`, `max_new_tokens=4`, model default generation settings. Compare full returned sequences `generationTrue` (caching enabled) and `generationFalse` (caching disabled), each `(2,8)`.
4. Sampled generation: same prompt, `max_new_tokens=4`, `do_sample=true`, `top_k=5`, caching enabled. Reset Torch's CPU RNG with `torch.manual_seed(900)` for `direct` or `torch.manual_seed(901)` for `hybrid` immediately before `generate`; compare `sample` `(2,8)`.

## Comparison tolerances

Names, shapes, dtypes, integer cache states (`cumulative_length_linear`), and token sequences must match exactly. For finite FP32 outputs, compare against the reference using absolute plus relative tolerance:

| Output | atol | rtol |
| --- | --- | --- |
| `logits`, `chunk1`, `chunk5`, `chunk6` | `2e-6` | `2e-5` |
| `hidden` | `2e-5` | `2e-5` |
| `loss` | `2e-6` | `2e-6` |
| full-attention `keys`, `values` | `3e-6` | `2e-5` |
| linear `conv` | `2e-6` | `1e-5` |
| linear `recurrent` | `5e-6` | `3e-5` |

These bounds allow FP32 reduction-order differences, with extra absolute margin after normalization and extra relative margin for recurrent accumulation. They are not cross-backend guarantees. The implementation may add combined or stronger tests; it must not relax these bounds or derive expected values from its own converter, cache, or quantizer under test.
