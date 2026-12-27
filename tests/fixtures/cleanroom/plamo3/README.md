# Frozen PLaMo 3 behavior

Reference GPT-QModel 8.0.0 at ba2d8c384ae8381aaa4b5e92c275582935612ef9, before replacement. CPU eager evaluation, gradients off, FP32 parameters, deterministic algorithms enabled, one intra-op and one inter-op thread, Torch seed 437. CPython 3.14.7, Torch 2.14.1+cu130, safetensors 0.8.0, PyPcre 0.9.2, tokenizers 0.23.1, Tokenicer 0.1.14, no Transformers. This installed Torch build required the repository safety gate override. Only synthetic data and safetensors were used. No accelerator execution. Serialized weights are authoritative. A second process loaded each state strictly and reproduced every output exactly.

Prefix 1 uses single-KV attention, untied weights and explicit YaRN factor 256 even though the tiny context ratio differs. Prefix 2 uses grouped attention, scaled embeddings, tied weights and default rotary. Config JSON contains constructor arguments. Both tied names have identical stored values. Inputs and expected data are named safetensors.

| Expected key | Independent observation |
| --- | --- |
| logits, loss | Whole ids as both input and labels without cache |
| hidden | Backbone final states for ids without cache |
| padded | Whole batch with mask without cache, including padded rows |
| packed | Whole ids with positions as position_ids without cache |
| tail | Last two logits from input embeddings of ids without cache |
| stepN | Cached chunk logits at cumulative lengths 3, 6, 7, 8 in order, beginning empty and consuming only new ids |
| N.i.keys, N.i.values, N.i.seen | Cache snapshots immediately after each chunk for zero-based layer i and logical length |
| genB.C | First five ids as prompt, at most four new tokens, sampling off, B beams and cache flag C. Each path measured separately, including prompt and any EOS |

tokenizer.json contains synthetic ordered JSON rows under vocab (one per line for tokenizer.jsonl), settings for tokenizer_config.json, special for special_tokens_map.json and cases ordered as text, add_special_tokens, IDs and decoded text with special tokens retained. No released vocabulary or template. Check both direct and saved/reloaded tokenizers.

## Acceptance fixed before replacement

Require exact keys, shapes, dtypes, integer lengths, token IDs, generation sequences, strings and configuration values. All float outputs must be finite. Elementwise absolute error bound is atol plus rtol times absolute reference. For keys and values use 0.000005 and 0.00001 respectively for atol and rtol. For hidden, logits, padded, packed, tail and step outputs use 0.00002 and 0.00002. For scalar loss use 0.000005 and 0.000005. These budgets allow small FP32 reduction-order effects in projections and normalization, more accumulation through two residual blocks, and a smaller error on averaged loss. They do not qualify low-precision or accelerator results. SHA256SUMS.json covers all other files here.
