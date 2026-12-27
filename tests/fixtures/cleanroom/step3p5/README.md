# Step-3.5-Flash frozen compatibility data

Reference GPT-QModel ba2d8c384ae8381aaa4b5e92c275582935612ef9, matching release stepfun-ai/Step-3.5-Flash ab446a3de5e171ea341227e24bb1f090e1b771f7. These are synthetic pre-rewrite observations. No publisher weights or publisher execution. See versions.json. CPU FP32 eager attention, evaluation and inference mode, deterministic algorithms enabled, one intra-op and one inter-op thread. Model seed 271. Torch build 2.15.0+cu132. No CUDA computation.

Each case has constructor fields in JSON. Hybrid uses bias and sigmoid, dense disables routing, softmax has no router bias. Load weights strictly by canonical name or translate the equivalent released layout. Both files describe the same parameters. Inputs and expected observations are separate safetensors. A second interpreter built fresh models and loaded the canonical files. All 126 output tensors matched bit for bit. The second pass used the runtime's deprecated past_key_values output alias to inspect cache, equivalent to cache.

## Independent calls

- Full sequence ids with identical labels and caching off yields full logits, mean shifted loss, final hidden, attention probabilities for layers 0 and 1, and router logits in MoE layer order. Request hidden states, attentions and router logits.
- Padded logits use padded, mask and positions together with caching off. Compare all rows including padding.
- Dynamic cache begins empty for ids. Consecutive chunk lengths 3, 3, 1 give step3, step6 and step7. Each contains chunk logits, logical length, and stored k and v for each zero-based layer after that call.
- Each generation starts with the first five columns of ids and an all-ones mask, four new tokens maximum, default special tokens from case JSON. Reset Torch seed to 549 for each call. Greedy disables sampling. Sample enables temperature 0.8 and top_k 5. False and True suffixes specify use_cache independently. Compare whole returned sequences including prompts. Sampling is pinned to this CPU stack.

## Acceptance fixed before implementation

Require exact names, shapes, dtypes, integers, token sequences, cache lengths and loaded parameter values. Reject nonfinite floats. Elementwise absolute error at most atol plus rtol times absolute reference. For attention probabilities use 2e-6 and 1e-5. For cache K/V and router logits use 5e-6 and 2e-5. For final hidden and all logits use 2e-5 and 2e-5. For loss use 2e-6 and 2e-6. These allowances cover FP32 reduction ordering, with more absolute slack after residual accumulation and normalization. Routing choices and token IDs have no rounding allowance. SHA256SUMS covers all other fixture files.
