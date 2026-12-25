# Frozen GigaChat 4 observations

These are synthetic compatibility cases for ai-sage/GigaChat4-37B-A4B at 1b4ca599016ae8171b67e288811146219c93eea7. No trained weights, publisher programs, token vocabulary or templates are distributed. Reference execution was authorized for noncommercial testing. The weight files are the authoritative inputs. Do not regenerate targets from a proposed replacement.

## Environment and replay

Python 3.14.7, PyTorch 2.14.1+cu130 on CPU, safetensors 0.8.0. FP32 eval, inference mode, deterministic algorithms, one intra-op and one inter-op thread, eager attention, unfused Torch recurrence. Publisher model in a dedicated environment with Transformers 5.8.1 and tokenizers 0.22.2. Main seed 731, independent synthetic parameter seed 334 per layout. All state entries including buffers received distinct normal draws in sorted released-key order with standard deviation 0.14 for matrices and 0.09 for vectors, offset one for norm.weight suffixes. The cases use smaller widths and lower clipping limits to exercise nonlinearities. No production FP8 model inference was attempted.

Each main path was repeated in a separate process with a fresh model and strict reload of the saved state. All fixture bytes matched. The auxiliary standalone draft is an observable pre-change compatibility contract at GPT-QModel ba2d8c384ae8381aaa4b5e92c275582935612ef9, seed 591, Transformers 5.26.0 and tokenizers 0.23.3. It was repeated from scratch and separately verified by strict weight reload. The publisher LM exposes no corresponding draft call. The package safety gate was bypassed only in the isolated old-runtime measurements on this PyTorch version. Use a supported runtime for new work. No pickle inputs.

## Cases

Each of hybrid and dense has config.json, released-name weights.safetensors, inputs.safetensors and expected.safetensors. Both have a linear first layer with dense FFN, then full attention with routed and shared experts. Hybrid uses YaRN, interleaved MLA and sparse top-3. Dense uses a full attention exception without indexing, ordinary split-half RoPE and two expert groups. Supply the config as release fields. Use independent fresh cache state for each experiment.

| Expected key | Measurement |
|---|---|
| hidden | Last normalized backbone output on ids |
| full | All LM logits on ids, no cache |
| embeds | Same call using only the embedding lookup result |
| loss | Scalar causal loss with ids as labels |
| offset | Final two logits with supplied positions, logits_to_keep of 2 |
| padded | Logits on padded with mask, only valid rows in batch-major order |
| logits4, logits5, logits7 | Successive cache calls consuming 4, 1, 2 tokens of ids, all-ones masks of cumulative lengths |
| lengthN | Cache length after consuming N total tokens |
| conv_states0_N, recurrent_states0_N | Raw convolution window and recurrent matrix immediately after each call |
| key_cache1_N, value_cache1_N, index_key_cache1_N | Expanded post-rotation keys, values and hybrid-only rotated index keys after each call |
| gen00, gen01, gen10, gen11 | Full returned sequences including the first four prompt tokens of ids. First digit enables caching, second enables sampling. Use all-ones prompt mask, four new tokens maximum, single beam, seed 992 reset before each call. Sampling uses temperature 0.7 and top_k 5. Greedy uses defaults. |

The two fully masked query rows in hybrid have nonfinite publisher logits. Their predictions are outside the comparison domain. Require finite behavior and zero attention contribution there under the package contract. For selection ties require the earlier position. Published main cases avoid a tie at the tested full-sequence sparse selection boundary. Do not equate cached and uncached references by assumption.

Hybrid draft_inputs and draft_weights are independent inputs for one draft token per row at position zero, no mask. Draft weight keys are standalone canonical names. Compare draft_expected hidden and project_logits outputs. The tokenizer.json fixture is a list of raw text, expected IDs with no special insertion, and decoded text using the authorized release tokenizer (asset SHA-256 359786e8a6ef4574d560d34c870ebb129120a0353b4ddd3960c36a50808d72f3). It is not a tokenizer asset.

The separate block case is an arithmetic layout oracle, not a publisher forward. Its miniature [192,256] E4M3 matrix uses 128-square blocks and a partial lower row of tiles. Seed 219. Compare block_expected output with the two input rows multiplied by the transpose of the decoded matrix. Independent scalar products agree exactly with FP32 matrix multiplication on these small dyadic values. Only the serialized FP8 storage uses reduced precision.

## Acceptance thresholds fixed before implementation

Require exact names after boundary translation, shapes, integer values, lengths, token IDs, decoded strings and error types. Compare generation exactly on the pinned sampling runtime. RNG differences on another runtime require replay on the pinned stack. Require exact decoded block products. FP32 comparisons are elementwise with absolute plus relative times absolute reference bound. No nonfinite values in compared tensors.

| Target | Absolute | Relative |
|---|---:|---:|
| hidden, draft hidden | 0.00002 | 0.00002 |
| full, embeds, offset, padded, logitsN, draft logits | 0.00002 | 0.00002 |
| loss | 0.000005 | 0.000005 |
| convolution, K, V, index keys | 0.00001 | 0.00001 |
| recurrent matrices | 0.00002 | 0.00002 |

Fresh same-stack replay was byte exact. CPU chunk versus full differences stayed below 0.000002 for logits. The allowances cover different FP32 reduction orders, nonlinear amplification and recurrent accumulation, with a smaller allowance for direct projections and averaged loss. They do not accommodate changed expert routing or tokens. SHA256SUMS covers every sibling payload recursively except itself.
