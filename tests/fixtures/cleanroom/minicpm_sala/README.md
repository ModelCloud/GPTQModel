# Frozen MiniCPM-SALA behavior

The reference is the unmodified GPT-QModel port at ba2d8c384ae8381aaa4b5e92c275582935612ef9. These are synthetic observations for a replacement. They do not measure publisher checkpoint quality. Python 3.13.18, Torch 2.16.0+cpu, Transformers 5.26.0, safetensors 0.8.0, CPU FP32, eval, gradients off, deterministic algorithms, one intra-op and one inter-op thread. Sparse scoring includes the semantic BF16 rounding boundary. Seed 144 per case for initialization and random token IDs. Use the supplied tensors, independent of initialization order. Two fresh processes strictly loaded the same released-name weights and produced byte-identical files. SHA256SUMS covers every other fixture file, relative to this directory.

## Replay

Each case contains config.json and weights, inputs and expected safetensors. Match every weight exactly after name translation. The hybrid case covers gated full and rotary recurrent attention. Sparse uses small compression windows, threshold 8, ties before coarse windows exist and selective attention beyond four blocks. Grouped uses six Lightning query heads, two KV heads, attention biases, reciprocal-width scaling and no optional gates or Lightning norms.

- The full uncached call uses ids, mask, positions and labels equal to ids, including padding. Request hidden states. Compare logits, final normalized hidden and mean loss. A separate uncached call without labels retains the final two logits positions as last2.
- One fresh cache receives the same batch in slices ending at exclusive offsets 7, 8, 66 and 67. Supply corresponding positions and the entire mask through each offset. Compare stepN.logits for incoming tokens only, stepN.length, full-layer compact keys and values, and Lightning state. The second row starts with three masked tokens and ends with a masked token. K1 and K2 observations named stepN.k1.row and stepN.k2.row use zero-based rows and shape [KV heads, complete windows, head width]. Absence means compression has not started. A present empty tensor means no complete window. Compare the recurrent state reordered by rows [1,0,1] against reordered, then the sequence length after reset against reset.
- generate.C.S records complete IDs from independent calls on prompt with all-visible mask, five new tokens, pad 0, EOS disabled. C and S are the string booleans True or False for cache use and sampling. Start every call with Torch seed 267. Greedy uses default generation settings with sampling disabled. Sampling uses temperature 0.85 and top_k 0. Compare each path with its own record, including prompt. No modality processor applies.

## Acceptance fixed before replacement

Keys, shapes, dtypes, finite values, masks, lengths, token IDs and other discrete observations are exact. For floats require each absolute error to be at most atol plus rtol times the reference magnitude. Use the following limits including masked positions.

| Outputs | atol | rtol |
|---|---:|---:|
| keys, values, k1, k2 | 0.000003 | 0.000003 |
| state, reordered | 0.00005 | 0.00002 |
| hidden | 0.00003 | 0.00002 |
| logits, last2, step logits | 0.00001 | 0.00002 |
| loss | 0.000003 | 0.000003 |

First-layer projections and short means have few reductions. Recurrent state accumulates up to 67 outer products with cancellation. Residual normalization can amplify small errors before the scaled readout. Mean loss has a short reduction. These budgets allow FP32 reduction order variation, with absolute floors near zero. Same-reference replay required exact equality. Sampling is pinned to this CPU runtime and RNG. No CUDA or trained-model equivalence is implied.
