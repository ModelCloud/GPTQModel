---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
name: gptqmodel-tokenizer-normalization
description: Diagnose token IDs, special tokens and chat-template rendering in GPT-QModel's shared tokenizer implementation.
---

# GPT-QModel tokenizer normalization

## At a glance

For tokenizer, chat-template or generation-quality changes, compare the dense
baseline, rendered prompts and input IDs first. Put reusable normalization in
`gptqmodel_torch.tokenization` and exercise it through the owning loader.

## Diagnose the boundary

1. Reproduce with the non-quantized model before attributing low scores or malformed output to quantization.
2. Capture the exact raw text, rendered chat-template text, input IDs, attention mask, special-token settings, tokenizer class, tokenizer config, and the tested GPT-QModel and reference revisions.
3. Compare the appropriate independent reference, the current in-tree loader and the proposed normalization on the same prompts. Include strings that expose the suspected boundary or regex error.
4. Run a small dense-model evaluation with the same task, generation settings, and evaluator. If dense and quantized runs fail similarly, fix the tokenizer or template before changing quantization code.
5. Put tokenizer compatibility, special-token repair, and model chat-template normalization in the shared tokenizer path. Keep benchmark-specific prompts and answer extraction with the evaluation project.

Fix the underlying compatibility rule and preserve explicit caller overrides
with patterns such as `setdefault` unless the checkpoint contract requires a
correction.

## Implement and verify

1. Route standalone checkpoint assets through `gptqmodel_torch.load_tokenizer` and integrated tokenizers through `load_hf_tokenizer`.
2. Exercise the corrected default, an explicit caller override and the fallback path. Verify the public load result against an independent oracle. Use SentencePiece and tiktoken packages only for test comparisons.
3. Re-run the dense baseline, then quantized save/reload/inference and the affected evaluation tasks. Compare exact rendered prompts and input IDs before comparing scores and record the tested revisions.
