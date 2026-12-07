---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
name: gptqmodel-tokenizer-normalization
description: Diagnose token IDs, special tokens and chat-template rendering. Route reusable normalization to Tokenicer and verify its released behavior in GPT-QModel.
---

# GPT-QModel tokenizer normalization

## At a glance

For tokenizer, chat-template or generation-quality changes, compare the dense
baseline, rendered prompts and input IDs first. Repair reusable normalization
in [Tokenicer](https://github.com/ModelCloud/Tokenicer); consume its release
through `Tokenicer.load()` rather than patching individual GPT-QModel loaders.

## Diagnose the boundary

1. Reproduce with the non-quantized model before attributing low scores or malformed output to quantization.
2. Capture the exact raw text, rendered chat-template text, input IDs, attention mask, special-token settings, tokenizer class, tokenizer config, and Transformers/Tokenicer versions.
3. Compare direct `AutoTokenizer` behavior, current `Tokenicer.load()`, and the proposed normalization on the same prompts. Include strings that expose the suspected boundary or regex error.
4. Run a small dense-model evaluation with the same task, generation settings, and evaluator used for the quantized model. If dense and quantized runs fail similarly, fix the tokenizer or template before changing quantization code.
5. Separate reusable tokenizer behavior from evaluator-specific prompt construction. AutoTokenizer kwargs, tokenizer compatibility, special-token repair, and model chat-template normalization belong in Tokenicer. A benchmark task's own few-shot or answer-extraction format remains in the evaluation project.

Do not suppress a correctness warning or hard-code a GPT-QModel model-name check when Tokenicer can normalize the underlying behavior. Preserve explicit caller overrides with patterns such as `setdefault` unless the upstream API documents a mandatory correction.

## Implement upstream first

Implement reusable normalization across Tokenicer's load and fallback paths.
Test the corrected default and an explicit caller override. Run the focused
and full Tokenicer suites, update its version according to its release policy,
and follow the [upstream contribution workflow](../gptqmodel-agent-workflow/SKILL.md#contribute-fixes-and-features-upstream).
Record the before/after token IDs or rendered prompt and the release version
needed by GPT-QModel.

## Consume the correction in GPT-QModel

1. Route all normal tokenizer construction through `Tokenicer.load()`; avoid new direct `AutoTokenizer.from_pretrained()` paths in model loaders.
2. After the Tokenicer release is available, raise GPT-QModel's minimum Tokenicer version and remove duplicated compatibility code in the same change.
3. Add a GPT-QModel regression that proves the public load path receives normalized behavior without reimplementing Tokenicer internals.
4. Re-run the dense baseline, then quantized save/reload/inference and the affected evaluation tasks. Compare exact prompt rendering and input IDs before comparing scores.
