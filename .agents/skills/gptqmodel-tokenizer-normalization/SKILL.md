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

## Tokenizer provider selection

Hold the model family fixed and vary the declared tokenizer and serialized
graph. Pair [Fuyu's usual ByteFallback graph](../../../tests/test_fuyu_owned_decode.py)
with a declared GPT-2 ByteLevel checkpoint. Exercise the public tokenizer
and the port loader. Check the selected provider and compare exact IDs and
decoded text with the serialized graph run independently. With the
[tiny ByteLevel vocabulary](../../../tests/test_package_tokenizer_selection.py)
and automatic special tokens disabled, `"a"` encodes as `[1]` and `" a"` as
`[5]` when prefix insertion is off. A round trip alone can hide a wrong ID.

## Added literals and byte runs

Warm the ByteLevel decoder on model IDs. On that same tokenizer, add
`new-é-token` and `new-中-token` in separate calls, then add the first again.
Check distinct stable IDs, two new vocabulary entries and zero growth on
the duplicate. The first spelling fits the byte alphabet but decoding it
as bytes corrupts the text. The second exposes invalid byte lookups.

Surround each literal with model pieces `["Ã", "©"]` on both sides.
Assert the exact string, for example `énew-é-tokené`. This catches both
decoding each piece separately and losing pending bytes at a literal.
Include a literal with a space. Check direct conversion and, where the
fixture has IDs for the pieces, public decode.

For each [Kimi port](../../../tests/test_kimi_native_decode.py), check
`decode(ids)` and `decode(ids, skip_special_tokens=False)` against the
literal expectation for both the added ID alone and the mixed sequence.
Passing an explicit default can route around a native decoder that raises
`KeyError` on runtime additions. Verify plain model IDs still take the
eligible native path. For [Dream](../../../tests/test_dream_local_port.py),
check the added ID through public decode even with a tiny model vocabulary.
