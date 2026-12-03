# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import transformers

from gptqmodel.models.ports.emu3 import Emu3ForCausalLM, Emu3TextConfig


@pytest.mark.parametrize("training", [False, True])
def test_reference_decoder_with_padding_cache_and_residual_dropout(training):
    params = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                  "intermediate_size": 64, "vocab_size": 64, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
                  "attention_dropout": 0.15, "attn_implementation": "eager"}
    reference = transformers.Emu3ForCausalLM(transformers.Emu3TextConfig(**params)).train(training)
    local = Emu3ForCausalLM(Emu3TextConfig(**params)).train(training)
    local.load_state_dict(reference.state_dict(), strict=True)
    tokens = torch.tensor([[1, 7, 8, 2], [0, 1, 3, 4]])
    results = []
    for model in (local, reference):
        torch.manual_seed(217)
        result = model(tokens, attention_mask=tokens.ne(0), use_cache=True)
        tail = model(tokens[:, :1], cache=result.cache, use_cache=True)
        results.append((result.logits, tail.logits))
    for actual, expected in zip(*results):
        torch.testing.assert_close(actual, expected)


def test_visual_vocabulary_roundtrip_with_release_sized_alphabet(tmp_path):
    import base64

    from gptqmodel.models.ports.emu3.tokenization import Emu3Tokenizer

    text = tmp_path / "emu3.tiktoken"
    text.write_bytes(b"".join(base64.b64encode(bytes([i])) + b" " + str(i).encode() + b"\n" for i in range(256)))
    vision = tmp_path / "emu3_vision_tokens.txt"
    markers = ["<|image token|>", "<|image start|>", "<|image end|>"]
    markers.extend(f"<|visual token {i:06}|>" for i in range(32768))
    vision.write_text("\n".join(markers))
    tok = Emu3Tokenizer(str(text), str(vision))
    sample = "x<|visual token 032767|>y"
    ids = tok.encode(sample)
    assert ids == [120, 184621, 121]
    assert tok.decode(ids) == sample
    assert tok.decode(ids, skip_special_tokens=True) == "xy"
    saved = tmp_path / "saved"
    tok.save_pretrained(saved)
    assert Emu3Tokenizer.from_pretrained(saved).encode(sample) == ids
