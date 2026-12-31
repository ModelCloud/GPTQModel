# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real CPU model, processor, packer and checkpoint reader."""

# GPU=-1

import json

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel import (
    BACKEND,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    IterativeGPTQConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.quantization import FORMAT


@pytest.fixture
def tiny_model(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    path = tmp_path / "source"
    vocab = {"[UNK]": 0, "[PAD]": 1, **{str(i): i + 2 for i in range(126)}}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]").save_pretrained(path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        model = LlamaForCausalLM(LlamaConfig(
            hidden_size=256, intermediate_size=384, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=4, vocab_size=128, max_position_embeddings=128, pad_token_id=1,
        ))
        # Weak groups make the influence of the neighboring group large
        # enough to exercise actual negative scales during the solve.
        with torch.no_grad():
            key = model.model.layers[0].self_attn.k_proj.weight
            key[:128, :128].mul_(0.001)
            key[128:, 128:].mul_(0.001)
        model.save_pretrained(path)
        ids = torch.randint(3, 128, (6, 64))
    return path, ids


def _run(source, ids, dest, bits, fmt, option, dynamic=None):
    config = GPTQConfig(
        bits=bits, group_size=128, format=fmt, iterative=option,
        placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), dynamic=dynamic,
    )
    model = GPTQModel.load(str(source), quantization=config, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    samples = [{"input_ids": x, "attention_mask": torch.ones_like(x)} for x in ids.split(1)]
    model.quantize(CalibrationConfig(dataset=samples, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    model.save(dest)
    assert config.sym  # The caller's initialization policy survives packing.
    return model, load_file(str(dest / "model.safetensors"))


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("fmt", [FORMAT.GPTQ_V2, FORMAT.GPTQ])
@pytest.mark.parametrize("mode", ["mirror", "symmetric"])
def test_iterative_gptq_save_reload(tiny_model, tmp_path, bits, fmt, mode):
    source, ids = tiny_model
    _, base = _run(source, ids, tmp_path / "base", bits, fmt, None)
    _, zero = _run(source, ids, tmp_path / "zero", bits, fmt, {"max_rounds": 0})
    assert base.keys() == zero.keys() and all(torch.equal(t, zero[k]) for k, t in base.items())
    projection = "model.layers.0.self_attn.q"
    dest = tmp_path / "refined"
    opt = IterativeGPTQConfig(max_rounds=3, mode=mode)
    model, packed = _run(source, ids, dest, bits, fmt, opt, {projection: {"iterative": None}})
    diagnostics = model.iterative_gptq_diagnostics["layers"]
    assert len(diagnostics) == 6 and projection not in diagnostics
    assert all(entry["tried"] and entry["nf28"]["dense_bytes"] for entry in diagnostics.values())
    assert base.keys() == packed.keys()
    assert all(t.shape == packed[k].shape and t.dtype == packed[k].dtype for k, t in base.items())
    # Seven projections, including the shared int32 group indices.
    count = 4 * 256 * 256 + 3 * 256 * 384
    predicted = count * bits // 8 + count // 128 * (bits + 16) // 8 + (6 * 256 + 384) * 4
    measured = sum(v.nbytes for k, v in packed.items() if k.endswith((".qweight", ".qzeros", ".g_idx", ".scales")))
    assert measured == predicted
    changed_zeros = any(not torch.equal(base[k], v) for k, v in packed.items() if k.endswith(".qzeros"))
    assert changed_zeros == (mode == "mirror")
    for field in ("qweight", "qzeros", "scales", "g_idx"):
        key = f"{projection}.{field}"
        assert torch.equal(packed[key], base[key])
    assert any(not torch.equal(base[k], v) for k, v in packed.items() if k.endswith(".scales"))
    assert all((v > 0).all() for k, v in packed.items() if k.endswith(".scales"))
    saved = json.loads((dest / "config.json").read_text())["quantization_config"]
    assert saved["sym"] == (mode == "symmetric")
    assert saved["meta"]["iterative"] == {"max_rounds": 3, "mode": mode}
    assert saved["quant_method"] == "gptq"
    restored = GPTQModel.load(str(dest), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    assert restored.quantize_config.iterative == opt
    assert restored.quantize_config.sym == (mode == "symmetric")
    for instance in (model, restored):
        instance.model.eval()
    with torch.inference_mode():
        example = ids[:1, :16]
        expected = model.model(input_ids=example).logits
        actual = restored.model(input_ids=example).logits
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))
    restored.save(tmp_path / "again")
    again = load_file(str(tmp_path / "again" / "model.safetensors"))
    assert packed.keys() == again.keys()
    assert all(torch.equal(t, again[k]) for k, t in packed.items())
