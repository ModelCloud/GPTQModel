# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Exercise the real CPU model, processor, packer and checkpoint reader."""

# GPU=-1

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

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
from gptqmodel.weight_loader import CheckpointSession


@pytest.fixture
def tiny_model(tmp_path):
    return _make_tiny_model(tmp_path)


def _make_tiny_model(tmp_path):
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


def _run(source, ids, dest, bits, fmt, option, dynamic=None, *, device="cpu"):
    config = GPTQConfig(
        bits=bits, group_size=128, format=fmt, iterative=option,
        placement=PlacementConfig(device=device), offload=OffloadConfig(enabled=False), dynamic=dynamic,
    )
    model = GPTQModel.load(str(source), quantization=config, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    samples = [{"input_ids": x, "attention_mask": torch.ones_like(x)} for x in ids.split(1)]
    model.quantize(CalibrationConfig(dataset=samples, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    model.save(dest)
    assert config.sym  # The caller's initialization policy survives packing.
    return model, load_file(str(dest / "model.safetensors"))


def _reload(path, backend, *, device="cpu", dtype=torch.bfloat16):
    return GPTQModel.load(
        str(path), backend=backend, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=dtype),
    )


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("fmt,mode", [
    (fmt, mode) for fmt in (FORMAT.GPTQ_V2, FORMAT.GPTQ) for mode in ("mirror", "symmetric")
] + [(FORMAT.GPTQ_V2, "signed")])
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
    scales = [v for k, v in packed.items() if k.endswith(".scales")]
    assert all((v != 0).all() for v in scales)
    assert any((v < 0).any() for v in scales) == (mode == "signed")
    saved = json.loads((dest / "config.json").read_text())["quantization_config"]
    assert saved["sym"] == (mode != "mirror")
    assert saved["meta"]["iterative"] == {"max_rounds": 3, "mode": mode}
    assert saved["quant_method"] == "gptq"
    assert saved["meta"].get("gptq_signed_scales") is (True if mode == "signed" else None)
    restored = _reload(dest, BACKEND.TORCH)
    assert restored.quantize_config.iterative == opt
    assert restored.quantize_config.sym == (mode != "mirror")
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
    for saved_dir in (dest, tmp_path / "again"):
        metadata = CheckpointSession(saved_dir).metadata()
        assert metadata.get("gptq_signed_scales") == ("true" if mode == "signed" else None)
    assert packed.keys() == again.keys()
    assert all(torch.equal(t, again[k]) for k, t in packed.items())

    if mode == "signed":
        reloaded = _reload(tmp_path / "again", BACKEND.AUTO)
        mirror, _ = _run(
            source, ids, tmp_path / "mirror", bits, fmt, IterativeGPTQConfig(max_rounds=3, mode="mirror"),
            {projection: {"iterative": None}},
        )
        reloaded.model.eval()
        mirror.model.eval()
        with torch.inference_mode():
            for name in diagnostics:
                target = reloaded.model.get_submodule(name)
                assert target.gptq_signed_scales
                assert torch.equal(
                    target.dequantize_weight(dtype=torch.float32),
                    mirror.model.get_submodule(name).dequantize_weight(dtype=torch.float32),
                )
            assert not reloaded.model.get_submodule(projection).gptq_signed_scales
            for other in (mirror, reloaded):
                torch.testing.assert_close(other.model(input_ids=example).logits, expected, atol=0, rtol=0)
        reloaded.quantize_config.format = FORMAT.GPTQ
        with pytest.raises(ValueError, match="signed"):
            reloaded.save(tmp_path / "wrong_format")


def test_corrupt_signed_checkpoint(tiny_model, tmp_path):
    source, ids = tiny_model
    dest = tmp_path / "signed"
    _, packed = _run(source, ids, dest, 4, FORMAT.GPTQ_V2, {"mode": "signed", "max_rounds": 3})
    config = json.loads((dest / "config.json").read_text())
    path = dest / "model.safetensors"

    key = "model.layers.0.self_attn.k.qzeros"
    save_file({**packed, key: torch.zeros_like(packed[key])}, str(path), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="midpoint"):
        _reload(dest, BACKEND.TORCH)
    key = "model.layers.0.self_attn.k.scales"
    bad = packed[key].clone()
    bad[0, 0] = -0.0
    save_file({**packed, key: bad}, str(path), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="signed scales"):
        _reload(dest, BACKEND.TORCH)
    save_file(packed, str(path), metadata={"format": "pt"})
    meta = config["quantization_config"]["meta"]
    del meta["gptq_signed_scales"]
    (dest / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="gptq_signed_scales"):
        _reload(dest, BACKEND.TORCH)
    del meta["iterative"]
    (dest / "config.json").write_text(json.dumps(config))
    (dest / "quantize_config.json").write_text(json.dumps(config["quantization_config"]))
    with pytest.raises(ValueError, match="undeclared negative"):
        _reload(dest, BACKEND.TORCH)

    with pytest.raises(ValueError, match="undeclared negative"):
        _reload(dest, BACKEND.AUTO)


def test_signed_dynamic_only(tiny_model, tmp_path):
    source, ids = tiny_model
    path = tmp_path / "selective"
    key = "model.layers.0.self_attn.k"
    option = {"mode": "signed", "max_rounds": 3}
    _, packed = _run(source, ids, path, 3, FORMAT.GPTQ_V2, None, {key: {"iterative": option}})
    assert (packed[key + ".scales"] < 0).any()
    restored = _reload(path, BACKEND.AUTO)
    signed_names = [n for n, m in restored.model.named_modules() if getattr(m, "gptq_signed_scales", False)]
    assert signed_names == [key]
    assert restored.quantize_config.iterative is None
    restored.quantize_config.dynamic = {key: {"iterative": None}}
    with pytest.raises(ValueError, match="signed scale policy"):
        restored.save(tmp_path / "invalid")
    with pytest.raises(ValueError, match="Torch CPU"):
        _reload(path, BACKEND.MARLIN)
