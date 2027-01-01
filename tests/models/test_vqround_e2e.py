# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VQRound quantize -> save -> reload on a tiny local Llama.

The checkpoint stays an ordinary GPTQ-packed artifact while the published
``method`` and the VQRound solver settings recorded in ``meta`` survive the
round trip.
"""

import json

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.quantization.config import METHOD, VQRoundConfig


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16


def _tokenizer():
    words = (
        "[UNK]", "[PAD]", "<s>", "</s>", "A", "short", "calibration", "sentence",
        "about", "fox", "Another", "moon", ".", "runs",
    )
    inner = Tokenizer(
        models.WordLevel(vocab={word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    inner.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=inner,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="<s>",
        eos_token="</s>",
    )


def _packed_modules(model):
    return [
        (name, module)
        for name, module in model.model.named_modules()
        if hasattr(module, "qweight")
    ]


def _packed_state(module):
    return {
        key: tensor.detach().cpu()
        for key, tensor in module.state_dict().items()
        if key in ("qweight", "qzeros", "scales", "g_idx")
    }


@pytest.mark.parametrize("desc_act", [False, True])
def test_tiny_llama_vqround_roundtrip(tmp_path, desc_act):
    torch.manual_seed(41)
    source = tmp_path / "source"
    saved = tmp_path / "quantized"
    source.mkdir()
    tokenizer = _tokenizer()
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        bos_token_id=2,
        eos_token_id=3,
        pad_token_id=1,
    )
    LlamaForCausalLM(config).save_pretrained(source)
    tokenizer.save_pretrained(source)

    qcfg = VQRoundConfig(
        bits=3,
        group_size=16,
        sym=False,
        vector_dim=4,
        codebook_size=8,
        kmeans_iters=2,
        desc_act=desc_act,
        offload=OffloadConfig(enabled=False),
    )
    model = GPTQModel.load(str(source), quantization=qcfg, placement=PlacementConfig(device=DEVICE), dtypes=DtypeConfig(compute=DTYPE))
    calibration = [
        "A short calibration sentence about a fox. A short calibration sentence about a fox.",
        "Another sentence about the moon. Another sentence about the moon.",
    ]
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1),
        backend=BACKEND.GPTQ_TORCH,
    )

    assert model.quantize_config.method is METHOD.VQROUND
    selected = _packed_modules(model)
    assert len(selected) == 14
    expected = {name: _packed_state(module) for name, module in selected}

    model.save(str(saved))
    packed_keys = {f"{name}.{key}" for name, tensors in expected.items() for key in tensors}
    stored_bytes = 0
    for shard in saved.glob("*.safetensors"):
        with shard.open("rb") as handle:
            header_size = int.from_bytes(handle.read(8), "little")
            header = json.loads(handle.read(header_size))
        for key in packed_keys.intersection(header):
            start, end = header[key]["data_offsets"]
            stored_bytes += end - start
            packed_keys.remove(key)
    assert not packed_keys
    # Two layers with four 64×64 and three 64×128 quantized projections each.
    assert 8 * stored_bytes / (2 * (4 * 64**2 + 3 * 64 * 128)) == pytest.approx(4.5875)

    with open(saved / "config.json") as handle:
        saved_config = json.load(handle)["quantization_config"]
    assert saved_config["quant_method"] == "gptq"
    assert saved_config["method"] == "vqround"
    meta = saved_config["meta"]
    assert meta["vector_dim"] == 4
    assert meta["codebook_size"] == 8
    assert meta["kmeans_iters"] == 2
    assert meta["initialization"] == "gptq"
    assert meta["rounding_gamma"] == pytest.approx(-0.1)
    assert meta["rounding_zeta"] == pytest.approx(1.1)

    loaded = GPTQModel.load(
        str(saved), backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device=DEVICE), dtypes=DtypeConfig(compute=DTYPE)
    )
    assert isinstance(loaded.quantize_config, VQRoundConfig)
    assert loaded.quantize_config.method is METHOD.VQROUND
    assert loaded.quantize_config.vector_dim == 4
    assert loaded.quantize_config.codebook_size == 8
    assert loaded.quantize_config.kmeans_iters == 2
    assert loaded.quantize_config.desc_act is desc_act

    restored = _packed_modules(loaded)
    assert [name for name, _ in restored] == [name for name, _ in selected]
    for name, module in restored:
        state = _packed_state(module)
        assert state.keys() == expected[name].keys()
        for key, tensor in expected[name].items():
            torch.testing.assert_close(state[key], tensor, rtol=0, atol=0)

    ids = tokenizer("A fox runs", return_tensors="pt").input_ids.to(DEVICE)
    with torch.inference_mode():
        logits = loaded.model(input_ids=ids).logits
    assert logits.shape == (1, ids.shape[1], 32)
    assert torch.isfinite(logits).all()
