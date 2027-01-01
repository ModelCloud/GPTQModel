# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""QuantEase quantize -> save -> reload on a tiny local Llama.

The checkpoint stays an ordinary GPTQ-packed artifact while the published
``method`` and the QuantEase solver settings recorded in ``meta`` survive the
round trip.
"""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.quantization.config import METHOD, QuantEaseConfig
from gptqmodel.weight_loader import safe_open


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16
FALLBACK_MODULE = "model.layers.0.self_attn.q"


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


@pytest.mark.parametrize(
    ("desc_act", "dynamic"),
    [
        (False, None),
        (True, None),
        pytest.param(
            False,
            {FALLBACK_MODULE: {"fallback": {"strategy": "mean", "threshold": 1000}}},
            id="mean-fallback",
        ),
    ],
)
def test_tiny_llama_quantease_roundtrip(tmp_path, desc_act, dynamic):
    torch.manual_seed(41)
    source = tmp_path / "source"
    saved = tmp_path / "quantized"
    source.mkdir()
    tokenizer = _tokenizer()
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=128,
        intermediate_size=256,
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

    qcfg = QuantEaseConfig(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=desc_act,
        rounds=4,
        relax_projection=False,
        fixed_point_stop=True,
        dynamic=dynamic,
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

    # QuantEase keeps its own method; the tensors are ordinary GPTQ packing.
    assert model.quantize_config.method is METHOD.QUANTEASE
    selected = _packed_modules(model)
    assert len(selected) == 14
    expected = {name: _packed_state(module) for name, module in selected}

    meta = getattr(model.quantize_config, "meta", None) or {}
    assert "quantease_diagnostics" not in meta

    model.save(str(saved))
    packed_bytes = 0
    for shard in saved.glob("*.safetensors"):
        with safe_open(shard) as checkpoint:
            for key in checkpoint.keys():
                if key.rsplit(".", 1)[-1] in ("qweight", "qzeros", "scales", "g_idx"):
                    tensor = checkpoint.get_tensor(key)
                    packed_bytes += tensor.numel() * tensor.element_size()
    # Two layers, each with four 128 x 128 and three 128 x 256 projections.
    source_weights = 2 * (4 * 128 * 128 + 3 * 128 * 256)
    assert packed_bytes == 197_632
    assert 8 * packed_bytes / source_weights == pytest.approx(4.825)

    loaded = GPTQModel.load(
        str(saved), backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device=DEVICE), dtypes=DtypeConfig(compute=DTYPE)
    )

    assert isinstance(loaded.quantize_config, QuantEaseConfig)
    assert loaded.quantize_config.method is METHOD.QUANTEASE
    assert loaded.quantize_config.rounds == 4
    assert loaded.quantize_config.relax_projection is False
    assert loaded.quantize_config.fixed_point_stop is True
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
