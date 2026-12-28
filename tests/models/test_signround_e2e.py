# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SignRound quantize -> save -> reload on a tiny local Llama."""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.quantization.config import METHOD, SignRoundConfig
from gptqmodel.weight_loader import safe_open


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


def test_tiny_llama_signround_roundtrip(tmp_path):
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

    qcfg = SignRoundConfig(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        iters=4,
        batch_size=4,
        calibration_rows=64,
        offload_to_disk=False,
    )
    model = GPTQModel.load(str(source), quant=qcfg, device=DEVICE, dtype=DTYPE)
    calibration = [
        "A short calibration sentence about a fox. A short calibration sentence about a fox.",
        "Another sentence about the moon. Another sentence about the moon.",
    ]
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1),
        backend=BACKEND.GPTQ_TORCH,
    )

    assert model.quantize_config.method is METHOD.SIGNROUND
    selected = _packed_modules(model)
    assert len(selected) == 14
    expected = {name: _packed_state(module) for name, module in selected}
    model.save(str(saved))

    packed_bytes = 0
    for shard in saved.glob("*.safetensors"):
        with safe_open(shard) as checkpoint:
            for key in checkpoint.keys():
                if key.rsplit(".", 1)[-1] in ("qweight", "qzeros", "scales", "g_idx"):
                    tensor = checkpoint.get_tensor(key)
                    packed_bytes += tensor.numel() * tensor.element_size()
    source_weights = 2 * (4 * 128 * 128 + 3 * 128 * 256)
    assert packed_bytes == 197_632
    assert 8 * packed_bytes / source_weights == pytest.approx(4.825)

    loaded = GPTQModel.load(
        str(saved), backend=BACKEND.GPTQ_TORCH, device=DEVICE, dtype=DTYPE
    )
    assert isinstance(loaded.quantize_config, SignRoundConfig)
    assert loaded.quantize_config.method is METHOD.SIGNROUND
    assert loaded.quantize_config.iters == 4
    assert loaded.quantize_config.batch_size == 4
    assert loaded.quantize_config.calibration_rows == 64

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
