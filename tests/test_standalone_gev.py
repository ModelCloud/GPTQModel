# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GEV slot-head conversion from Gemma 4 weights and published-style dense LoRA."""

import json

import pytest
import torch
from torch.nn import functional as F

from tests.test_standalone_beam import unpack_weights
from tests.test_standalone_gemma4_moe import _fuse_expert_weights, _requests, _source


def _write(source, filename, data):
    (source / filename).write_text(json.dumps(data), encoding="utf-8")


def _decision_source(source):
    from safetensors.torch import save_file

    base = _source(source)
    save_file({"proj.weight": torch.randn(7, 64) * 0.17, "proj.bias": torch.linspace(-0.4, 0.5, 7)}, source / "head.safetensors")
    _write(source, "judge_config.json", {
        "hidden_size": 64, "weights_mode": "dual", "adapter_subfolder": "adapter", "softcap": 0.9,
        "slots": {"num_slots": 7, "verbalizers": list("ABCDEFG"), "ranges": {"noul": [0, 2], "choice": [4, 7], "score": [2, 4]}},
    })
    _write(source, "calibration.json", {"per_kind": {"noul": 0.55, "choice": 0.8, "score": 1.4}})
    (source / "adapter").mkdir()
    _write(source / "adapter", "adapter_config.json", {
        "peft_type": "LORA", "r": 3, "lora_alpha": 7,
        "target_modules": r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
    })
    projections = {
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    }
    factors = {}
    for key, weight in base.items():
        if not key.startswith("model.language_model.layers.") or key.split(".")[-2] not in projections:
            continue
        owner = "base_model.model." + key.removesuffix(".weight")
        factors[owner + ".lora_A.weight"] = torch.randn(3, weight.size(1)) * 0.07
        factors[owner + ".lora_B.weight"] = torch.randn(weight.size(0), 3) * 0.07
    save_file(factors, source / "adapter" / "adapter_model.safetensors")
    return base, factors


@pytest.mark.parametrize("fmt", ["gemm", "gptq_v2"])
@torch.inference_mode()
def test_gev_folds_dense_adapter_and_scores_prepared_media(tmp_path, fmt):
    from transformers import Gemma4Config, Gemma4Model

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.awq_quantize import quantize_awq_weight
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
    from gptqmodel_torch.checkpoint_inspection import inspect_checkpoint

    source, packed = tmp_path / "source", tmp_path / "packed"
    base, factors = _decision_source(source)
    calibration_data = [[2, 8, 11, 4, 64, 17], [14, 21, 6, 11, 12, 15]] if fmt == "gptq_v2" else None
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=fmt, calibration_data=calibration_data)
    assert inspect_checkpoint(packed).model_type == "jev"
    assert not (packed / "adapter").exists()
    model = load_checkpoint(packed, dtype=torch.float32)
    stored = dict(checkpoint_tensors(packed))
    assert "backbone.lm_head.weight" not in stored

    owner = "model.language_model.layers.0.self_attn.q_proj"
    if fmt == "gemm":
        prefix = "base_model.model." + owner
        weight = base[owner + ".weight"]
        updated = weight.float() + (factors[prefix + ".lora_B.weight"] @ factors[prefix + ".lora_A.weight"]) * (7 / 3)
        expected = quantize_awq_weight(updated.to(weight.dtype), group_size=16)
        assert not torch.equal(expected["qweight"], quantize_awq_weight(weight, group_size=16)["qweight"])
        for suffix, tensor in expected.items():
            torch.testing.assert_close(stored[f"backbone.{owner}.{suffix}"], tensor, rtol=0, atol=0)

    unpacked = unpack_weights(stored, fmt, 16, torch.float32)
    config = Gemma4Config.from_dict(json.loads((packed / "config.json").read_text(encoding="utf-8"))["text_config"])
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    reference = Gemma4Model(config).eval()
    state = {key.removeprefix("backbone.model."): value for key, value in unpacked.items() if key.startswith("backbone.model.")}
    _fuse_expert_weights(state, config.text_config.num_experts)
    reference.load_state_dict(state, strict=True)

    for request in _requests(*model.backbone.media_ids[:2], torch.float32, "cpu"):
        hidden = reference(**request, use_cache=False).last_hidden_state
        expected_logits, expected_probs = [], []
        for mark, start, count, temperature in ((2, 0, 2, 0.55), (4, 4, 3, 0.8), (6, 2, 2, 1.4)):
            scores = F.linear(hidden[0, mark - 1], unpacked["proj.weight"], unpacked["proj.bias"])
            scores = 0.9 * (scores[start:start + count] / 0.9).tanh()
            expected_logits.append(scores)
            expected_probs.append((scores / temperature).softmax(-1))
        output = model(
            **request, marks=torch.tensor([[2, 4, 6]]), num_options=torch.tensor([[2, 3, 2]]),
            question_type_ids=torch.tensor([[0, 1, 2]]),
        )
        torch.testing.assert_close(output.logits, torch.cat(expected_logits), rtol=4e-5, atol=1e-5)
        torch.testing.assert_close(output.probabilities, torch.cat(expected_probs), rtol=4e-5, atol=1e-5)


def test_gev_rejects_unrecognized_lora_target_pattern(tmp_path):
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    source = tmp_path / "source"
    _decision_source(source)
    _write(source / "adapter", "adapter_config.json", {"peft_type": "LORA", "r": 3, "lora_alpha": 7, "target_modules": ".*"})
    with pytest.raises(ValueError, match="Unsupported JEV LoRA target modules"):
        quantize_checkpoint(source, tmp_path / "packed", group_size=16)
