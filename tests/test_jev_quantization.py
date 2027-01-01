# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import save_file
from test_jev_local_port import config
from test_llama_local_port import save_tokenizer

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.definitions.jev import JevQModel
from gptqmodel.models.ports.jev import JevConfig, JevForDecision
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import GPTQConfig


@pytest.mark.parametrize("backbone", ["llama", "qwen2", "qwen3_5_text"])
def test_public_quantize_judge_and_reload(tmp_path, backbone):
    source = tmp_path / "source"
    payload = config()
    payload["text_config"]["model_type"] = backbone
    if backbone == "qwen3_5_text":
        payload["text_config"].update(
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            head_dim=8,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_conv_kernel_dim=3,
        )
    judge = JevForDecision(JevConfig(**payload)).eval()
    if backbone == "qwen2":
        judge.model.config.save(source)
        save_file(
            {f"model.{key}": value.contiguous() for key, value in judge.model.state_dict().items()},
            source / "model.safetensors",
        )
        save_file({"weight": judge.proj.weight.detach()}, source / "readout.safetensors")
        labels = [f"code{idx}" for idx in range(24)]
        (source / "decision_config.json").write_text(
            json.dumps({"codes": labels, "temperature": 1.4, "attention_mode": "causal"})
        )
    elif backbone == "qwen3_5_text":
        judge.model.config.save(source)
        save_file(
            {f"model.{key}": value.contiguous() for key, value in judge.model.state_dict().items()},
            source / "model.safetensors",
        )
        save_file(
            {key: value.detach() for key, value in judge.state_dict().items() if key.startswith("proj.")},
            source / "head.safetensors",
        )
        verbalizers = ["false", "true", *[f"code{idx}" for idx in range(2, 24)]]
        (source / "judge_config.json").write_text(
            json.dumps(
                {
                    "hidden_size": 16,
                    "softcap": 0.6,
                    "slots": {
                        "num_slots": 24,
                        "verbalizers": verbalizers,
                        "ranges": {"noul": [0, 2], "score": [2, 8], "choice": [8, 24]},
                    },
                }
            )
        )
        (source / "calibration.json").write_text(json.dumps({"per_kind": {"score": 1.7}}))
    else:
        judge.save(source)
    save_tokenizer(source)
    quant = GPTQConfig(
        bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload'))
    )
    loaded = GPTQModel.load(
        str(source), quantization=quant, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    )
    assert isinstance(loaded, JevQModel)
    ids = torch.tensor([[3, 5, 7, 9, 5, 7, 5, 3]])
    row = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "marks": torch.tensor([[3, 8]]),
        "question_type_ids": torch.tensor([[0, 1]]),
        "num_options": torch.tensor([[2, 3]]),
    }
    loaded.quantize(CalibrationConfig(dataset=[row, row], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    actual = {n for n, m in loaded.model.named_modules() if isinstance(m, BaseQuantLinear)}
    expected = {
        n
        for n, m in judge.named_modules()
        if ".layers." in n and isinstance(m, torch.nn.Linear) and not n.endswith(("in_proj_a", "in_proj_b"))
    }
    assert actual == expected
    with torch.inference_mode():
        first = loaded.model(**row).logits
    out = tmp_path / "packed"
    loaded.save(str(out))
    restored = GPTQModel.load(
        str(out), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.TORCH, attn=EagerAttn()
    )
    with torch.inference_mode():
        second = restored.model(**row).logits
    if backbone == "qwen2":
        torch.testing.assert_close(restored.model.proj.weight, judge.proj.weight.half(), atol=0, rtol=0)
        assert restored.model.decision_config.temperature["choice"] == 1.4
        assert restored.model.decision_config.labels["choice"] == labels
    if backbone == "qwen3_5_text":
        torch.testing.assert_close(restored.model.proj.bias, judge.proj.bias.half(), atol=0, rtol=0)
        assert restored.model.decision_config.temperature["score"] == 1.7
        assert restored.model.decision_config.labels["choice"] == verbalizers[8:]
    assert torch.isfinite(second).all() and second.shape == (5,)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
