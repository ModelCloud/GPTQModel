# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPU GPTQ and plain-AWQ round trips for the MiniCPM-SALA port."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.definitions.minicpm_sala import MiniCPMSALAQModel
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig


_FIXTURE = Path(__file__).parent / "fixtures" / "cleanroom" / "minicpm_sala" / "hybrid"
_CHAT_TEMPLATE = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"


def _write_source(path: Path) -> None:
    path.mkdir(parents=True)
    shutil.copy(_FIXTURE / "config.json", path / "config.json")
    shutil.copy(_FIXTURE / "weights.safetensors", path / "model.safetensors")
    backend = Tokenizer(
        WordLevel({str(index): index for index in range(53)}, unk_token="0")
    )
    TokenizersBackend(
        tokenizer_object=backend,
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
        chat_template=_CHAT_TEMPLATE,
    ).save(path)


def _expected_packed() -> set[str]:
    return {
        f"model.layers.{layer}.{owner}"
        for layer in range(2)
        for owner in (
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.gate",
            "self_attn.out",
            "mlp.gate",
            "mlp.up",
            "mlp.down",
        )
    }


def _packed_modules(model) -> dict[str, BaseQuantLinear]:
    return {
        name: module
        for name, module in model.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }


def _snapshot_excluded(model, quantized: set[str]) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().clone()
        for name, value in model.model.state_dict().items()
        if not any(
            name == owner or name.startswith(f"{owner}.")
            for owner in quantized
        )
    }


@pytest.mark.parametrize("quantizer", ["gptq", "awq"])
def test_plain_quantization_round_trip_and_generate(tmp_path, quantizer):
    source = tmp_path / "source"
    _write_source(source)
    ids = torch.tensor(
        [[3, 4, 5, 6, 7, 8, 9, 10], [10, 9, 8, 7, 6, 5, 4, 3]]
    )
    calibration = [
        {
            "input_ids": ids[0].tolist(),
            "attention_mask": [1] * ids.shape[1],
        },
        {
            # Padded row: replay must preserve the captured 2D visibility mask.
            "input_ids": ids[1].tolist(),
            "attention_mask": [0, 0, 1, 1, 1, 0, 0, 0],
        },
    ]
    if quantizer == "gptq":
        quantize_config = GPTQConfig(
            bits=4,
            group_size=16,
            placement=PlacementConfig(device="cpu"),
            offload=OffloadConfig(enabled=False),
            fallback=None,
        )
        backend = BACKEND.TORCH
        module_type = TorchLinear
    else:
        quantize_config = AWQConfig(
            bits=4,
            group_size=16,
            placement=PlacementConfig(device="cpu"),
            offload=OffloadConfig(enabled=False),
            fallback=None,
        )
        backend = BACKEND.AWQ_TORCH
        module_type = AwqTorchLinear

    model = GPTQModel.load(
        str(source),
        quantization=quantize_config,
        dtypes=DtypeConfig(compute=torch.float16),
        backend=backend,
        attn=EagerAttn(),
    )
    assert type(model.model).__name__ == "MiniCPMSALAForCausalLM"
    assert model.model.config.model_type == "minicpm_sala"
    assert model.tokenizer.chat_template == _CHAT_TEMPLATE

    expected = _expected_packed()
    excluded = _snapshot_excluded(model, expected)
    with torch.inference_mode():
        dense_logits = model.model(input_ids=ids[:1], use_cache=False).logits.float()
    assert dense_logits.isfinite().all()

    result = model.quantize(
        CalibrationConfig(
            dataset=calibration,
            batch_size=1,
            min_length=1,
            sort=None,
        ),
        backend=backend,
    )
    records = result[quantizer]
    reported = {
        f"model.layers.{record['layer']}.{record['module']}"
        for record in records
    }
    assert reported == expected
    assert len(records) == len(expected)

    packed = _packed_modules(model)
    assert set(packed) == expected
    assert {type(module) for module in packed.values()} == {module_type}
    for name, module in packed.items():
        assert module.qweight.numel() > 0, name
        assert module.qzeros.numel() > 0, name
        assert module.scales.numel() > 0, name
        assert torch.isfinite(module.scales).all(), name

    state = model.model.state_dict()
    for name, expected_value in excluded.items():
        assert name in state, name
        torch.testing.assert_close(state[name], expected_value, rtol=0, atol=0)
    for owner in expected:
        assert f"{owner}.qweight" in state
        assert f"{owner}.weight" not in state

    for layer in model.model.model.layers:
        assert model.awq_fold_declarations(layer) == []
        assert MiniCPMSALAQModel.awq_fold_declarations(model, layer) == []

    with torch.inference_mode():
        quantized_logits = model.model(
            input_ids=ids[:1], use_cache=False
        ).logits.float()
    assert quantized_logits.isfinite().all()
    relative_error = (
        (quantized_logits - dense_logits).norm() / dense_logits.norm().clamp_min(1e-6)
    )
    assert torch.isfinite(relative_error)

    saved_state = {
        name: value.detach().clone() for name, value in state.items()
    }
    destination = tmp_path / f"{quantizer}-quantized"
    model.save(str(destination))
    assert (destination / "model.safetensors").is_file()
    assert (destination / "chat_template.jinja").is_file()
    assert not list(destination.rglob("*.py"))
    assert not list(destination.glob("*.bin"))
    assert not list(destination.glob("*.pt"))

    reloaded = GPTQModel.load(
        str(destination),
        backend=backend,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    assert set(_packed_modules(reloaded)) == expected
    assert {type(module) for module in _packed_modules(reloaded).values()} == {
        module_type
    }
    reloaded_state = reloaded.model.state_dict()
    assert set(reloaded_state) == set(saved_state)
    for name, expected_value in saved_state.items():
        torch.testing.assert_close(
            reloaded_state[name], expected_value, rtol=0, atol=0
        )
    assert reloaded.tokenizer.chat_template == _CHAT_TEMPLATE

    with torch.inference_mode():
        reloaded_logits = reloaded.model(
            input_ids=ids[:1], use_cache=False
        ).logits
        torch.testing.assert_close(reloaded_logits, quantized_logits, rtol=0, atol=0)
        cached = reloaded.model.generate(
            ids[:1],
            max_new_tokens=3,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
        )
        uncached = reloaded.model.generate(
            ids[:1],
            max_new_tokens=3,
            do_sample=False,
            use_cache=False,
            eos_token_id=None,
        )
    assert cached.shape == (1, ids.shape[1] + 3)
    assert torch.equal(cached, uncached)
