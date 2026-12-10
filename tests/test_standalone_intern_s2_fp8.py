# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Convert released Intern-S2 FP8 expert layouts through the block reader."""

import json

import pytest
import torch
from datashoal import SafeTensors

from tests.test_standalone_llama import _worker


_BLOCK = 8
_PREFIX = "model.language_model.layers."


def _source_states(config, fused):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    payload = config | {
        "quantization_config": {"quant_method": "gptq", "checkpoint_format": "gptq_v2", "bits": 4, "group_size": 32},
    }
    with torch.device("meta"):
        model = decoder_class(payload)(payload)
    shapes, projections = _source_shapes(model)
    generator = torch.Generator().manual_seed(7504)
    dense = {name: torch.rand(shape, dtype=torch.bfloat16, generator=generator) * 0.08 for name, shape in shapes.items()}
    fp8 = dense.copy()
    for name in sorted(projections):
        rows, width = shapes[name]
        scales = torch.rand(rows // _BLOCK, width // _BLOCK, generator=generator).mul_(0.01).add_(0.001)
        codes = torch.randint(-8, 9, (rows, width), generator=generator).to(torch.float8_e4m3fn)
        dense[name] = (codes.float() * scales.repeat_interleave(_BLOCK, 0).repeat_interleave(_BLOCK, 1)).bfloat16()
        fp8[name] = codes
        fp8[f"{name}_scale_inv"] = scales
    if fused:
        text = config["text_config"]
        for index in range(text["num_hidden_layers"]):
            prefix = f"{_PREFIX}{index}.mlp.experts."
            for physical, parts in (("gate_up_proj", ("gate", "up")), ("down_proj", ("down",))):
                for suffix in ("", "_scale_inv"):
                    experts = []
                    for expert in range(text["num_experts"]):
                        values = [fp8.pop(f"{prefix}{expert}.{part}_proj.weight{suffix}") for part in parts]
                        experts.append(torch.cat(values if suffix else [value.view(torch.uint8) for value in values]))
                    bank = torch.stack(experts)
                    fp8[prefix + physical + suffix] = bank if suffix else bank.view(torch.float8_e4m3fn)
    auxiliary = {
        "mtp.fc.weight": torch.arange(8).to(torch.float8_e4m3fn),
        "mtp.fc.weight_scale_inv": torch.tensor([0.5], dtype=torch.float32),
        "model.time_series.encoder.layer_norm.weight": torch.ones(8, dtype=torch.bfloat16),
    }
    dense.update(auxiliary)
    fp8.update(auxiliary)
    return dense, fp8


@pytest.mark.parametrize(("fused", "mode"), [(True, "convert"), (False, "calibrate_gptq_v2")])
def test_intern_s2_fp8_conversion_matches_independent_dequantization(tmp_path, fused, mode):
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_intern_s2_preview_local_port import tiny_config

    config = tiny_config(moe_intermediate_size=32, shared_expert_intermediate_size=32).to_dict()
    dense, fp8 = _source_states(config, fused)
    fmt = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [_BLOCK, _BLOCK]}
    for label, tensors, metadata in (("dense", dense, config), ("fp8", fp8, config | {"quantization_config": fmt})):
        source = tmp_path / label
        source.mkdir()
        (source / "config.json").write_text(json.dumps(metadata))
        SafeTensors.save(source / "model.safetensors", tensors)
        _worker(mode, source, "cpu", tmp_path / f"{label}-packed")
    expected = dict(checkpoint_tensors(tmp_path / "dense-packed"))
    actual = dict(checkpoint_tensors(tmp_path / "fp8-packed"))
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        assert value.dtype == expected[name].dtype
        assert torch.equal(value.view(torch.uint8), expected[name].view(torch.uint8)), name


@pytest.mark.parametrize(("inner", "scale_shape", "error"), [
    (16, None, "invalid fused FP8 expert scales"),
    (16, (3, 2, 1), "invalid fused FP8 expert scales"),
    (12, (3, 3, 1), "expert projection slices must align with FP8 blocks"),
])
def test_fused_fp8_experts_require_aligned_scale_bank(tmp_path, inner, scale_shape, error):
    from gptqmodel_torch.checkpoint import _checkpoint_index
    from gptqmodel_torch.mixtral import normalize_expert_index

    bank = f"{_PREFIX}0.mlp.experts.gate_up_proj"
    tensors = {bank: torch.zeros(3, 2 * inner, 8).to(torch.float8_e4m3fn)}
    if scale_shape is not None:
        tensors[bank + "_scale_inv"] = torch.ones(scale_shape, dtype=torch.float32)
    SafeTensors.save(tmp_path / "model.safetensors", tensors)
    index = _checkpoint_index(tmp_path, model_type="intern_s2_preview")
    with pytest.raises(ValueError, match=error):
        normalize_expert_index(index, 3, 8, inner, "Intern-S2", layers=_PREFIX.rstrip("."), fp8_block=(_BLOCK, _BLOCK))
