# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Issue #10878: a resumed export must follow the checkpoint decode config.

``dequantize_model(..., resume=True)`` identifies an export by source path,
shard stats, layout, target dtype and key vocabulary, but not by the
quantization settings that decode the packed tensors. Editing only
``config.json`` (or a legacy quantization sidecar) while keeping the source
shards unchanged must therefore rebuild the export rather than reuse stale
weights.
"""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVLinear
from gptqmodel.utils.model_dequant import dequantize_model
from tests.test_awq_dequant_layouts import _PREFIX as AWQ_PREFIX
from tests.test_awq_dequant_layouts import _packed_tensors
from tests.test_model_dequant_dense import _tiny_llama_checkpoint


pytestmark = [pytest.mark.cpu]


_Q_PROJ_WEIGHT = "model.layers.0.self_attn.q_proj.weight"


def _source(path, *, legacy_config):
    path.mkdir()
    _tiny_llama_checkpoint(path, bits=4, lm_head_bits=4, legacy_config=legacy_config)
    return path


def _exported(out):
    """Read every exported tensor, detached from the shard's memory map."""

    tensors = {}
    for shard in sorted(out.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as reader:
            for key in reader.keys():
                tensors[key] = reader.get_tensor(key).clone()
    return tensors


def _assert_close(left, right):
    assert set(left) == set(right)
    for name, tensor in left.items():
        torch.testing.assert_close(tensor, right[name], rtol=0.0, atol=0.0)


def _update_checkpoint_config(source, *, legacy_config, update):
    if legacy_config:
        path = source / "quantize_config.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        update(payload)
    else:
        path = source / "config.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        update(payload["quantization_config"])
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_resume_rebuilds_when_the_decode_config_changes(tmp_path):
    source = _source(tmp_path / "source", legacy_config=False)
    _update_checkpoint_config(
        source,
        legacy_config=False,
        update=lambda config: config.update(checkpoint_format="gptq"),
    )

    out = tmp_path / "out"
    dequantize_model(src=source, dst=out, dtype=torch.float32)
    stale = _exported(out)

    # Only config.json changes; the source shard bytes stay the same.
    _update_checkpoint_config(
        source,
        legacy_config=False,
        update=lambda config: config.update(checkpoint_format="gptq_v2"),
    )
    dequantize_model(src=source, dst=out, dtype=torch.float32, resume=True)
    resumed = _exported(out)

    control = tmp_path / "control"
    dequantize_model(src=source, dst=control, dtype=torch.float32)
    expected = _exported(control)

    _assert_close(resumed, expected)
    assert not torch.equal(resumed[_Q_PROJ_WEIGHT], stale[_Q_PROJ_WEIGHT])


def test_resume_rebuilds_when_the_legacy_sidecar_changes(tmp_path):
    source = _source(tmp_path / "source", legacy_config=True)
    _update_checkpoint_config(
        source,
        legacy_config=True,
        update=lambda config: config.update(checkpoint_format="gptq"),
    )

    out = tmp_path / "out"
    dequantize_model(src=source, dst=out, dtype=torch.float32)
    stale = _exported(out)

    _update_checkpoint_config(
        source,
        legacy_config=True,
        update=lambda config: config.update(checkpoint_format="gptq_v2"),
    )
    dequantize_model(src=source, dst=out, dtype=torch.float32, resume=True)
    resumed = _exported(out)

    control = tmp_path / "control"
    dequantize_model(src=source, dst=control, dtype=torch.float32)
    expected = _exported(control)

    _assert_close(resumed, expected)
    assert not torch.equal(resumed[_Q_PROJ_WEIGHT], stale[_Q_PROJ_WEIGHT])


def test_resume_rebuilds_when_dynamic_rule_order_changes(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    tensors, expected = _packed_tensors(AWQ_PREFIX, AwqGEMVLinear, 4, 128, 128, 256)
    save_file(tensors, str(source / "model.safetensors"))
    rules = {
        r"^model[.]layers[.]0[.]mlp[.]down_proj$": {"group_size": 128},
        r"^model[.]layers[.]0[.]mlp[.]": {"group_size": 256},
    }
    config_path = source / "config.json"
    config = {
        "model_type": "llama",
        "quantization_config": {
            "method": "awq",
            "format": "gemv",
            "bits": 4,
            "group_size": 256,
            "dynamic": rules,
        },
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")

    out = tmp_path / "out"
    dequantize_model(src=source, dst=out, dtype=torch.float32)
    weight_name = f"{AWQ_PREFIX}.weight"
    stale = _exported(out)
    torch.testing.assert_close(stale[weight_name], expected, rtol=0.0, atol=0.0)

    config["quantization_config"]["dynamic"] = dict(reversed(rules.items()))
    config_path.write_text(json.dumps(config), encoding="utf-8")
    dequantize_model(src=source, dst=out, dtype=torch.float32, resume=True)

    control = tmp_path / "control"
    dequantize_model(src=source, dst=control, dtype=torch.float32)
    resumed = _exported(out)
    _assert_close(resumed, _exported(control))
    assert not torch.equal(resumed[weight_name], stale[weight_name])

    # A different order for ordinary config keys still reuses the shard.
    shard = out / "model.safetensors"
    before = shard.stat().st_mtime_ns
    config["quantization_config"] = dict(reversed(config["quantization_config"].items()))
    config_path.write_text(json.dumps(config), encoding="utf-8")
    dequantize_model(src=source, dst=out, dtype=torch.float32, resume=True)
    assert shard.stat().st_mtime_ns == before


def test_resume_does_not_treat_dynamic_pairs_as_an_object(tmp_path):
    source = _source(tmp_path / "source", legacy_config=False)
    out = tmp_path / "out"
    dequantize_model(src=source, dst=out, dtype=torch.float32)

    _update_checkpoint_config(
        source,
        legacy_config=False,
        update=lambda config: config.update(dynamic=list(config["dynamic"].items())),
    )

    with pytest.raises(AttributeError, match="keys"):
        dequantize_model(src=source, dst=tmp_path / "fresh", dtype=torch.float32)
    with pytest.raises(AttributeError, match="keys"):
        dequantize_model(src=source, dst=out, dtype=torch.float32, resume=True)
