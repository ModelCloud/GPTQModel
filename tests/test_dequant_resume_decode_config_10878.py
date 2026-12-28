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

from gptqmodel.utils.model_dequant import dequantize_model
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
    source = _source(tmp_path / "source", legacy_config=False)
    _update_checkpoint_config(
        source,
        legacy_config=False,
        update=lambda config: config.update(
            dynamic={
                "model.layers.0.self.*": {"group_size": 32},
                "model.layers.0.*": {"group_size": 16},
            }
        ),
    )

    out = tmp_path / "out"
    dequantize_model(src=source, dst=out, dtype=torch.float32)
    shard = out / "model.safetensors"
    before = (shard.stat().st_mtime_ns, shard.stat().st_size)

    # Same rules, different first-match order; the first matching rule wins.
    _update_checkpoint_config(
        source,
        legacy_config=False,
        update=lambda config: config.update(
            dynamic={
                "model.layers.0.*": {"group_size": 16},
                "model.layers.0.self.*": {"group_size": 32},
            }
        ),
    )
    dequantize_model(src=source, dst=out, dtype=torch.float32, resume=True)
    after = (shard.stat().st_mtime_ns, shard.stat().st_size)

    assert after[0] != before[0], "resume reused a shard from a different dynamic rule order"

    control = tmp_path / "control"
    dequantize_model(src=source, dst=control, dtype=torch.float32)
    _assert_close(_exported(out), _exported(control))

    # The unchanged control still resumes without rewriting the shard.
    stable_before = after
    dequantize_model(src=source, dst=out, dtype=torch.float32, resume=True)
    stable_after = (shard.stat().st_mtime_ns, shard.stat().st_size)
    assert stable_after == stable_before
