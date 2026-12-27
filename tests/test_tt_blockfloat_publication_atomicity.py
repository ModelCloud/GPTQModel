# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A failed TT block-float save must leave the previous publication intact."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.utils import model as model_utils
from gptqmodel.utils.tt_blockfloat_quant import (
    BLOCKFLOAT_BLOCK,
    BLOCKFLOAT_SAVE_FORMAT_VERSION,
    save_blockfloat_model,
)
from tests.test_tt_blockfloat_reload_bias_5650 import _packed_attention


def _model(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model, _ = _packed_attention()
    return model


def _files(directory):
    return {
        path.relative_to(directory): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("layer_prefixes", [None, ["model.layers"]])
def test_interrupted_blockfloat_save_preserves_previous_generation(
    tmp_path, monkeypatch, layer_prefixes
):
    output = tmp_path / "checkpoint"
    save_blockfloat_model(
        _model(0), str(output), max_shard_bytes=512, layer_prefixes=layer_prefixes,
    )
    previous = _files(output)

    real_write = model_utils._write_shard_file
    attempted = []

    def fail_second(path, *args, **kwargs):
        attempted.append(path)
        if len(attempted) == 2:
            raise OSError("injected second shard failure")
        return real_write(path, *args, **kwargs)

    monkeypatch.setattr(model_utils, "_write_shard_file", fail_second)
    with pytest.raises(OSError, match="injected second shard failure"):
        save_blockfloat_model(
            _model(1), str(output), max_shard_bytes=512, layer_prefixes=layer_prefixes,
        )

    assert len(attempted) == 2
    assert _files(output) == previous


def test_payload_metadata_cannot_be_overridden_by_the_caller(tmp_path):
    from gptqmodel.weight_loader import safe_open

    output = tmp_path / "checkpoint"
    save_blockfloat_model(
        _model(0),
        str(output),
        safetensors_metadata={
            "format": "not-safetensors",
            "bits": "8",
            "block": "32",
            "version": "99",
        },
    )

    with safe_open(output / "model.safetensors", framework="pt") as archive:
        metadata = dict(archive.metadata() or {})

    assert metadata["format"] == "pt"
    assert metadata["bits"] == "4"
    assert metadata["block"] == str(BLOCKFLOAT_BLOCK)
    assert metadata["version"] == str(BLOCKFLOAT_SAVE_FORMAT_VERSION)
