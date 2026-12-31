# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A TT checkpoint reads its indexed payload once and installs its packed state."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel import BACKEND, GPTQModel, PlacementConfig, ShardConfig
from gptqmodel.utils import tt_blockfloat_quant
from gptqmodel.utils.tt_blockfloat_quant import save_blockfloat_model
from gptqmodel.weight_loader import safe_open
from tests.test_tt_blockfloat_reload_bias_5650 import _packed_attn
from tests.tiny_remote_models import build_wordlevel_tokenizer


RELEASED_QUERY = "model.layers.0.self_attn.q_proj"
NATIVE_QUERY = "model.layers.0.self_attn.q"


def _save_fixture(path):
    source, activation = _packed_attn()
    save_blockfloat_model(source, str(path), tokenizer=build_wordlevel_tokenizer(32), shard=ShardConfig(layout="flat", max_shard_size=512))
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    return activation, index


def _assert_reload_output(model, activation):
    with torch.inference_mode():
        output = model.model.get_submodule(NATIVE_QUERY)(activation)
    assert output.dtype == torch.bfloat16
    assert torch.equal(output, torch.full_like(output, -1.0))


def test_load_uses_only_index_selected_payloads(tmp_path, monkeypatch):
    path = tmp_path / "source"
    activation, index = _save_fixture(path)
    extra_name = "archival_auxiliary"
    shard = path / index[f"{RELEASED_QUERY}.codes"]
    tensors = load_file(shard)
    tensors[extra_name] = torch.ones(2**20, dtype=torch.float32)
    save_file(tensors, shard, metadata={"format": "pt"})
    payloads = []
    with safe_open(shard) as archive:
        reader_type = type(archive)
    read_tensor = reader_type.get_tensor

    def observe_payload(self, name, *args, **kwargs):
        value = read_tensor(self, name, *args, **kwargs)
        payloads.append((name, value.nbytes))
        return value

    monkeypatch.setattr(reader_type, "get_tensor", observe_payload)
    model = GPTQModel.load(str(path), backend=BACKEND.TT_BLOCKFLOAT, placement=PlacementConfig(device="cpu"))
    _assert_reload_output(model, activation)
    assert f"{RELEASED_QUERY}.codes" in dict(payloads)
    assert extra_name not in dict(payloads)


@pytest.mark.parametrize("legacy_codes", [False, True], ids=["exact-dtype", "legacy-dtype"])
def test_packed_state_uses_compatible_checkpoint_storage(tmp_path, monkeypatch, legacy_codes):
    path = tmp_path / "source"
    activation, index = _save_fixture(path)
    if legacy_codes:
        key = f"{RELEASED_QUERY}.codes"
        shard = path / index[key]
        payload = load_file(shard)
        payload[key] = payload[key].to(torch.int16)
        save_file(payload, shard, metadata={"format": "pt"})

    original_state = {}
    translate = tt_blockfloat_quant._translate_blockfloat_checkpoint

    def observe_state(*args, **kwargs):
        state, widths = translate(*args, **kwargs)
        original_state.update(state)
        return state, widths

    monkeypatch.setattr(tt_blockfloat_quant, "_translate_blockfloat_checkpoint", observe_state)
    model = GPTQModel.load(str(path), backend=BACKEND.TT_BLOCKFLOAT, placement=PlacementConfig(device="cpu"))
    _assert_reload_output(model, activation)

    query = model.model.get_submodule(NATIVE_QUERY)
    for name in ("codes", "exponents", "code_shape"):
        stored = original_state[f"{NATIVE_QUERY}.{name}"]
        loaded = query.get_buffer(name)
        if legacy_codes and name == "codes":
            assert loaded.dtype == torch.uint8 and stored.dtype == torch.int16
            assert loaded.data_ptr() != stored.data_ptr()
        else:
            assert loaded.dtype == stored.dtype
            assert loaded.data_ptr() == stored.data_ptr()
        assert torch.equal(loaded, stored)

    resaved = tmp_path / "resaved"
    model.save(str(resaved))
    archive = load_file(resaved / "model.safetensors")
    for name in ("codes", "exponents", "code_shape"):
        key = f"{NATIVE_QUERY}.{name}"
        assert torch.equal(archive[key], original_state[key])
