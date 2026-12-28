# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone registry, checkpoint mapping and forward checks for IQuest-Q1."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel_torch.calibration import calibration_plan
from gptqmodel_torch.checkpoint import _checkpoint_index
from gptqmodel_torch.checkpoint_inspection import resolve_config
from gptqmodel_torch.llama import decoder_class


ROOT = Path(__file__).parent / "fixtures" / "cleanroom" / "iquest_q1"


def _workspace(name: str) -> Path:
    root = Path(__file__).resolve().parents[1] / ".pytest-artifacts"
    root.mkdir(exist_ok=True)
    path = root / f"iquest_q1_{name}_{torch.initial_seed()}"
    if path.exists():
        shutil.rmtree(path)
    path.mkdir()
    return path


def _copy_checkpoint(directory: Path) -> Path:
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        shutil.copyfile(ROOT / name, directory / name)
    shutil.copyfile(ROOT / "weights.safetensors", directory / "model.safetensors")
    return directory


@pytest.fixture(scope="module")
def checkpoint():
    workspace = _workspace("standalone")
    try:
        yield _copy_checkpoint(workspace)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


@pytest.fixture(scope="module")
def standalone(checkpoint):
    from gptqmodel_torch.iquest_q1 import StandaloneIQuestQ1

    config = json.loads((ROOT / "config.json").read_text())
    model = StandaloneIQuestQ1(config).to(torch.bfloat16)
    index = _checkpoint_index(checkpoint, model_type="iquest_q1")
    normalized = model.normalize_checkpoint_index(index)
    expected = model.state_dict()
    assert set(normalized.refs) == set(expected), (
        sorted(set(expected) - set(normalized.refs)),
        sorted(set(normalized.refs) - set(expected)),
    )
    for key, slot in expected.items():
        ref = normalized.refs[key]
        assert tuple(ref.shape) == tuple(slot.shape), key
        with torch.no_grad():
            slot.copy_(ref.load())
    return model.eval()


@pytest.fixture(scope="module")
def port(checkpoint):
    model = MODEL_MAP["iquest_q1"].loader.load(
        checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    return model.eval()


def test_standalone_and_port_registries():
    from gptqmodel.models.ports.iquest_q1 import IQuestQ1Config

    assert MODEL_MAP["iquest_q1"].loader.config_class.endswith("IQuestQ1Config")
    assert MODEL_MAP["iquest_q1"].loader.tokenizer_class.endswith(
        "IQuestQ1Tokenizer"
    )
    assert decoder_class({"model_type": "iquest_q1"}).__name__ == "StandaloneIQuestQ1"
    assert calibration_plan("iquest_q1") is not None
    resolved = resolve_config(
        json.loads((ROOT / "config.json").read_text()) | {"model_type": "iquest_q1"}
    )
    assert resolved.config_class.endswith("IQuestQ1Config")
    assert resolved.model_type == "iquest_q1"
    assert IQuestQ1Config.model_type == "iquest_q1"


def test_standalone_checkpoint_mapping(standalone, checkpoint):
    index = _checkpoint_index(checkpoint, model_type="iquest_q1")
    normalized = standalone.normalize_checkpoint_index(index)
    assert "model.token_embedding.weight" in normalized.refs
    assert "model.layers.0.mlp.gate.weight" in normalized.refs
    assert "model.layers.0.self_attn.sink_key" in normalized.refs
    assert "model.layers.1.mlp.experts.0.gate.weight" in normalized.refs
    assert "model.layers.1.mlp.experts.0.up.weight" in normalized.refs
    assert "model.layers.1.mlp.experts.0.down.weight" in normalized.refs
    assert not any(key.endswith(("experts.fc", "experts.proj")) for key in normalized.refs)
    assert tuple(normalized.refs["model.layers.1.mlp.experts.0.gate.weight"].shape) == (128, 256)
    assert tuple(normalized.refs["model.layers.1.mlp.experts.0.up.weight"].shape) == (128, 256)
    assert tuple(normalized.refs["model.layers.1.mlp.experts.0.down.weight"].shape) == (256, 128)

    export = standalone.checkpoint_export_key
    assert export("model.token_embedding.weight") == "model.embed_tokens.weight"
    assert export("model.layers.0.input_layernorm.weight") == "model.layers.0.attention_norm.weight"
    assert export("model.layers.0.post_attention_layernorm.weight") == "model.layers.0.feed_forward_norm.weight"
    assert export("model.layers.0.self_attn.q.weight") == "model.layers.0.self_attn.q_proj.weight"
    assert export("model.layers.0.self_attn.k.weight") == "model.layers.0.self_attn.k_proj.weight"
    assert export("model.layers.0.self_attn.v.weight") == "model.layers.0.self_attn.v_proj.weight"
    assert export("model.layers.0.self_attn.out.weight") == "model.layers.0.self_attn.o_proj.weight"


def test_standalone_forward_matches_port(standalone, port):
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    positions = torch.arange(5)[None]
    mask = torch.ones(1, 5, dtype=torch.long)
    with torch.inference_mode():
        actual = standalone(
            input_ids=ids, position_ids=positions, attention_mask=mask, use_cache=False
        ).logits
        expected = port(
            input_ids=ids, position_ids=positions, attention_mask=mask, use_cache=False
        ).logits
    assert actual.dtype == torch.float32
    assert actual.argmax(-1).tolist() == expected.argmax(-1).tolist()
    torch.testing.assert_close(actual, expected, atol=0.0625, rtol=0.02)


def test_standalone_cache_and_fully_masked_rows(standalone):
    prefix = torch.tensor([[3, 4, 5, 6]])
    next_id = torch.tensor([[7]])
    with torch.inference_mode():
        uncached = standalone(
            input_ids=torch.tensor([[3, 4, 5, 6, 7]]), position_ids=torch.arange(5)[None]
        ).logits
        cache = standalone(
            input_ids=prefix,
            position_ids=torch.arange(4)[None],
            use_cache=True,
        ).cache
        assert cache.get_seq_length() == 4
        cached = standalone(
            input_ids=next_id,
            position_ids=torch.tensor([[4]]),
            use_cache=True,
            cache=cache,
        ).logits
        assert cache.get_seq_length() == 5
        cache.crop(-1)
        assert cache.get_seq_length() == 4
        cache.batch_repeat_interleave(2)
        assert cache.get_seq_length() == 4
        cache.batch_select_indices(torch.tensor([0]))
        cache.reset()
        assert cache.get_seq_length() == 0
        masked = standalone(
            input_ids=torch.tensor([[3, 4]]),
            attention_mask=torch.zeros(1, 2, dtype=torch.long),
            use_cache=False,
        ).logits
    torch.testing.assert_close(cached[:, -1], uncached[:, -1], atol=0.03125, rtol=0.02)
    assert torch.isfinite(masked).all()


def test_standalone_config_rejects_invalid_values():
    from gptqmodel_torch.iquest_q1 import iquest_q1_config

    base = json.loads((ROOT / "config.json").read_text())
    for patch in (
        {"use_hybrid_layers": "yes"},
        {"attn_out_scale": 0.0},
        {"ffn_out_scale": float("nan")},
        {"use_over_encoding": "yes"},
        {"num_hybrid_layers_block": -1},
        {"first_layers_types": ["full_attention", "full_attention"]},
    ):
        with pytest.raises((ValueError, NotImplementedError)):
            iquest_q1_config({**base, **patch})


def test_invalid_mask_preserves_cache(port, standalone):
    ids = torch.tensor([[3, 4]])
    for model in (port, standalone):
        with torch.inference_mode():
            cache = model(input_ids=ids, use_cache=True).cache
            with pytest.raises(ValueError, match="attention_mask"):
                model(
                    input_ids=ids, attention_mask=torch.ones(1, 3, 2, 4),
                    cache=cache, use_cache=True,
                )
            assert cache.get_seq_length() == 2
            expected = model(input_ids=ids.repeat(1, 2), use_cache=False).logits[:, -2:]
            actual = model(input_ids=ids, cache=cache, use_cache=True).logits
        torch.testing.assert_close(actual, expected, atol=0.03125, rtol=0.02)


def test_dense_export_hooks_restore_released_names_and_expert_banks():
    from gptqmodel.models.definitions.iquest_q1 import IQuestQ1QModel

    export = IQuestQ1QModel.dense_export_key
    assert export("model.token_embedding.weight") == "model.embed_tokens.weight"
    assert (
        export("model.layers.0.input_layernorm.weight")
        == "model.layers.0.attention_norm.weight"
    )
    assert (
        export("model.layers.0.post_attention_layernorm.weight")
        == "model.layers.0.feed_forward_norm.weight"
    )
    assert export("model.layers.0.self_attn.q.weight") == "model.layers.0.self_attn.q_proj.weight"
    assert export("model.layers.0.self_attn.out.weight") == "model.layers.0.self_attn.o_proj.weight"
    assert export("model.layers.0.self_attn.sink_key") == "model.layers.0.self_attn.sink_k"
    assert export("model.layers.0.mlp.gate.weight") == "model.layers.0.mlp.gate_proj.weight"
    assert export("model.layers.1.mlp.router.weight") == "model.layers.1.mlp.router.weight"
    assert (
        export("model.layers.1.mlp.experts.0.gate.weight")
        == "model.layers.1.mlp.experts.0.gate.weight"
    )

    source_keys = {
        f"model.layers.1.mlp.experts.{index}.{name}.weight"
        for index in range(16)
        for name in ("gate", "up", "down")
    }
    fusions = IQuestQ1QModel.dense_export_fusions({"num_experts": 16}, source_keys)
    by_target = {fusion.target: fusion for fusion in fusions}
    assert set(by_target) == {
        "model.layers.1.mlp.experts.fc",
        "model.layers.1.mlp.experts.proj",
    }
    fc = by_target["model.layers.1.mlp.experts.fc"]
    assert len(fc.source_groups) == 16
    assert fc.source_groups[0] == (
        "model.layers.1.mlp.experts.0.gate.weight",
        "model.layers.1.mlp.experts.0.up.weight",
    )
    assert by_target["model.layers.1.mlp.experts.proj"].source_groups[0] == (
        "model.layers.1.mlp.experts.0.down.weight",
    )


def test_port_save_round_trip_released_keys(port):
    from safetensors.torch import load_file

    workspace = _workspace("save")
    try:
        destination = workspace / "saved"
        port.save(destination)
        shards = sorted(destination.glob("*.safetensors"))
        assert shards
        saved = {}
        for shard in shards:
            saved.update(load_file(shard))
        expected = load_file(ROOT / "weights.safetensors")
        assert set(saved) == set(expected)
        for key, target in expected.items():
            actual = saved[key]
            assert tuple(actual.shape) == tuple(target.shape), key
            assert actual.dtype == target.dtype, key
            torch.testing.assert_close(actual, target, atol=0.0, rtol=0.0, msg=key)
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
