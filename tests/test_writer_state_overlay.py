# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from gptqmodel import OffloadConfig, SaveConfig, ShardConfig, reshard
from gptqmodel.models import writer
from gptqmodel.utils import model as model_utils
from gptqmodel.utils.load_policy import PlacementConfig


class _FakeEXL3(torch.nn.Module):
    QUANT_TYPE = "exl3"


def test_exl3_publication_guard_rejects_native_recovery_target():
    owner = SimpleNamespace(
        model=torch.nn.Module(),
        quant_log=[
            {"exl3_module": "experts.0.gate_proj"}
        ],
    )
    owner.model.experts = torch.nn.ModuleList([torch.nn.Module()])
    owner.model.experts[0].gate_proj = torch.nn.Linear(2, 2, device="meta")

    with pytest.raises(RuntimeError, match="publication tree is missing"):
        writer._validate_exllamav3_publication_modules(owner)


def test_exl3_publication_guard_accepts_packed_recovery_target():
    owner = SimpleNamespace(
        model=torch.nn.Module(),
        quant_log=[
            {"exl3_module": "experts.0.gate_proj"}
        ],
    )
    owner.model.experts = torch.nn.ModuleList([torch.nn.Module()])
    owner.model.experts[0].gate_proj = _FakeEXL3()

    assert writer._validate_exllamav3_publication_modules(owner) == 1


def test_exl3_checkpoint_passthrough_preserves_native_source_identity(tmp_path):
    snapshot = tmp_path / "snapshot"
    blobs = tmp_path / "blobs"
    snapshot.mkdir()
    blobs.mkdir()
    blob_path = blobs / "payload"
    source_path = snapshot / "source.safetensors"
    native = torch.tensor([1.25, -2.5], dtype=torch.float32)
    source_weight = "expert.weight"
    save_file(
        {
            source_weight: torch.ones((2, 2), dtype=torch.bfloat16),
            "expert.weight_scale_inv": torch.ones((1, 1), dtype=torch.float32),
            "original.hc_attn_base": native,
        },
        blob_path,
    )
    source_path.symlink_to(blob_path)

    model = torch.nn.Module()
    model.expert = _FakeEXL3()
    model.expert.register_buffer("trellis", torch.ones((1,), dtype=torch.int16))
    model.expert.register_buffer("suh", torch.ones((1,), dtype=torch.float16))
    model.expert.register_buffer("svh", torch.ones((1,), dtype=torch.float16))
    model.expert.register_buffer("mcg", torch.ones((), dtype=torch.int32))
    # This runtime-only spelling must never leak into the published checkpoint.
    model.runtime_alias = torch.nn.Parameter(torch.zeros((2,), dtype=torch.float32))
    # The native passthrough only republishes source tensors the loaded model
    # owns (#5029), so the fixture must own `original.hc_attn_base` like a real
    # decoder layer does.
    model.original = torch.nn.Module()
    model.original.register_buffer("hc_attn_base", native.clone())
    owner = SimpleNamespace(
        model=model,
        checkpoint_source=SimpleNamespace(
            root=str(snapshot),
            weight_map={
                source_weight: source_path.name,
                "expert.weight_scale_inv": source_path.name,
                "original.hc_attn_base": source_path.name,
            },
        ),
    )
    storage = {
        "expert": {
            "stored_tensors": {
                f"expert.{suffix}": {}
                for suffix in ("trellis", "suh", "svh", "mcg")
            }
        }
    }

    plan = writer._exllamav3_checkpoint_passthrough_plan(owner, storage)
    assert plan["replaced_source_names"] == frozenset(
        {source_weight, "expert.weight_scale_inv"}
    )
    state = writer._build_exllamav3_checkpoint_passthrough_state_dict(owner, plan)

    assert set(state) == {
        "expert.trellis",
        "expert.suh",
        "expert.svh",
        "expert.mcg",
        "original.hc_attn_base",
    }
    assert "runtime_alias" not in state
    writer.streaming_state_dict_to_shards(
        state,
        dst=str(snapshot),
        stem="published",
        meta={"format": "pt"},
        limit=None,
    )
    with safe_open(
        snapshot / "published.safetensors", framework="pt", device="cpu"
    ) as checkpoint:
        assert set(checkpoint.keys()) == {
            "expert.trellis",
            "expert.suh",
            "expert.svh",
            "expert.mcg",
            "original.hc_attn_base",
        }
        assert torch.equal(checkpoint.get_tensor("original.hc_attn_base"), native)


def test_exl3_checkpoint_passthrough_accepts_reshard_per_layer_shards(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    native_norm = torch.tensor([1.25, -2.5], dtype=torch.float32)
    save_file(
        {
            "model.layers.0.proj.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            "model.layers.0.norm.weight": native_norm,
            "model.embed_tokens.weight": torch.ones((4, 2), dtype=torch.float32),
        },
        source / "model.safetensors",
    )
    resharded = tmp_path / "resharded"
    reshard(source, resharded, shard=ShardConfig(layer_prefixes=["model.layers"]))
    weight_map = json.loads(
        (resharded / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]
    # The public reshard() per-layer layout nests shards in subdirectories.
    assert weight_map["model.layers.0.norm.weight"] == (
        "model.layers.0/layer.safetensors"
    )

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    model.model.layers[0].proj = _FakeEXL3()
    model.model.layers[0].proj.register_buffer(
        "trellis", torch.ones((1,), dtype=torch.int16)
    )
    # The passthrough only republishes source tensors the loaded model owns
    # (#5029); give the fixture the modules those native tensors belong to.
    model.model.layers[0].norm = torch.nn.LayerNorm(2)
    model.model.embed_tokens = torch.nn.Embedding(4, 2)
    owner = SimpleNamespace(
        model=model,
        checkpoint_source=SimpleNamespace(
            root=str(resharded),
            weight_map=weight_map,
        ),
    )
    storage = {
        "model.layers.0.proj": {
            "stored_tensors": {"model.layers.0.proj.trellis": {}},
        }
    }

    plan = writer._exllamav3_checkpoint_passthrough_plan(owner, storage)
    assert plan is not None
    state = writer._build_exllamav3_checkpoint_passthrough_state_dict(owner, plan)
    assert set(state) == {
        "model.layers.0.proj.trellis",
        "model.layers.0.norm.weight",
        "model.embed_tokens.weight",
    }

    published = tmp_path / "published"
    published.mkdir()
    writer.streaming_state_dict_to_shards(
        state,
        dst=str(published),
        stem="published",
        meta={"format": "pt"},
        limit=None,
    )
    with safe_open(
        published / "published.safetensors", framework="pt", device="cpu"
    ) as checkpoint:
        assert set(checkpoint.keys()) == {
            "model.layers.0.proj.trellis",
            "model.layers.0.norm.weight",
            "model.embed_tokens.weight",
        }
        assert torch.equal(
            checkpoint.get_tensor("model.layers.0.norm.weight"), native_norm
        )
        assert torch.equal(
            checkpoint.get_tensor("model.embed_tokens.weight"),
            torch.ones((4, 2), dtype=torch.float32),
        )


@pytest.mark.parametrize(
    "shard_name",
    [
        "/absolute/layer.safetensors",
        "../escape/layer.safetensors",
        "nested/../escape.safetensors",
        "./layer.safetensors",
        "nested//layer.safetensors",
        "nested\\layer.safetensors",
    ],
)
def test_exl3_checkpoint_passthrough_rejects_unsafe_shard_paths(
    tmp_path, shard_name
):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    save_file(
        {
            "expert.weight": torch.ones((2, 2)),
            "native.norm.weight": torch.ones((2,)),
        },
        snapshot / "source.safetensors",
    )
    model = torch.nn.Module()
    model.expert = _FakeEXL3()
    model.expert.register_buffer("trellis", torch.ones((1,), dtype=torch.int16))
    model.native = torch.nn.Module()
    model.native.norm = torch.nn.LayerNorm(2)
    owner = SimpleNamespace(
        model=model,
        checkpoint_source=SimpleNamespace(
            root=str(snapshot),
            weight_map={
                "expert.weight": shard_name,
                "native.norm.weight": shard_name,
            },
        ),
    )
    storage = {"expert": {"stored_tensors": {"expert.trellis": {}}}}

    plan = writer._exllamav3_checkpoint_passthrough_plan(owner, storage)
    assert plan is not None
    with pytest.raises(RuntimeError, match="Checkpoint shard name is unsafe"):
        writer._build_exllamav3_checkpoint_passthrough_state_dict(owner, plan)


def test_exl3_checkpoint_passthrough_requires_source_weight_identity(tmp_path):
    owner = SimpleNamespace(
        checkpoint_source=SimpleNamespace(
            root=str(tmp_path),
            weight_map={"converted.expert.weight": "source.safetensors"},
        )
    )
    storage = {
        "expert": {"stored_tensors": {"expert.trellis": {}}},
    }

    assert writer._exllamav3_checkpoint_passthrough_plan(owner, storage) is None


def test_exl3_checkpoint_passthrough_resolves_converted_source_module(tmp_path):
    owner = SimpleNamespace(
        checkpoint_source=SimpleNamespace(
            root=str(tmp_path),
            weight_map={
                "layers.0.ffn.experts.0.w1.weight": "source.safetensors",
                "layers.0.ffn.experts.0.w1.scale": "source.safetensors",
                "native.attention.weight": "source.safetensors",
            },
        ),
        exllamav3_checkpoint_module_candidates=lambda module: (
            module,
            "layers.0.ffn.experts.0.w1",
        ),
    )
    storage = {
        "model.layers.0.mlp.experts.0.gate_proj": {
            "stored_tensors": {
                "model.layers.0.mlp.experts.0.gate_proj.trellis": {},
            }
        }
    }

    plan = writer._exllamav3_checkpoint_passthrough_plan(owner, storage)

    assert plan["replaced_source_names"] == frozenset(
        {
            "layers.0.ffn.experts.0.w1.weight",
            "layers.0.ffn.experts.0.w1.scale",
        }
    )


def test_prefixed_state_collection_does_not_resolve_unrelated_meta_tensors(
    monkeypatch,
):
    tree = torch.nn.Module()
    tree.selected = torch.nn.Linear(2, 2, device="meta")
    tree.unrelated = torch.nn.Linear(2, 2, device="meta")
    resolved = []

    def fake_resolve(root, module_path, leaf, dtype, shape, cache):
        resolved.append((module_path, leaf))
        return SimpleNamespace(path=f"{root}/{module_path}/{leaf}")

    monkeypatch.setattr(model_utils, "_resolve_offload_entry", fake_resolve)
    state = model_utils.get_state_dict_for_save(
        tree,
        offload_root="/offload",
        include_prefixes=("selected.",),
    )

    assert set(state) == {"selected.weight", "selected.bias"}
    assert resolved == [("selected", "weight"), ("selected", "bias")]


def test_indexed_save_reads_only_auxiliary_tensor_owner(tmp_path, monkeypatch):
    from safetensors.torch import load_file
    from test_resave_preserves_checkpoint_dtypes_4379 import CALIBRATION, _tiny_source

    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.quantization.config import QuantizeConfig

    source = _tiny_source(tmp_path / "source")
    original = source / "model.safetensors"
    dense = load_file(original)
    original.unlink()
    extra_key = "mtp.proj.weight"
    expected = torch.arange(1024, dtype=torch.float32).reshape(32, 32)
    entries = [*dense.items(), (extra_key, expected)]
    weight_map = {}
    for index in range(6):
        values = dict(entries[index::6])
        shard = f"model-{index + 1:05d}-of-00006.safetensors"
        save_file(values, source / shard, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(values, shard))
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )

    qcfg = QuantizeConfig(bits=4, group_size=32, desc_act=False, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(str(source), quantization=qcfg, backend=BACKEND.GPTQ_TORCH)
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=1, min_length=1), backend=BACKEND.GPTQ_TORCH)
    model.out_of_model_tensors = {"prefixes": ["mtp"]}
    opened = []
    safe_open_original = writer.safe_open

    def track(path, **kwargs):
        opened.append(str(path))
        return safe_open_original(path, **kwargs)

    monkeypatch.setattr(writer, "safe_open", track)
    destination = tmp_path / "export"
    model.save(str(destination), config=SaveConfig(shard=ShardConfig(layout="single")))
    published = load_file(destination / "model.safetensors")
    torch.testing.assert_close(published[extra_key], expected, rtol=0, atol=0)
    owner = source / weight_map[extra_key]
    assert opened == [str(owner)]

    owner.unlink()
    with pytest.raises(ValueError, match="missing from or unreadable"):
        model.save(str(tmp_path / "missing"), config=SaveConfig(shard=ShardConfig(layout="single")))
    assert not (tmp_path / "missing").exists()
