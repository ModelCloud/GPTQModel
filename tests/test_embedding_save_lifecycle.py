# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from gptqmodel import GPTQConfig, OffloadConfig, SaveConfig
from gptqmodel.models import writer
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.writer import _save_module_replacement_safetensors
from gptqmodel.weight_loader import CheckpointSession


def test_embedding_replacement_rewrites_only_affected_shard(tmp_path):
    source = tmp_path / "source"
    saved = tmp_path / "saved"
    source.mkdir()
    saved.mkdir()
    save_file(
        {"embed_tokens.weight": torch.ones(4, 3), "final_norm.weight": torch.ones(3)},
        str(source / "model-00001-of-00002.safetensors"),
    )
    save_file(
        {"layers.0.linear.weight": torch.full((3, 3), 2.0)},
        str(source / "model-00002-of-00002.safetensors"),
    )
    model = nn.Module()
    model.embed_tokens = nn.Module()
    model.embed_tokens.register_buffer("qweight", torch.ones(2, 2, dtype=torch.int32))
    turtle = SimpleNamespace(
        root=str(source),
        weight_map={
            "embed_tokens.weight": "model-00001-of-00002.safetensors",
            "final_norm.weight": "model-00001-of-00002.safetensors",
            "layers.0.linear.weight": "model-00002-of-00002.safetensors",
        },
    )

    rewritten, weight_map, _size, removed = _save_module_replacement_safetensors(
        model,
        turtle,
        ["embed_tokens"],
        save_dir=str(saved),
        metadata={"format": "pt"},
    )

    assert rewritten == ["model-00001-of-00002.safetensors"]
    assert removed == ["embed_tokens.weight"]
    assert weight_map["embed_tokens.qweight"] == "model-00001-of-00002.safetensors"
    assert not (saved / "model-00002-of-00002.safetensors").exists()
    with safe_open(str(saved / rewritten[0]), framework="pt", device="cpu") as handler:
        assert set(handler.keys()) == {"embed_tokens.qweight", "final_norm.weight"}
    with safe_open(str(source / rewritten[0]), framework="pt", device="cpu") as handler:
        assert set(handler.keys()) == {"embed_tokens.weight", "final_norm.weight"}


def test_embedding_replacement_write_failure_keeps_existing_shard(tmp_path, monkeypatch):
    source = tmp_path / "source"
    saved = tmp_path / "saved"
    source.mkdir()
    saved.mkdir()
    shard_name = "model.safetensors"
    tensors = {"embed_tokens.weight": torch.ones(4, 3), "final_norm.weight": torch.ones(3)}
    save_file(tensors, str(source / shard_name))
    save_file(tensors, str(saved / shard_name))
    original = (saved / shard_name).read_bytes()

    model = nn.Module()
    model.embed_tokens = nn.Module()
    model.embed_tokens.register_buffer("qweight", torch.ones(2, 2, dtype=torch.int32))
    turtle = SimpleNamespace(
        root=str(source),
        weight_map={"embed_tokens.weight": shard_name, "final_norm.weight": shard_name},
    )

    def fail_after_open(_tensors, path, metadata):
        with open(path, "wb") as handle:
            handle.write(b"partial shard")
        raise OSError("injected write failure")

    monkeypatch.setattr(writer, "save_file", fail_after_open)
    with pytest.raises(OSError, match="injected write failure"):
        _save_module_replacement_safetensors(
            model, turtle, ["embed_tokens"], save_dir=str(saved), metadata={"format": "pt"}
        )

    assert (saved / shard_name).read_bytes() == original
    assert sorted(path.name for path in saved.iterdir()) == [shard_name]


def test_embedding_replacement_second_shard_failure_keeps_previous_generation(tmp_path, monkeypatch):
    source = tmp_path / "source"
    saved = tmp_path / "saved"
    source.mkdir()
    saved.mkdir()
    first = "model-00001-of-00002.safetensors"
    second = "model-00002-of-00002.safetensors"
    index_name = "model.safetensors.index.json"
    source_state = {
        first: {"first.weight": torch.ones(2, 2)},
        second: {"second.weight": torch.full((2, 2), 2.0)},
    }
    for shard_name, tensors in source_state.items():
        save_file(tensors, source / shard_name)
        save_file(tensors, saved / shard_name)
    index = {
        "metadata": {"total_size": 64},
        "weight_map": {"first.weight": first, "second.weight": second},
    }
    (saved / index_name).write_text(json.dumps(index), encoding="utf-8")
    previous = {path.name: path.read_bytes() for path in saved.iterdir()}

    model = nn.Module()
    model.first = nn.Module()
    model.first.register_buffer("qweight", torch.ones(1, 1, dtype=torch.int32))
    model.second = nn.Module()
    model.second.register_buffer("qweight", torch.full((1, 1), 2, dtype=torch.int32))
    turtle = SimpleNamespace(
        root=str(source),
        weight_map={"first.weight": first, "second.weight": second},
    )

    real_save_file = writer.save_file
    writes = []

    def fail_second(tensors, path, metadata=None):
        writes.append(Path(path).name)
        if len(writes) == 2:
            raise OSError("injected second shard failure")
        return real_save_file(tensors, path, metadata=metadata)

    with monkeypatch.context() as fault:
        fault.setattr(writer, "save_file", fail_second)
        with pytest.raises(OSError, match="injected second shard failure"):
            _save_module_replacement_safetensors(
                model, turtle, ["first", "second"], save_dir=str(saved), metadata={"format": "pt"}
            )

    assert len(writes) == 2
    assert {path.name: path.read_bytes() for path in saved.iterdir()} == previous
    previous_state = CheckpointSession(str(saved)).read(["first.weight", "second.weight"])
    torch.testing.assert_close(previous_state["first.weight"], torch.ones(2, 2))
    torch.testing.assert_close(previous_state["second.weight"], torch.full((2, 2), 2.0))

    _rewritten, weight_map, _size, _removed = _save_module_replacement_safetensors(
        model, turtle, ["first", "second"], save_dir=str(saved), metadata={"format": "pt"}
    )
    index["weight_map"] = weight_map
    (saved / index_name).write_text(json.dumps(index), encoding="utf-8")
    replacement_state = CheckpointSession(str(saved)).read(["first.qweight", "second.qweight"])
    torch.testing.assert_close(replacement_state["first.qweight"], model.first.qweight)
    torch.testing.assert_close(replacement_state["second.qweight"], model.second.qweight)


@pytest.mark.parametrize("source_has_scale", [False, True])
def test_embedding_replacement_removes_old_keys_from_another_indexed_shard(tmp_path, source_has_scale):
    source = tmp_path / "source"
    saved = tmp_path / "saved"
    source.mkdir()
    saved.mkdir()
    first = "model-00001-of-00002.safetensors"
    second = "model-00002-of-00002.safetensors"
    index_name = "model.safetensors.index.json"
    save_file({"embed_tokens.weight": torch.ones(4, 3)}, source / first)
    # A source shard containing the old scale must be rewritten. Otherwise
    # save() refreshes the stale destination shard by copying the source.
    weights = {"final_norm.weight": torch.arange(3, dtype=torch.float32)}
    if source_has_scale:
        weights["embed_tokens.old_scale"] = torch.ones(2)
    save_file(weights, source / second)
    mapping = {"embed_tokens.weight": first, **dict.fromkeys(weights, second)}
    (source / index_name).write_text(json.dumps({"weight_map": mapping}))
    (source / "config.json").write_text('{"model_type": "llama"}')
    save_file({"embed_tokens.qweight": torch.ones(2, 2, dtype=torch.int32)}, saved / first)
    save_file(
        {"embed_tokens.old_scale": torch.ones(2), "final_norm.weight": torch.ones(3)},
        saved / second,
    )
    (saved / index_name).write_text(json.dumps({"weight_map": {
        "embed_tokens.qweight": first,
        "embed_tokens.old_scale": second,
        "final_norm.weight": second,
    }}))

    model = nn.Module()
    model.embed_tokens = nn.Module()
    model.embed_tokens.register_buffer("qweight", torch.zeros(2, 2, dtype=torch.int32))
    wrapper = BaseQModel.__new__(BaseQModel)
    nn.Module.__init__(wrapper)
    wrapper.model = model
    wrapper.quantized = True
    wrapper.quantize_config = GPTQConfig(group_size=32, offload=OffloadConfig(enabled=False))
    wrapper.checkpoint_source = CheckpointSession(str(source))
    wrapper._model_free_weight_only_replacements_only = True
    wrapper._module_replacement_prefixes = {"embed_tokens"}
    wrapper.tokenizer = None
    wrapper.save(dst=saved, config=SaveConfig(meta={"author": "ModelCloud"}))

    index = json.loads((saved / index_name).read_text())
    assert index["weight_map"] == {"embed_tokens.qweight": first, "final_norm.weight": second}
    assert index["metadata"]["total_size"] == model.embed_tokens.qweight.nbytes + weights["final_norm.weight"].nbytes
    with safe_open(saved / first, framework="pt", device="cpu") as handler:
        assert handler.metadata()["author"] == "ModelCloud"
        assert set(handler.keys()) == {"embed_tokens.qweight"}
        torch.testing.assert_close(handler.get_tensor("embed_tokens.qweight"), model.embed_tokens.qweight)
    with safe_open(saved / second, framework="pt", device="cpu") as handler:
        assert set(handler.keys()) == {"final_norm.weight"}
        torch.testing.assert_close(handler.get_tensor("final_norm.weight"), weights["final_norm.weight"])


@pytest.mark.parametrize(
    ("prefixes", "expected_removed", "expected_weight_map", "expected_keys"),
    [
        (
            ["embed_tokens", "lm_head"],
            ["embed_tokens.weight"],
            {
                "embed_tokens.qweight": "model.safetensors",
                "lm_head.weight": "model.safetensors",
            },
            {"embed_tokens.qweight", "lm_head.weight"},
        ),
        (
            ["embed_tokens"],
            ["embed_tokens.weight"],
            {
                "embed_tokens.qweight": "model.safetensors",
                "lm_head.weight": "model.safetensors",
            },
            {"embed_tokens.qweight", "lm_head.weight"},
        ),
        (
            ["lm_head"],
            [],
            {
                "embed_tokens.weight": "model.safetensors",
                "lm_head.weight": "model.safetensors",
            },
            {"embed_tokens.weight", "lm_head.weight"},
        ),
    ],
    ids=["both", "input-only", "output-only"],
)
def test_embedding_replacement_saves_tied_lm_head_omitted_from_checkpoint(
    tmp_path, prefixes, expected_removed, expected_weight_map, expected_keys
):
    source = tmp_path / "source"
    saved = tmp_path / "saved"
    source.mkdir()
    saved.mkdir()
    shard_name = "model.safetensors"
    save_file({"embed_tokens.weight": torch.ones(4, 3)}, str(source / shard_name))
    (source / "config.json").write_text('{"tie_word_embeddings": true}\n', encoding="utf-8")

    class TiedModel(nn.Module):
        def __init__(self):
            super().__init__()
            # Requantization unties the runtime modules, while the source
            # checkpoint still records that the omitted output weight was tied.
            self.config = SimpleNamespace(tie_word_embeddings=False)
            self.embed_tokens = nn.Module()
            self.embed_tokens.register_buffer("qweight", torch.ones(2, 2, dtype=torch.int32))
            self.lm_head = nn.Linear(3, 4, bias=False)

        def get_input_embeddings(self):
            return self.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

    model = TiedModel()
    turtle = SimpleNamespace(
        root=str(source),
        weight_map={"embed_tokens.weight": shard_name},
    )

    rewritten, weight_map, _size, removed = _save_module_replacement_safetensors(
        model,
        turtle,
        prefixes,
        save_dir=str(saved),
        metadata={"format": "pt"},
    )

    assert rewritten == [shard_name]
    assert removed == expected_removed
    assert weight_map == expected_weight_map
    with safe_open(str(saved / shard_name), framework="pt", device="cpu") as handler:
        assert set(handler.keys()) == expected_keys


def test_model_save_routes_embedding_only_lifecycle_with_metadata(tmp_path):
    model = BaseQModel.__new__(BaseQModel)
    nn.Module.__init__(model)
    model.quantized = True
    model._model_free_weight_only_replacements_only = True
    model.quant_region_timer = None
    model.quantize_config = SimpleNamespace(dynamic=None)
    captured = {}
    model._save_module_replacements = lambda **kwargs: captured.update(kwargs)
    model._save_quantized = lambda **_kwargs: (_ for _ in ()).throw(
        AssertionError("embedding-only lifecycle must not use the full save path")
    )

    model.save(dst=tmp_path / "saved", config=SaveConfig(meta={"run": "embedding"}, quantizer="test-quantizer:1.0"))

    assert captured == {
        "dst": tmp_path / "saved",
        "meta": {"run": "embedding"},
        "quantizer": "test-quantizer:1.0",
    }
