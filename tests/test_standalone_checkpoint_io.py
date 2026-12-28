# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import checkpoint
from gptqmodel_torch.awq_quantize import quantize_awq_weight


def _dense(tmp_path, tied=False):
    from gptqmodel_torch.llama import StandaloneLlama

    source = tmp_path / "dense"
    source.mkdir()
    config = {
        "model_type": "llama",
        "vocab_size": 16,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "tie_word_embeddings": tied,
    }
    (source / "config.json").write_text(json.dumps(config))
    config["quantization_config"] = {"bits": 4, "group_size": 16, "quant_method": "awq"}
    with torch.device("meta"):
        state = StandaloneLlama(config).state_dict()
    weights = {}
    for name, value in state.items():
        prefix, _, suffix = name.rpartition(".")
        if suffix == "qweight":
            weights[prefix + ".weight"] = torch.randn(value.size(1) * 8, value.size(0))
        elif suffix not in ("qzeros", "scales"):
            weights[name] = torch.randn(value.shape)
    return source, weights


_LEGACY_ATTENTION_NAMES = {
    "self_attn.q.": "self_attn.q_proj.",
    "self_attn.k.": "self_attn.k_proj.",
    "self_attn.v.": "self_attn.v_proj.",
}


def legacy_attention_names(weights):
    """Retitle canonical attention slots for a family that still registers ``*_proj``."""
    renamed = {}
    for name, value in weights.items():
        for canonical, hf in _LEGACY_ATTENTION_NAMES.items():
            if canonical in name:
                name = name.replace(canonical, hf)
                break
        renamed[name] = value
    return renamed


def test_quantize_checkpoint_preserves_legacy_tokenizer_assets(tmp_path):
    source, weights = _dense(tmp_path)
    save_file(weights, source / "model.safetensors")
    assets = {
        "tokenizer.json": b'{"model": {"type": "BPE"}}\n',
        "qwen.tiktoken": b"YQ== 0\n",
        "spiece.model": b"\x00\x01\x80",
        "sentencepiece.bpe.model": b"\x00\x02\x81",
        "source.spm": b"\x00\x03\x82",
        "target.spm": b"\x00\x04\x83",
        "target_vocab.json": b'{"<unk>": 0, "a": 1}\n',
    }
    for name, contents in assets.items():
        (source / name).write_bytes(contents)
    (source / "tokenization_qwen.py").write_text("raise RuntimeError('unexpected checkpoint code')\n")

    packed = checkpoint.quantize_checkpoint(src=source, dst=tmp_path / "packed", group_size=16)

    actual = {path.name: path.read_bytes() for path in packed.iterdir() if path.name in assets}
    assert actual == assets
    assert not (packed / "tokenization_qwen.py").exists()


def test_sharded_checkpoint_must_match_index_names_and_paths(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    save_file({"first": torch.ones(1)}, source / "a.safetensors")
    save_file({"second": torch.zeros(1)}, source / "b.safetensors")
    index = source / "model.safetensors.index.json"
    for weights in (
        {"first": "b.safetensors", "second": "a.safetensors"},
        {"missing": "a.safetensors"},
        {"first": "../a.safetensors"},
        {"first": str(tmp_path / "escape.safetensors")},
    ):
        index.write_text(json.dumps({"weight_map": weights}))
        with pytest.raises(ValueError):
            list(checkpoint.checkpoint_tensors(source))
    (source / "link.safetensors").symlink_to(tmp_path / "outside.safetensors")
    index.write_text(json.dumps({"weight_map": {"first": "link.safetensors"}}))
    with pytest.raises(ValueError, match="outside"):
        list(checkpoint.checkpoint_tensors(source))
    index.write_text('{"weight_map":{"first":"a.safetensors","first":"b.safetensors"}}')
    with pytest.raises(ValueError, match="Duplicate"):
        list(checkpoint.checkpoint_tensors(source))


def test_checkpoint_aliases_keep_original_tensor_ranges(tmp_path):
    save_file({"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}, tmp_path / "model.safetensors")
    index = checkpoint._checkpoint_index(tmp_path)
    assert checkpoint.rename_checkpoint_keys(index, lambda key: key, "test") is index

    swapped = checkpoint.rename_checkpoint_keys(index, {"a": "b", "b": "a"}.__getitem__, "test")
    loaded = {ref.name: value.item() for ref, value in swapped.load(granularity="tensor")}
    assert loaded == {"a": 2.0, "b": 1.0}
    with pytest.raises(ValueError, match="Conflicting test checkpoint keys for a"):
        checkpoint.rename_checkpoint_keys(index, lambda key: "a", "test")


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX descriptor limits")
def test_resident_cpu_models_fit_under_a_small_descriptor_limit(tmp_path):
    source, weights = _dense(tmp_path, tied=False)
    save_file(weights, source / "model.safetensors")
    packed = checkpoint.quantize_llama_checkpoint(src=source, dst=tmp_path / "packed", group_size=16)
    subprocess.run(
        [sys.executable, "-c", """
import resource
import sys

import torch

from gptqmodel_torch import load_checkpoint

soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
limit = 64 if soft == resource.RLIM_INFINITY else min(soft, 64)
resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
models = [load_checkpoint(src=sys.argv[1], device='cpu', dtype=torch.float32) for _ in range(12)]
ids = torch.tensor([[1, 4, 6]])
with torch.inference_mode():
    expected = models[0](ids).logits
    for model in models[1:]:
        torch.testing.assert_close(model(ids).logits, expected, atol=0, rtol=0)
""", str(packed)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize("fault", ["missing", "extra", "nan", "shape", "integer", "already_quantized", "tied"])
def test_bad_dense_source_leaves_no_published_checkpoint(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(checkpoint, "_SHARD_BYTES", 128)
    source, weights = _dense(tmp_path, tied=fault == "tied")
    key = "model.layers.0.self_attn.v.weight"
    if fault == "missing":
        weights.pop(key)
    elif fault == "extra":
        weights["extra.weight"] = torch.ones(1)
    elif fault == "nan":
        weights[key][0, 0] = torch.nan
    elif fault == "shape":
        weights[key] = weights[key][1:]
    elif fault == "integer":
        weights[key] = weights[key].int()
    elif fault == "already_quantized":
        (source / "quantize_config.json").write_text("{}")
    save_file(weights, source / "model.safetensors")
    with pytest.raises(ValueError):
        checkpoint.quantize_llama_checkpoint(src=source, dst=tmp_path / "output", group_size=16)
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("tied_source", ["one", "both"])
def test_tiled_projection_and_sharded_output_match_single_pack(tmp_path, monkeypatch, tied_source):
    monkeypatch.setattr(checkpoint, "_SHARD_BYTES", 128)
    monkeypatch.setattr(checkpoint, "_TILE_BYTES", 128)
    source, weights = _dense(tmp_path, tied=True)
    if tied_source == "one":
        weights.pop("model.token_embedding.weight")
    else:
        weights["lm_head.weight"] = weights["model.token_embedding.weight"].clone()
    save_file(weights, source / "model.safetensors")
    destination = checkpoint.quantize_llama_checkpoint(src=source, dst=tmp_path / "output", group_size=16)
    assert (destination / "model.safetensors.index.json").is_file()
    output = dict(checkpoint.checkpoint_tensors(destination))
    torch.testing.assert_close(output["model.token_embedding.weight"], weights["lm_head.weight"], atol=0, rtol=0)
    assert "lm_head.weight" not in output
    projections = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
                   "mlp.gate", "mlp.up", "mlp.down")
    for name in projections:
        prefix = f"model.layers.0.{name}."
        for suffix, tensor in quantize_awq_weight(weights[prefix + "weight"], group_size=16).items():
            torch.testing.assert_close(output[prefix + suffix], tensor, atol=0, rtol=0)
    with pytest.raises(FileExistsError):
        checkpoint.quantize_llama_checkpoint(source, destination, group_size=16)


def test_publish_leaves_racing_empty_destination_intact(tmp_path):
    stage = tmp_path / "staged"
    dest = tmp_path / "destination"
    stage.mkdir()
    dest.mkdir()
    (stage / "config.json").write_text("{}")
    with pytest.raises(FileExistsError):
        checkpoint._publish(stage, dest)
    assert list(dest.iterdir()) == []
    assert (stage / "config.json").is_file()


def test_optional_config_rejects_escape_and_invalid_data(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    assert checkpoint.checkpoint_config(source, "generation_config.json", optional=True) is None
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    (source / "quantize_config.json").symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        checkpoint.checkpoint_config(source, "quantize_config.json", optional=True)
    (source / "generation_config.json").write_text("[]")
    with pytest.raises(ValueError, match="object"):
        checkpoint.checkpoint_config(source, "generation_config.json", optional=True)


def test_standalone_checkpoint_index_uses_the_model_weight_materialization_budget(tmp_path, monkeypatch):
    """A tensor above DataShoal's archive default must still materialize.

    The standalone loader built its index with the 1 GiB archive default, so a
    checkpoint storing one larger tensor (Apertus 1.5 keeps a 2.04 GiB bf16
    embedding) raised ``Tensor copy exceeds max_materialized_bytes``. Shrink the
    archive default and the read window so the copy branch such a tensor takes
    is reachable without a >1 GiB fixture.
    """

    import datashoal.torch_ranges as torch_ranges
    from datashoal.safetensors import TensorLimits

    from gptqmodel_torch.datashoal_limits import MODEL_WEIGHT_MATERIALIZATION_BYTES

    small = replace(TensorLimits(), max_materialized_bytes=64)
    index_defaults = dict(torch_ranges.CheckpointIndex.__init__.__kwdefaults__)
    index_defaults["limits"] = small
    monkeypatch.setattr(torch_ranges.CheckpointIndex.__init__, "__kwdefaults__", index_defaults)
    load_defaults = dict(torch_ranges.CheckpointIndex.load.__kwdefaults__)
    load_defaults["window_bytes"] = 4096
    monkeypatch.setattr(torch_ranges.CheckpointIndex.load, "__kwdefaults__", load_defaults)

    value = torch.arange(2048, dtype=torch.float32).reshape(64, 32)  # 8 KiB, above the 4 KiB window
    save_file({"embed.weight": value}, tmp_path / "model.safetensors")

    index = checkpoint._checkpoint_index(tmp_path)
    assert index.limits.max_materialized_bytes == MODEL_WEIGHT_MATERIALIZATION_BYTES
    assert index.refs["embed.weight"].limits.max_materialized_bytes == MODEL_WEIGHT_MATERIALIZATION_BYTES

    loaded = dict(checkpoint.checkpoint_tensors(tmp_path))
    torch.testing.assert_close(loaded["embed.weight"], value, atol=0, rtol=0)

    explicit = checkpoint.CheckpointIndex(
        [str(tmp_path / "model.safetensors")],
        limits=replace(TensorLimits(), max_materialized_bytes=4096),
    )
    assert explicit.limits.max_materialized_bytes == 4096
    with pytest.raises(ValueError, match="max_materialized_bytes"):
        list(explicit.load(["embed.weight"], zero_copy=False))


def test_model_weight_index_grants_an_oversized_tensor_its_own_allowance(tmp_path, monkeypatch):
    """A tensor above the model-weight budget must still materialize.

    Large embedding tables (a 256000 x 3584 fp32 embedding is 3.4 GiB) exceed
    the fixed 2.5 GiB budget. The model-weight index raises the allowance for
    that single reference to its own byte size while every other tensor keeps
    the fixed bound. An explicit ``limits`` still applies unchanged.
    """

    from datashoal.safetensors import TensorLimits

    from gptqmodel_torch import datashoal_limits

    monkeypatch.setattr(
        datashoal_limits,
        "model_weight_limits",
        lambda: TensorLimits(max_materialized_bytes=64),
    )
    value = torch.arange(256, dtype=torch.float32).reshape(8, 32)  # 1 KiB
    save_file({"embed.weight": value}, tmp_path / "model.safetensors")

    index = datashoal_limits.CheckpointIndex([str(tmp_path / "model.safetensors")])
    assert index.limits.max_materialized_bytes == 64
    assert index.refs["embed.weight"].limits is not index.limits
    assert index.refs["embed.weight"].limits.max_materialized_bytes == value.numel() * value.element_size()

    loaded = {ref.name: tensor for ref, tensor in index.load(["embed.weight"], zero_copy=False)}
    torch.testing.assert_close(loaded["embed.weight"], value, atol=0, rtol=0)

    explicit = datashoal_limits.CheckpointIndex(
        [str(tmp_path / "model.safetensors")],
        limits=TensorLimits(max_materialized_bytes=64),
    )
    assert explicit.refs["embed.weight"].limits.max_materialized_bytes == 64
    with pytest.raises(ValueError, match="max_materialized_bytes"):
        list(explicit.load(["embed.weight"], zero_copy=False))


def test_standalone_checkpoint_streams_shards_beyond_the_reader_tensor_budget(tmp_path, monkeypatch):
    from datashoal.safetensors import TensorLimits

    from gptqmodel_torch import datashoal_limits

    values = {f"layer.{i}.weight": torch.full((4,), i, dtype=torch.float32) for i in range(6)}
    weight_map = {}
    for start in range(0, 6, 2):
        filename = f"model-{start}.safetensors"
        shard = {name: values[name] for name in tuple(values)[start : start + 2]}
        save_file(shard, tmp_path / filename)
        weight_map.update(dict.fromkeys(shard, filename))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    monkeypatch.setattr(datashoal_limits, "model_weight_limits", lambda: TensorLimits(max_tensors=2))

    loaded = dict(checkpoint.checkpoint_tensors(tmp_path))
    assert loaded.keys() == values.keys()
    for name, value in values.items():
        assert torch.equal(loaded[name], value)

    files = [str(tmp_path / name) for name in dict.fromkeys(weight_map.values())]
    index = checkpoint.CheckpointIndex(files, limits=TensorLimits())
    selected = iter(tuple(values)[::-2])
    limits = replace(index.limits, max_tensors=2)
    loaded = {ref.name: value for ref, value in index.load(selected, limits=limits, zero_copy=False)}
    assert tuple(loaded) == ("layer.5.weight", "layer.3.weight", "layer.1.weight")
    for name, value in loaded.items():
        assert torch.equal(value, values[name])
    with pytest.raises(ValueError, match="Too many tensor references in one shard"):
        list(index.load(["layer.0.weight"] * 3, limits=limits))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_standalone_load_keeps_awq_scale_dtype_for_wide_coefficients(tmp_path, device):
    from safetensors.torch import load_file

    from gptqmodel_torch import load_llama_checkpoint
    from gptqmodel_torch.awq import pack_awq

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    source, weights = _dense(tmp_path)
    save_file(weights, source / "model.safetensors")
    packed = checkpoint.quantize_checkpoint(src=source, dst=tmp_path / "packed", group_size=16)
    wire = packed / "model.safetensors"
    state = load_file(wire)
    name = "model.layers.0.self_attn.q"
    scales = torch.full_like(state[name + ".scales"], 2.0**18, dtype=torch.float32)
    zeros = torch.zeros_like(scales, dtype=torch.int32)
    codes = torch.zeros((32, scales.shape[-1]), dtype=torch.int32)
    codes[0] = 15
    state[name + ".qweight"], state[name + ".qzeros"] = pack_awq(codes, zeros, 4)
    state[name + ".scales"] = scales
    save_file(state, wire)

    model = load_llama_checkpoint(src=packed, device=device, dtype=torch.float16)
    q = model.get_submodule(name)
    x = torch.zeros((1, codes.shape[0]), device=device, dtype=torch.float16)
    x[0, 0] = 2.0**-15
    expected = torch.full((1, scales.size(1)), 120., dtype=x.dtype, device=device)
    torch.testing.assert_close(q(x), expected, rtol=0, atol=0)
    compiled = torch.compile(q, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), expected, rtol=0, atol=0)
    torch.testing.assert_close(q.scales.cpu(), scales, rtol=0, atol=0)
