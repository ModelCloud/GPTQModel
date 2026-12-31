# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""VPTQ checkpoints decode to the same dense weight the kernel reconstructs.

VPTQ's indices only describe ``ceil(out_features / vector_len)`` rows, so the
exact width is recorded in ``vptq_weight_shapes.json`` at save time. The dense
decoder rebuilds a ``VPTQLinear`` from the stored codebooks/indices and reuses
its ``dequantize`` path instead of duplicating the codebook lookup.
"""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig, SaveConfig, ShardConfig
from gptqmodel.nn_modules.qlinear.vptq_cuda import VPTQCudaLinear
from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear
from gptqmodel.quantization import VPTQConfig
from gptqmodel.utils.model_dequant import dequantize_model, detect_format
from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf


CALIBRATION = [
    {"input_ids": [1, 3, 5, 7, 9, 11, 13, 15], "attention_mask": [1] * 8}
] * 4


def _source(tmp_path, *, bias=False):
    path = tmp_path / ("source_bias" if bias else "source")
    config = AutoConfig.for_model(
        "llama",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        attention_bias=bias,
    )
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config).eval().half()
    model.save_pretrained(path)
    save_tokenizer(path)
    return path


def _fused_source(tmp_path, family):
    path = tmp_path / f"source_{family}"
    kwargs = {
        "vocab_size": 64,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "max_position_embeddings": 64,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "ffn_dim": 128,
        "rotary_dim": 16,
        "attention_types": [[["global"], 1]],
        "sliding_window": 32,
    }
    if family == "mixtral":
        kwargs.update(num_local_experts=2, num_experts_per_tok=1)
    config = AutoConfig.for_model(family, **kwargs)
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config).eval().half()
    model.save_pretrained(path)
    save_tokenizer(path)
    return path


def _quantize(source, *, external_projection=None, **overrides):
    kwargs = {
        "bits": 2,
        "group_size": 32,
        "vector_lens": [-1, 8],
        "num_centroids": [-1, 16],
        "num_res_centroids": [-1, 4],
        "device": "cpu",
    }
    kwargs.update(overrides)
    config = VPTQConfig(**kwargs)
    model = GPTQModel.load(
        str(source), quantization=config, dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.TORCH
    )
    if external_projection is not None:
        model.model.set_submodule("transformer.h.0.self_attn.fused_qkv", external_projection)
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=2, min_length=1))
    return model


def _published_key(name):
    return default_checkpoint_leaf(default_checkpoint_attn_key(name))


def _kernel_state(model, *, published=True):
    weights = {}
    biases = {}
    for name, module in model.model.named_modules():
        if isinstance(module, VPTQLinear):
            key_fn = _published_key if published else (lambda k: k)
            weights[key_fn(name + ".weight")] = module.dequantize(dtype=torch.float32).detach()
            if module.bias is not None:
                biases[key_fn(name + ".bias")] = module.bias.detach().clone()
    return weights, biases


def _read_dense(path):
    state = {}
    for shard in sorted(path.glob("*.safetensors")):
        state.update(load_file(str(shard)))
    return state


@pytest.mark.parametrize("sharded", [False, True], ids=["single", "sharded"])
def test_vptq_dense_export_matches_the_kernel_weight(tmp_path, sharded):
    model = _quantize(_source(tmp_path))
    expected, _ = _kernel_state(model)

    checkpoint = tmp_path / "checkpoint"
    shard = ShardConfig(layout="flat", max_shard_size="2KB") if sharded else None
    model.save(dst=checkpoint, config=SaveConfig(shard=shard))
    sidecar = checkpoint / "vptq_weight_shapes.json"
    assert sidecar.exists()
    assert len(json.loads(sidecar.read_text())) == len(expected)
    assert detect_format(checkpoint, json.loads((checkpoint / "config.json").read_text())) == "vptq"

    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    state = _read_dense(dense)

    for name, weight in expected.items():
        assert torch.equal(state[name], weight), name
    assert "model.embed_tokens.weight" in state
    assert "quantization_config" not in json.loads((dense / "config.json").read_text())


@pytest.mark.parametrize("family", ["phi3", "mixtral"])
def test_vptq_dense_export_fuses_split_mlp_and_experts(tmp_path, family):
    """VPTQ dense export publishes the fused projections Transformers 5.26 loads."""
    model = _quantize(_fused_source(tmp_path, family))
    kernel_weights, _ = _kernel_state(model)

    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="2KB")))
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]

    if family == "phi3":
        gate_key = "model.layers.0.mlp.gate.indices"
        up_key = "model.layers.0.mlp.up.indices"
        expected = {
            "model.layers.0.mlp.gate_up_proj.weight": torch.cat(
                [
                    kernel_weights["model.layers.0.mlp.gate_proj.weight"],
                    kernel_weights["model.layers.0.mlp.up_proj.weight"],
                ],
                dim=0,
            ),
            "model.layers.0.mlp.down_proj.weight": kernel_weights[
                "model.layers.0.mlp.down_proj.weight"
            ],
        }
    else:
        gate_key = "model.layers.0.mlp.experts.0.gate.indices"
        up_key = "model.layers.0.mlp.experts.0.up.indices"
        gate_up = []
        down = []
        for expert in range(2):
            gate_up.append(
                torch.cat(
                    [
                        kernel_weights[f"model.layers.0.mlp.experts.{expert}.gate_proj.weight"],
                        kernel_weights[f"model.layers.0.mlp.experts.{expert}.up_proj.weight"],
                    ],
                    dim=0,
                )
            )
            down.append(
                kernel_weights[f"model.layers.0.mlp.experts.{expert}.down_proj.weight"]
            )
        expected = {
            "model.layers.0.mlp.experts.gate_up_proj": torch.stack(gate_up, dim=0),
            "model.layers.0.mlp.experts.down_proj": torch.stack(down, dim=0),
        }

    assert gate_key in weight_map and up_key in weight_map
    assert weight_map[gate_key] != weight_map[up_key], (
        "fixture must place gate and up projections in different source shards"
    )

    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    state = _read_dense(dense)
    for key, value in expected.items():
        assert key in state, key
        assert torch.equal(state[key], value), key
    if family == "phi3":
        assert "model.layers.0.mlp.gate_proj.weight" not in state
        assert "model.layers.0.mlp.up_proj.weight" not in state
    else:
        for expert in range(2):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                assert (
                    f"model.layers.0.mlp.experts.{expert}.{projection}.weight" not in state
                )

    loaded, info = AutoModelForCausalLM.from_pretrained(
        str(dense), dtype=torch.float32, output_loading_info=True
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    for key, value in expected.items():
        assert torch.equal(loaded.state_dict()[key], value), key

    ids = torch.tensor([[1, 3, 5, 7]])
    with torch.inference_mode():
        logits = loaded(ids).logits
        torch.manual_seed(999)
        reloaded = AutoModelForCausalLM.from_pretrained(
            str(dense), dtype=torch.float32
        ).eval()
        repeat = reloaded(ids).logits
    assert torch.isfinite(logits).all()
    assert torch.equal(logits, repeat)


def test_vptq_dense_export_requires_the_shape_sidecar(tmp_path):
    model = _quantize(_source(tmp_path))
    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint)
    (checkpoint / "vptq_weight_shapes.json").unlink()

    with pytest.raises(ValueError, match="vptq_weight_shapes.json"):
        dequantize_model(src=checkpoint, dst=tmp_path / "dense", dtype=torch.float32, device="cpu")


def test_vptq_dense_export_preserves_bias_and_loads_in_transformers(tmp_path):
    model = _quantize(_source(tmp_path, bias=True))
    expected, biases = _kernel_state(model)
    assert biases

    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="2KB")))
    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float16, device="cpu")

    state = _read_dense(dense)
    for name, bias in biases.items():
        assert torch.equal(state[name].to(torch.float16), bias), name

    loaded, loading_info = AutoModelForCausalLM.from_pretrained(
        str(dense), dtype=torch.float16, output_loading_info=True
    )
    assert not loading_info["missing_keys"]
    assert not loading_info["unexpected_keys"]
    loaded_state = loaded.state_dict()
    for name, bias in biases.items():
        assert torch.equal(loaded_state[name].to(torch.float16), bias), name
    with torch.inference_mode():
        logits = loaded(torch.tensor([[1, 3, 5, 7]])).logits
    assert logits.shape == (1, 4, 64)
    assert torch.isfinite(logits).all()


def test_vptq_dense_export_resume_keeps_the_same_tensors(tmp_path):
    model = _quantize(_source(tmp_path))
    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint)
    dense = tmp_path / "dense"

    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    first = _read_dense(dense)
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu", resume=True)
    second = _read_dense(dense)

    assert set(first) == set(second)
    for name, tensor in first.items():
        assert torch.equal(second[name], tensor), name


@pytest.mark.parametrize(
    "overrides",
    [
        {"enable_norm": True, "enable_perm": True},
        {
            "vector_lens": [4, 8],
            "num_centroids": [8, 16],
            "npercent": 0.1,
        },
    ],
    ids=["norm-perm", "outlier"],
)
def test_vptq_dense_export_covers_the_optional_codebook_buffers(
    tmp_path, overrides
):
    model = _quantize(_source(tmp_path), **overrides)
    expected, _ = _kernel_state(model)

    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint)
    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    state = _read_dense(dense)

    for name, weight in expected.items():
        assert torch.equal(state[name], weight), name



@pytest.fixture
def packed_vptq_checkpoint(tmp_path):
    checkpoint = tmp_path / "packed"
    checkpoint.mkdir()
    quantization = {
        "quant_method": "vptq",
        "format": "vptq",
        "bits": 1,
        "vector_lens": [-1, 2],
        "num_centroids": [-1, 4],
    }
    (checkpoint / "config.json").write_text(json.dumps({"quantization_config": quantization}))
    (checkpoint / "vptq_weight_shapes.json").write_text(json.dumps({"proj": [3, 2]}))

    packed = "model-00001-of-00002.safetensors"
    auxiliary = "model-00002-of-00002.safetensors"
    # Two vectors per column, stored as codes (0, 1) and (1, 0).
    tensors = {
        "proj.indices": torch.tensor([[[4], [1]]], dtype=torch.int32),
    }
    other = {
        "proj.centroids.weight": torch.arange(1, 9, dtype=torch.float32).view(1, 8),
        "proj.bias": torch.tensor([0.125, -0.25, 0.75]),
        "dense.weight_scale": torch.tensor([1.5, 2.5]),
    }
    save_file(tensors, checkpoint / packed)
    save_file(other, checkpoint / auxiliary)
    index = {"weight_map": {**dict.fromkeys(tensors, packed), **dict.fromkeys(other, auxiliary)}}
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps(index))
    return checkpoint


def test_vptq_dense_export_keeps_bias_in_its_source_shard(packed_vptq_checkpoint, tmp_path):
    dense = tmp_path / "dense"
    dequantize_model(src=packed_vptq_checkpoint, dst=dense, dtype=torch.float32, device="cpu")

    shards = sorted(dense.glob("*.safetensors"))
    shard_states = [load_file(shard) for shard in shards]
    assert sum("proj.bias" in state for state in shard_states) == 1
    state = _read_dense(dense)
    torch.testing.assert_close(state["proj.bias"], torch.tensor([0.125, -0.25, 0.75]))
    torch.testing.assert_close(state["proj.weight"], torch.tensor([[1., 3.], [2., 4.], [3., 1.]]))
    torch.testing.assert_close(state["dense.weight_scale"], torch.tensor([1.5, 2.5]))
    assert not (dense / "vptq_weight_shapes.json").exists()


def test_vptq_dense_export_resume_checks_recorded_shape(packed_vptq_checkpoint, tmp_path):
    dense = tmp_path / "dense"
    dequantize_model(src=packed_vptq_checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    assert _read_dense(dense)["proj.weight"].shape == (3, 2)

    (packed_vptq_checkpoint / "vptq_weight_shapes.json").write_text(json.dumps({"proj": [4, 2]}))
    dequantize_model(
        src=packed_vptq_checkpoint, dst=dense, dtype=torch.float32, device="cpu", resume=True
    )
    torch.testing.assert_close(
        _read_dense(dense)["proj.weight"], torch.tensor([[1., 3.], [2., 4.], [3., 1.], [4., 2.]])
    )


def test_vptq_dense_export_rejects_truncated_indices(packed_vptq_checkpoint, tmp_path):
    packed = packed_vptq_checkpoint / "model-00001-of-00002.safetensors"
    save_file({"proj.indices": torch.tensor([[[4]]], dtype=torch.int32)}, packed)
    with pytest.raises(RuntimeError, match=r"size mismatch for indices"):
        dequantize_model(
            src=packed_vptq_checkpoint, dst=tmp_path / "dense", dtype=torch.float32, device="cpu"
        )



def test_vptq_save_records_native_modules_under_checkpoint_keys(tmp_path, monkeypatch):
    model = _quantize(_source(tmp_path))
    expected, _ = _kernel_state(model)
    runtime_expected, _ = _kernel_state(model, published=False)
    runtime_name = "model.layers.0.self_attn.q"
    portable = model.model.get_submodule(runtime_name)

    # Only the storage layout is exercised here. The native forward is not called.
    monkeypatch.setattr(VPTQCudaLinear, "cached_validate_once", lambda: (True, None))
    native = VPTQCudaLinear(
        bits=portable.bits,
        in_features=portable.in_features,
        out_features=portable.out_features,
        group_size=portable.group_size,
        vector_lens=portable.vector_lens,
        num_centroids=portable.num_centroids_pair,
        num_res_centroids=portable.num_res_centroids_pair,
        dtype=portable.centroids.weight.dtype,
    )
    native.load_state_dict(portable.state_dict())
    model.model.set_submodule(runtime_name, native)
    assert isinstance(model.model.get_submodule(runtime_name), VPTQCudaLinear)

    def checkpoint_name(key):
        return key.replace("model.layers.", "checkpoint.layers.", 1)

    monkeypatch.setattr(model, "checkpoint_key_for_save", checkpoint_name, raising=False)
    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint)
    shapes = json.loads((checkpoint / "vptq_weight_shapes.json").read_text())
    assert shapes == {
        checkpoint_name(key).removesuffix(".weight"): list(weight.shape)
        for key, weight in runtime_expected.items()
    }
    saved = _read_dense(checkpoint)
    saved_prefix = f"{checkpoint_name(runtime_name)}."
    assert {f"{saved_prefix}indices", f"{saved_prefix}centroids.weight"} <= set(saved)
    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    state = _read_dense(dense)
    for key, weight in expected.items():
        torch.testing.assert_close(state[checkpoint_name(key)], weight, rtol=0, atol=0)



def _tiny_family_config(family):
    config = AutoConfig.for_model(
        family,
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        ffn_dim=128,
        rotary_dim=16,
        num_local_experts=2,
        num_experts_per_tok=1,
        attention_types=[[["global"], 1]],
        sliding_window=32,
    )
    config._attn_implementation = "eager"
    return config


def _assert_dense_reload_is_seed_independent(dense):
    ids = torch.tensor([[1, 3, 5, 7]])
    torch.manual_seed(123)
    first, info = AutoModelForCausalLM.from_pretrained(dense, output_loading_info=True)
    assert not info["missing_keys"], info["missing_keys"]
    assert not info["unexpected_keys"], info["unexpected_keys"]
    with torch.inference_mode():
        first_logits = first(ids).logits.float()
    torch.manual_seed(999)
    second = AutoModelForCausalLM.from_pretrained(dense)
    with torch.inference_mode():
        second_logits = second(ids).logits.float()
    assert torch.isfinite(first_logits).all()
    torch.testing.assert_close(second_logits, first_logits, rtol=0, atol=0)


@pytest.mark.parametrize(
    "family",
    (
        "gpt2",
        "opt",
        "gpt_neox",
        "bloom",
        "gptj",
        "phi",
        "starcoder2",
        "falcon",
        "gpt_neo",
        "gpt_bigcode",
        "codegen",
    ),
)
def test_vptq_dense_export_publishes_loadable_hf_keys(tmp_path, family):
    """Published HF keys load without random initialization across independent reloads."""
    source = tmp_path / "source"
    AutoModelForCausalLM.from_config(_tiny_family_config(family)).eval().half().save_pretrained(source)
    save_tokenizer(source)
    model = _quantize(source)

    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint)
    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")

    _assert_dense_reload_is_seed_independent(dense)


@pytest.mark.parametrize("external", [False, True], ids=["owned", "external"])
def test_vptq_dense_export_preserves_gpt2_conv1d_layout(tmp_path, external):
    source = tmp_path / "gpt2"
    config = AutoConfig.for_model(
        "gpt2",
        vocab_size=64,
        n_positions=64,
        n_embd=64,
        n_layer=1,
        n_head=4,
        n_inner=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    stock = AutoModelForCausalLM.from_config(config).eval().half()
    stock.save_pretrained(source)
    save_tokenizer(source)
    projection = stock.transformer.h[0].attn.c_attn if external else None
    model = _quantize(source, external_projection=projection)
    attn = model.model.transformer.h[0].self_attn
    assert isinstance(attn.fused_qkv, VPTQLinear)
    qkv_weight = attn.fused_qkv.dequantize(dtype=torch.float32).detach()
    proj_weight = attn.out.dequantize(dtype=torch.float32).detach()

    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint)
    reloaded = GPTQModel.load(str(checkpoint), backend=BACKEND.VPTQ_TORCH, placement=PlacementConfig(device="cpu"))
    resaved = tmp_path / "resaved"
    reloaded.save(str(resaved))

    for packed in (checkpoint, resaved):
        dense = tmp_path / f"dense-{packed.name}"
        dequantize_model(src=packed, dst=dense, dtype=torch.float32, device="cpu")
        state = _read_dense(dense)
        assert "transformer.h.0.self_attn.qkv_proj.weight" not in state
        assert "transformer.h.0.self_attn.o_proj.weight" not in state
        torch.testing.assert_close(
            state["transformer.h.0.attn.c_attn.weight"], qkv_weight.t(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            state["transformer.h.0.attn.c_proj.weight"], proj_weight.t(), rtol=0, atol=0
        )
        _assert_dense_reload_is_seed_independent(dense)
