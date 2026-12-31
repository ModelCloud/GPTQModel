# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""State, configuration, checkpoint and GPTQ contracts for ERNIE 5.5 Flash."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel import DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.definitions.ernie5_5 import Ernie5_5QModel
from gptqmodel.models.ports.ernie5_5.configuration import Ernie5_5Config
from gptqmodel.models.ports.ernie5_5.gptq import ErnieGPTQLinear
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    CalibrationConfig,
    QuantizeConfig,
)
from gptqmodel.utils.backend import BACKEND, PROFILE
from gptqmodel.weight_loader import Placement
from gptqmodel_torch.ernie5_5 import ErnieCache, ErnieDraftCache
from gptqmodel_torch.ernie5_5.layers import PackedFP8Linear


FIXTURES = Path(__file__).parent / "fixtures" / "cleanroom" / "ernie5_5"


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    torch.set_num_threads(1)


@pytest.fixture(scope="module")
def loaded_model():
    wrapper = GPTQModel.load(str(FIXTURES / "1"), placement=PlacementConfig(device="cpu"), backend="torch")
    wrapper.model.eval()
    return wrapper


def _copy_checkpoint(tmp_path):
    destination = tmp_path / "checkpoint"
    shutil.copytree(FIXTURES / "1", destination)
    return destination


def _write_index(path, mutate):
    index_path = path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    mutate(index)
    index_path.write_text(json.dumps(index), encoding="utf-8")


def test_config_release_defaults_and_round_trip():
    config = Ernie5_5Config()
    assert config.model_type == "ernie5_5_moe"
    assert config.architectures == ["Ernie5_5_MoeForCausalLM"]
    assert tuple(config.compress_ratios) == (128, 128, 128, 128, 128, 128, 128, -2, 128, 128, 128, 128, 128, 128, -2, 128, 128, 128, 128, 128, 128, -2, 128, 128, 128, 128, 128, 128, -2, 128, 128, 128, 128, 128, 128, -2, 128, 128, 128, 128, 128, 128, -2)
    assert len(config.compress_ratios) == 43
    assert [i for i, value in enumerate(config.compress_ratios) if value == -2] == [
        7, 14, 21, 28, 35, 42
    ]
    assert config.hybrid_mla_num_attention_heads == 64
    assert config.hybrid_mla_num_key_value_heads == 64
    assert config.hybrid_mla_q_lora_rank == 1024
    assert config.hybrid_mla_kv_lora_rank == 512
    assert config.hybrid_mla_qk_nope_head_dim == 192
    assert config.hybrid_mla_qk_rope_head_dim == 64
    assert config.hybrid_mla_v_head_dim == 256
    assert config.dspark_n_routed_experts == 0
    assert config.dspark_num_experts_per_tok == 0
    assert config.rope_yarn_factor == 16.0
    assert config.rope_yarn_beta_fast == 32.0
    assert config.rope_yarn_beta_slow == 1.0
    assert config.rope_yarn_original_max_position_embeddings == 65536.0
    assert config.rope_parameters["type"] == "yarn"
    assert config.rope_parameters["rope_type"] == "yarn"
    restored = Ernie5_5Config.from_dict(config.to_dict())
    assert restored.to_dict() == config.to_dict()

    release = json.loads((FIXTURES / "1" / "config.json").read_text(encoding="utf-8"))
    from_release = Ernie5_5Config.from_dict(release)
    assert from_release.model_type == "ernie5_5_moe"
    assert tuple(from_release.compress_ratios) == (128, -2, 128)
    assert from_release.rope_scaling["factor"] == 16
    assert from_release.dspark_target_layer_ids == [1, 2]


def test_config_normalizes_and_rejects_invalid_geometry():
    base = Ernie5_5Config().to_dict()
    inherited = Ernie5_5Config.from_dict(
        {
            **base,
            "num_attention_heads": 8,
            "hybrid_mla_num_attention_heads": None,
            "hybrid_mla_num_key_value_heads": None,
            "hybrid_mla_q_lora_rank": None,
            "hybrid_mla_kv_lora_rank": None,
            "hybrid_mla_qk_nope_head_dim": None,
            "hybrid_mla_qk_rope_head_dim": None,
            "hybrid_mla_v_head_dim": None,
        }
    )
    assert inherited.hybrid_mla_num_attention_heads == 8
    assert inherited.hybrid_mla_num_key_value_heads == 8
    assert inherited.hybrid_mla_q_lora_rank == inherited.q_lora_rank
    assert inherited.hybrid_mla_kv_lora_rank == inherited.kv_lora_rank
    assert inherited.hybrid_mla_qk_nope_head_dim == inherited.qk_nope_head_dim
    assert inherited.hybrid_mla_qk_rope_head_dim == inherited.qk_rope_head_dim
    assert inherited.hybrid_mla_v_head_dim == inherited.v_head_dim

    invalid = [
        {"num_key_value_heads": 2},
        {"hybrid_mla_num_key_value_heads": 32},
        {"o_groups": 3},
        {"qk_nope_head_dim": 447},
        {"qk_rope_head_dim": 63},
        {"qk_pos_emb_head_dim": 63},
        {"index_head_dim": 100},
        {"moe_latent_size": 30},
        {"n_shared_experts": 2},
        {"scoring_func": "softmax"},
        {"norm_topk_prob": False},
        {"attention_bias": True},
        {"tie_word_embeddings": True},
        {"moe_layer_freq": 2},
        {"enable_hyper_connections": False},
        {"hybrid_mla_qk_rope_head_dim": 256},
        {"activation_situ_beta": float("inf")},
        {"num_experts_per_tok": 0},
        {"num_experts_per_tok": 513},
        {"hc_mult": 1},
        {"hc_sinkhorn_iters": 0},
        {"moe_layer_freq": 0},
        {"compress_ratios": [128, 128]},
        {"compress_ratios": [128, 64, 128]},
        {"first_k_dense_replace": 44},
        {"dspark_target_layer_ids": [1, 1, 2]},
        {"dspark_target_layer_ids": [1, 43]},
        {"dspark_noise_token_id": 300000},
        {"dspark_block_size": 0},
        {"dspark_markov_rank": 0},
        {"dspark_n_routed_experts": -1},
        {"rms_norm_eps": 0.0},
            {"rope_parameters": {"factor": 0}},
            {"rope_parameters": {"type": "linear"}},
            {"rope_parameters": {"rope_type": "linear"}},
            {"moe_intermediate_size": 30},
    ]
    for changes in invalid:
        with pytest.raises(ValueError):
            Ernie5_5Config.from_dict({**base, **changes})


@pytest.mark.parametrize(
    ("path", "output_dtype"),
    [
        ("layers.0.self_attn.wq_a", torch.bfloat16),
        ("layers.1.mlp.experts.0.gate", torch.float32),
    ],
)
def test_published_projection_locks_forward_dtype(loaded_model, path, output_dtype):
    projection = loaded_model.model.get_submodule(path)
    x = torch.ones(1, projection.in_features, dtype=torch.bfloat16)
    expected = projection(x)
    assert expected.dtype == output_dtype
    with pytest.raises(RuntimeError, match="forward received torch.float32"):
        projection(x.float())
    with pytest.raises(RuntimeError, match="after the module's first forward"):
        projection.float()
    torch.testing.assert_close(projection(x), expected, atol=0, rtol=0)


def test_grouped_fp8_quantizes_each_input_group_independently():
    projection = PackedFP8Linear(32, 2, groups=2)
    weight = torch.zeros(2, 32)
    weight[:, 0] = 1
    projection.weight.copy_(weight.to(torch.float8_e4m3fn))
    projection.scale.view(torch.uint8).fill_(127)
    x = torch.zeros(1, 64, dtype=torch.bfloat16)
    x[0, 0] = 2**-10
    x[0, 32] = 2**10
    torch.testing.assert_close(projection(x), x[:, [0, 32]], atol=0, rtol=0)


def test_mla_cache_keeps_keys_and_values_in_latent_space(loaded_model):
    model = loaded_model.model
    attn = model.layers[1].self_attn
    prompt = torch.tensor([[4, 7, 8, 9, 11, 12, 21, 20]])
    expanded_shapes = []
    handle = attn.wkv_b.register_forward_hook(
        lambda _module, _args, output: expanded_shapes.append(tuple(output.shape))
    )
    try:
        prefix = model(input_ids=prompt[:, :-1], use_cache=True)
        resumed = model(input_ids=prompt[:, -1:], cache=prefix.cache, use_cache=True)
    finally:
        handle.remove()
    full = model(input_ids=prompt, use_cache=False)
    torch.testing.assert_close(resumed.logits, full.logits[:, -1:], atol=1e-5, rtol=1e-5)
    assert not expanded_shapes
    with pytest.raises(RuntimeError, match="after the module's first forward"):
        attn.wkv_b.float()


def test_base_cache_transitions(loaded_model):
    model = loaded_model.model
    prompt = torch.tensor([[4, 7, 8, 9, 11, 12]])
    full = model(input_ids=prompt, use_cache=False).logits

    with pytest.raises(ValueError):
        ErnieCache(3, schedule=(128, 64, 128), window=4)
    with pytest.raises(ValueError):
        ErnieCache(3, schedule=(128, 128, 128), window=0)
    with pytest.raises(ValueError):
        ErnieCache(3, schedule=(128, -2), window=4)

    wrong_window = ErnieCache(
        model.config.num_hidden_layers,
        schedule=tuple(model.config.compress_ratios),
        window=8,
    )
    with pytest.raises(ValueError):
        model(input_ids=prompt, cache=wrong_window, use_cache=True)
    wrong_schedule = ErnieCache(
        model.config.num_hidden_layers,
        schedule=(128, 128, 128),
        window=4,
    )
    with pytest.raises(ValueError):
        model(input_ids=prompt, cache=wrong_schedule, use_cache=True)

    cache = ErnieCache(model.config)
    cache.ensure_batch(1)
    with pytest.raises(ValueError):
        model(input_ids=prompt, cache=cache, use_cache=False)
    with pytest.raises(ValueError):
        model(input_ids=prompt, use_cache="yes")
    with pytest.raises(ValueError):
        model(input_ids=prompt, use_cache=True, cache=ErnieDraftCache(model.config))
    first = model(input_ids=prompt[:, :3], cache=cache, use_cache=True)
    second = model(input_ids=prompt[:, 3:], cache=cache, use_cache=True)
    assert cache.row_lengths == [6]
    assert cache.get_seq_length() == 6
    assert cache.get_seq_length(1) == 6
    joined = torch.cat((first.logits, second.logits), dim=1)
    assert (joined - full).abs().max().item() <= 1e-5

    snapshot = cache.snapshot()
    model(input_ids=torch.tensor([[21]]), cache=cache, use_cache=True)
    assert cache.row_lengths == [7]
    cache.restore(snapshot)
    assert cache.row_lengths == [6]
    model(input_ids=torch.tensor([[21]]), cache=cache, use_cache=True)
    assert cache.row_lengths == [7]

    cache.reset()
    assert cache.batch_size is None and cache.row_lengths == []
    cache.ensure_batch(2)
    batch = torch.tensor([[4, 7, 8, 9, 11, 12], [21, 20, 16, 15, 10, 13]])
    model(input_ids=batch, cache=cache, use_cache=True)
    assert cache.row_lengths == [6, 6]
    cache.reorder([0, 0])
    assert cache.batch_size == 2 and cache.row_lengths == [6, 6]
    with pytest.raises(ValueError):
        cache.rollback([3, 6])
    assert cache.row_lengths == [6, 6]
    cache.rollback([5, 6])
    assert cache.row_lengths == [5, 6]
    with pytest.raises(ValueError):
        cache.rollback([4, 6])
    assert cache.row_lengths == [5, 6]
    with pytest.raises(ValueError):
        cache.rollback([4, 7])
    assert cache.row_lengths == [5, 6]

    # Crop removes retained tokens when the needed local history is present.
    crop_cache = ErnieCache(model.config)
    crop_cache.ensure_batch(1)
    model(input_ids=prompt[:, :4], cache=crop_cache, use_cache=True)
    crop_cache.crop(2)
    assert crop_cache.row_lengths == [2]
    crop_cache.crop(10)
    assert crop_cache.row_lengths == [0]

    cache.reset()
    assert cache.batch_size is None
    cache.ensure_batch(1)
    with pytest.raises(IndexError):
        cache.get_seq_length(99)


def test_hca_and_mla_cache_truncation(loaded_model):
    model = loaded_model.model
    long = (torch.arange(1, 131, dtype=torch.long) % 32).unsqueeze(0)
    cache = ErnieCache(model.config)
    cache.ensure_batch(1)
    model(input_ids=long, cache=cache, use_cache=True)
    assert cache.row_lengths == [130]

    hca = cache.layers[0].rows[0]
    assert hca.pending_start == 128
    assert len(hca.summaries) == 1
    assert hca.raw_positions[-1] == 129
    assert len(hca.raw_positions) == 4

    cache.rollback([129])
    hca = cache.layers[0].rows[0]
    mla = cache.layers[1].rows[0]
    assert cache.row_lengths == [129]
    assert len(hca.summaries) == 1
    assert hca.pending_start == 128
    assert hca.pending_values.shape[1] == 1
    assert mla.latent.shape[0] == 129
    assert mla.rotary.shape[0] == 129
    assert mla.index_key.shape[0] == 129

    snapshot = cache.snapshot()
    with pytest.raises(ValueError):
        cache.rollback([127])
    cache.restore(snapshot)
    assert cache.row_lengths[0] == 129
    assert cache.layers[0].rows[0].pending_values.shape[1] == 1


def test_draft_cache_commit_discard_reorder_rollback(loaded_model):
    model = loaded_model.model
    prompt = torch.tensor([[4, 7, 8, 9, 11, 12]])
    features = model(input_ids=prompt, use_cache=False, output_mtp_features=True).mtp_features
    cache = ErnieDraftCache(model.config)
    cache.ensure_batch(1)
    ids, logits, confidence = model.forward_spec(
        prompt[:, -1], features, cache=cache, temperature=0.0
    )
    assert ids.shape == (1, model.config.dspark_block_size)
    assert logits.shape == (1, model.config.dspark_block_size, model.config.vocab_size)
    assert confidence.shape == (1, model.config.dspark_block_size)
    assert cache.rows[0].pending_ids is not None
    assert cache.rows[0].context_positions == [0, 1, 2, 3, 4, 5]

    with pytest.raises(ValueError):
        model.forward_spec(prompt[:, -1], features, cache=cache, temperature=0.0)

    with pytest.raises(ValueError):
        cache.commit([-1])
    assert cache.rows[0].pending_ids is not None
    with pytest.raises(ValueError):
        cache.commit([model.config.dspark_block_size + 1])
    cache.commit([2])
    assert cache.rows[0].pending_ids is None
    with pytest.raises(ValueError):
        cache.commit([0])
    cache.discard()

    batch_cache = ErnieDraftCache(model.config)
    anchors = torch.tensor([12, 12])
    batch_features = features.expand(2, -1, -1)
    with pytest.raises(ValueError, match="main_hidden"):
        model.forward_spec(anchors[:1], features[:, :, :-1], cache=batch_cache)
    assert batch_cache.batch_size is None and batch_cache.rows == []
    model.forward_spec(anchors, batch_features, cache=batch_cache, temperature=0.0)
    batch_cache.commit([2, 3])
    batch_cache.reorder([0, 0])
    assert batch_cache.batch_size == 2
    assert batch_cache.rows[0].context_positions == batch_cache.rows[1].context_positions
    assert batch_cache.rows[0] is not batch_cache.rows[1]
    batch_cache.rollback([3, 5])
    assert batch_cache.rows[0].context_positions == [0, 1, 2]
    assert batch_cache.rows[1].context_positions == [0, 1, 2, 3, 4]
    assert batch_cache.row(0).context.shape[0] == 3
    assert batch_cache.rows[1].context.shape[0] == 5
    with pytest.raises(ValueError):
        batch_cache.rollback([9, 5])
    with pytest.raises(ValueError):
        batch_cache.reorder([5, 0])
    batch_cache.reset()
    assert batch_cache.batch_size is None and batch_cache.rows == []


def test_draft_forward_validation_and_queries(loaded_model, monkeypatch):
    model = loaded_model.model
    prompt = torch.tensor([[4, 7, 8, 9, 11, 12]])
    features = model(input_ids=prompt, use_cache=False, output_mtp_features=True).mtp_features
    cache = ErnieDraftCache(model.config)
    cache.ensure_batch(2)
    assert cache.row(0) is cache.rows[0]
    cache.reset()
    block = model.config.dspark_block_size

    with pytest.raises(ValueError):
        model.forward_spec(prompt[:, -1], features, cache=None, temperature=0.0)
    with pytest.raises(ValueError):
        model.forward_spec(prompt[:, -1], features, cache=cache, temperature=-1.0)
    with pytest.raises(ValueError):
        model.forward_spec(prompt[:, -1], features, cache=cache, temperature=float("nan"))
    with pytest.raises(ValueError):
        model.forward_spec(prompt[:, -1], features, cache=cache, start_pos=-1)
    with pytest.raises(ValueError):
        model.forward_spec(prompt[:, -1], features, cache=cache, start_pos=[0, 0])
    with pytest.raises(ValueError):
        model.forward_spec(
            prompt[:, -1], features, cache=ErnieDraftCache(), temperature=0.0
        )
    with pytest.raises(ValueError):
        model.forward_spec(prompt[:, -1], features[:, :, :-1], cache=cache, temperature=0.0)
    with pytest.raises(ValueError):
        model.forward_spec(
            prompt[:, -1],
            features,
            cache=cache,
            queries=torch.zeros((1, block + 1), dtype=torch.long),
        )

    queries = torch.full((1, block), int(model.config.dspark_noise_token_id), dtype=torch.long)
    queries[0, 0] = 12
    ids, logits, confidence = model.forward_spec(
        queries=queries,
        main_hidden=features,
        start_pos=[0],
        cache=cache,
        temperature=0.5,
    )
    assert ids.shape == (1, block)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert torch.isfinite(confidence).all()
    assert ((confidence >= 0) & (confidence <= 1)).all()
    cache.commit([0])
    before = list(cache.rows[0].context_positions)
    model.forward_spec(
        queries=queries,
        main_hidden=None,
        start_pos=0,
        cache=cache,
        temperature=0.0,
    )
    assert cache.rows[0].context_positions == before
    cache.discard()
    model.forward_spec(
        queries=queries,
        main_hidden=[features[0]],
        start_pos=6,
        cache=cache,
        temperature=0.0,
    )
    assert cache.rows[0].context_positions == list(range(12))
    cache.commit([0])
    monkeypatch.setattr(model, "mtp", None)
    with pytest.raises(ValueError):
        model.forward_spec(
            prompt[:, -1],
            features,
            cache=ErnieDraftCache(model.config),
            temperature=0.0,
        )


def test_projection_gptq_selection_and_failure_preservation(tmp_path, monkeypatch):
    calibration = CalibrationConfig(dataset=[[4, 7, 8, 9, 11, 12]], min_length=0)
    config = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        act_group_aware=False,
        offload=OffloadConfig(enabled=False),
    )
    wrapper = GPTQModel.load(
        str(FIXTURES / "2"), quantization=config, placement=PlacementConfig(device="cpu"), backend="torch"
    )
    for path in (
        "layers.0.self_attn.gate",
        "layers.0.self_attn.indexer.wq_b",
        "layers.0.self_attn.compressor.wkv",
        "layers.0.mlp.router.weight",
        "mtp.layers.0.self_attn.wq_a",
    ):
        with pytest.raises(ValueError):
            wrapper.quantize(calibration=calibration, projections=[path])
    with pytest.raises(ValueError):
        wrapper.quantize(
            calibration=calibration,
            projections=["layers.0.self_attn.wq_a", "layers.0.self_attn.wq_z"],
        )
    with pytest.raises(ValueError):
        wrapper.quantize(
            calibration=calibration,
            projections=["layers.0.self_attn.wq_a", "layers.0.self_vent_attn.wq_a"],
        )

    path = "layers.0.self_vent_attn.wq_a".replace("self_vent_attn", "self_attn")
    original = wrapper.model.get_submodule(path)
    original_state = {k: v.clone() for k, v in original.state_dict().items()}

    def explode(*args, **kwargs):
        raise RuntimeError("calibration failure")

    import gptqmodel.models.ports.ernie5_5.gptq as gptq_module

    monkeypatch.setattr(gptq_module, "_quantize_projection", explode)
    with pytest.raises(RuntimeError, match="calibration failure"):
        wrapper.quantize(calibration=calibration, projections=[path])
    assert wrapper.quantized is False
    assert wrapper.model.get_submodule(path) is original
    for name, value in original.state_dict().items():
        assert torch.equal(value, original_state[name])
    assert wrapper.model.config.gptqmodel_ernie_projections == {}


def test_awq_rejection():
    awq = QuantizeConfig(
        method=METHOD.AWQ, format=FORMAT.GEMM, group_size=32, offload=OffloadConfig(enabled=False)
    )
    with pytest.raises(ValueError):
        GPTQModel.load(
            str(FIXTURES / "2"), quantization=awq, placement=PlacementConfig(device="cpu"), backend="torch"
        )


def test_checkpoint_ingress_rejections(tmp_path):
    # Missing tensor
    checkpoint = _copy_checkpoint(tmp_path / "missing")
    _write_index(checkpoint, lambda idx: idx["weight_map"].pop("model.norm.weight"))
    with pytest.raises(ValueError):
        GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu"), backend="torch")

    # Unexpected tensor
    checkpoint = _copy_checkpoint(tmp_path / "unexpected")
    _write_index(
        checkpoint,
        lambda idx: idx["weight_map"].__setitem__("bogus.tensor", "main.safetensors"),
    )
    with pytest.raises(ValueError):
        GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu"), backend="torch")

    # Duplicate owner (release + canonical alias)
    checkpoint = _copy_checkpoint(tmp_path / "duplicate")
    _write_index(
        checkpoint,
        lambda idx: idx["weight_map"].__setitem__(
            "token_embedding.weight", "main.safetensors"
        ),
    )
    with pytest.raises(ValueError):
        GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu"), backend="torch")

    # Partial alpha triple
    checkpoint = _copy_checkpoint(tmp_path / "partial")
    _write_index(
        checkpoint,
        lambda idx: idx["weight_map"].pop(
            "model.layers.0.self_attention_hyper_connection.alpha_res"
        ),
    )
    with pytest.raises(ValueError):
        GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu"), backend="torch")

    # Mixed merged and separate scales
    checkpoint = _copy_checkpoint(tmp_path / "mixed")
    _write_index(
        checkpoint,
        lambda idx: idx["weight_map"].__setitem__(
            "layers.0.attn_hc.scale", "main.safetensors"
        ),
    )
    with pytest.raises(ValueError):
        GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu"), backend="torch")

    # Unsafe shard name
    checkpoint = _copy_checkpoint(tmp_path / "unsafe")
    def _unsafe(idx):
        key = next(iter(idx["weight_map"]))
        idx["weight_map"][key] = "../main.safetensors"
    _write_index(checkpoint, _unsafe)
    with pytest.raises(ValueError):
        GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu"), backend="torch")

    # Invalid UE8M0 code
    checkpoint = _copy_checkpoint(tmp_path / "code")
    shard = checkpoint / "main.safetensors"
    tensors = load_file(str(shard))
    scale = tensors["model.layers.0.self_attn.linear_q_down_proj.weight_scale_inv"]
    scale.view(torch.uint8)[0, 0] = 255
    save_file(tensors, str(shard))
    with pytest.raises(ValueError):
        GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu"), backend="torch")

    # Wrong shape
    checkpoint = _copy_checkpoint(Path(tmp_path) / "shape")
    shard = checkpoint / "main.safetensors"
    tensors = load_file(str(shard))
    key = "model.layers.0.input_layernorm.weight"
    tensors[key] = tensors[key][:-1]
    save_file(tensors, str(shard))
    with pytest.raises(ValueError):
        GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu"), backend="torch")

    # Unsupported source quantization format
    checkpoint = _copy_checkpoint(tmp_path / "format")
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["quantization_config"]["quant_method"] = "awq"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError):
        GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu"), backend="torch")

    # FP32 compute is rejected
    with pytest.raises(ValueError):
        GPTQModel.load(
            str(FIXTURES / "1"), placement=PlacementConfig(device="cpu"), backend="torch", dtypes=DtypeConfig(compute=torch.float32)
        )


def test_saved_checkpoint_resumes_cached_decoding(tmp_path):
    source = GPTQModel.load(src=FIXTURES / "2", placement=PlacementConfig(device="cpu"), backend="torch")
    prompt = torch.tensor([[4, 7, 8, 9, 11, 12]])
    expected = source.model(input_ids=prompt, use_cache=False).logits[:, -1:]
    dst = tmp_path / "saved"
    source.save(dst=dst)
    restored = GPTQModel.load(src=dst, placement=PlacementConfig(device="cpu"), backend="torch")
    prefix = restored.model(input_ids=prompt[:, :-1], use_cache=True)
    assert prefix.cache is not None
    resumed = restored.model(input_ids=prompt[:, -1:], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(resumed.logits, expected)


def test_save_rejects_occupied_destination(tmp_path, loaded_model):
    destination = tmp_path / "occupied"
    destination.mkdir()
    (destination / "existing.txt").write_text("occupied", encoding="utf-8")
    with pytest.raises(ValueError):
        loaded_model.save(dst=destination)


def test_forward_masks_suffix_and_embeddings(loaded_model):
    model = loaded_model.model
    prompt = torch.tensor([[4, 7, 8, 9, 11, 12]])
    full = model(input_ids=prompt, use_cache=False).logits

    assert model.get_input_embeddings() is model.token_embedding
    assert model.get_output_embeddings() is model.lm_head
    assert not model.is_calibrating()
    with model.calibration():
        assert model.is_calibrating()
    assert not model.is_calibrating()

    embeds = model.token_embedding(prompt)
    embedded = model(inputs_embeds=embeds, use_cache=False).logits
    assert (embedded - full).abs().max().item() <= 1e-5
    with pytest.raises(ValueError):
        model(input_ids=prompt, inputs_embeds=embeds, use_cache=False)
    with pytest.raises(ValueError):
        model(use_cache=False)
    with pytest.raises(ValueError):
        model(input_ids=torch.tensor([[model.config.vocab_size]]), use_cache=False)

    suffix = model(input_ids=prompt, use_cache=False, logits_to_keep=2).logits
    assert suffix.shape == (1, 2, model.config.vocab_size)
    assert (suffix - full[:, -2:]).abs().max().item() <= 1e-5
    capped = model(input_ids=prompt, use_cache=False, logits_to_keep=99).logits
    assert torch.equal(capped, full)
    with pytest.raises(ValueError):
        model(input_ids=prompt, use_cache=False, logits_to_keep=-1)
    with pytest.raises(ValueError):
        model(input_ids=prompt, use_cache=False, logits_to_keep=True)

    mask = torch.tensor([[9, 0, 1, 1, 1, 1, 0]])
    padded = model(input_ids=prompt, attention_mask=mask, use_cache=False).logits
    compact = model(
        input_ids=torch.tensor([[7, 8, 9, 11]]), use_cache=False
    ).logits
    assert torch.equal(padded[:, 0], torch.zeros_like(padded[:, 0]))
    assert torch.equal(padded[:, -1], torch.zeros_like(padded[:, -1]))
    assert (padded[:, 1:5] - compact).abs().max().item() <= 1e-5

    gap_mask = torch.tensor([[9, 0, 1, 0, 1, 1, 1]])
    gap_output = model(input_ids=prompt, attention_mask=gap_mask, use_cache=False).logits
    gap_compact = model(input_ids=torch.tensor([[7, 9, 11, 12]]), use_cache=False).logits
    assert torch.equal(gap_output[:, 0], torch.zeros_like(gap_output[:, 0]))
    assert torch.equal(gap_output[:, 2], torch.zeros_like(gap_output[:, 2]))
    assert (gap_output[:, 1] - gap_compact[:, 0]).abs().max().item() <= 1e-5
    assert (gap_output[:, 3:5] - gap_compact[:, 1:3]).abs().max().item() <= 1e-5
    assert (gap_output[:, 5] - gap_compact[:, 3]).abs().max().item() <= 1e-5

    with pytest.raises(ValueError):
        model(
            input_ids=prompt,
            attention_mask=torch.ones((1, 5), dtype=torch.bool),
            use_cache=False,
        )
    with pytest.raises(ValueError):
        model(input_ids=prompt, attention_mask=torch.ones((2, 7)), use_cache=False)

    masked_suffix = model(
        input_ids=prompt, attention_mask=mask, use_cache=False, logits_to_keep=1
    ).logits
    assert torch.equal(masked_suffix, torch.zeros_like(masked_suffix))

    cache = ErnieCache(model.config)
    cache.ensure_batch(1)
    all_masked = model(
        input_ids=prompt,
        attention_mask=torch.zeros_like(mask[:, :6]),
        cache=cache,
        use_cache=True,
    )
    assert cache.row_lengths == [0]
    assert torch.equal(all_masked.logits, torch.zeros_like(all_masked.logits))


def test_canonical_checkpoint_save_and_reload(tmp_path):
    source = GPTQModel.load(
        str(FIXTURES / "1"), placement=PlacementConfig(device="cpu"), backend="torch"
    )
    prompt = torch.tensor([[4, 7, 8, 9, 11, 12]])
    with torch.no_grad():
        source.model.token_embedding.weight[4].zero_()
    expected = source.model(input_ids=prompt, use_cache=False).logits

    destination = tmp_path / "saved"
    destination.mkdir()
    source.save(str(destination))
    index = json.loads(
        (destination / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    keys = set(index["weight_map"])
    assert "token_embedding.weight" in keys
    assert "final_layernorm.weight" in keys
    assert "layers.0.self_attn.wq_a.weight" in keys
    assert "mtp.feature_projection.scale" in keys
    assert not any(key.startswith("model.") for key in keys)
    config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
    assert "auto_map" not in config
    assert (destination / "tokenizer.json").is_file()
    assert (destination / "generation_config.json").is_file()
    generation = json.loads(
        (destination / "generation_config.json").read_text(encoding="utf-8")
    )
    assert generation["do_sample"] is True
    assert generation["temperature"] == 1.0
    assert generation["top_p"] == 0.95
    assert generation["top_k"] == 0
    assert generation["eos_token_id"] == 2
    assert generation["bos_token_id"] == 1
    assert generation["pad_token_id"] == 0
    tokenizer_config = json.loads(
        (destination / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    assert "auto_map" not in tokenizer_config

    reloaded = GPTQModel.load(str(destination), placement=PlacementConfig(device="cpu"), backend="torch")
    assert torch.equal(reloaded.model.token_embedding.weight, source.model.token_embedding.weight)
    actual = reloaded.model(input_ids=prompt, use_cache=False).logits
    assert (actual - expected).abs().max().item() <= 1e-5
    assert reloaded.tokenizer.encode("t4") == [4]


def test_legacy_checkpoint_root_names(tmp_path, loaded_model):
    checkpoint = _copy_checkpoint(tmp_path)
    shard = checkpoint / "main.safetensors"
    tensors = load_file(str(shard))
    aliases = {
        "model.embed_tokens.weight": "embed.weight",
        "model.norm.weight": "norm.weight",
        "lm_head.weight": "head.weight",
    }
    for source, alias in aliases.items():
        tensors[alias] = tensors.pop(source)
    save_file(tensors, str(shard))

    def rename(index):
        for source, alias in aliases.items():
            index["weight_map"][alias] = index["weight_map"].pop(source)

    _write_index(checkpoint, rename)
    model = GPTQModel.load(checkpoint, placement=PlacementConfig(device="cpu"), backend="torch").model
    prompt = torch.tensor([[4, 7, 8, 9]])
    expected = loaded_model.model(input_ids=prompt, use_cache=False).logits
    torch.testing.assert_close(model(input_ids=prompt, use_cache=False).logits, expected, atol=0, rtol=0)


def test_budget_placement_and_insufficient_budget():
    expected = load_file(str(FIXTURES / "1_expected.safetensors"))["full"]
    wrapper = GPTQModel.load(
        str(FIXTURES / "1"),
        placement=PlacementConfig(device="cpu", plan=Placement.budget({"cpu": "1GiB"})),
        backend="torch",
    )
    assert set(wrapper.model.hf_device_map.values()) == {"cpu"}
    assert all(f"mtp.layers.{i}" in wrapper.model.hf_device_map for i in range(2))
    actual = wrapper.model(
        input_ids=torch.tensor([[4, 7, 8, 9, 11, 12]]), use_cache=False
    ).logits
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="matches no module or tensor"):
        GPTQModel.load(
            FIXTURES / "1",
            backend="torch",
            placement=PlacementConfig(plan=Placement({"": "cpu", "mtp.layers.20": "cpu"})),
        )

    with pytest.raises(ValueError):
        GPTQModel.load(
            str(FIXTURES / "1"),
            placement=PlacementConfig(device="cpu", plan=Placement.budget({"cpu": 1024})),
            backend="torch",
        )


def test_auto_map_is_ignored_and_architectures_select_definition(tmp_path):
    checkpoint = _copy_checkpoint(tmp_path)
    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.pop("model_type")
    config["auto_map"] = {
        "AutoConfig": "excluded.Config",
        "AutoModel": "excluded.Model",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    tokenizer_path = checkpoint / "tokenizer_config.json"
    tokenizer_config = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    tokenizer_config["auto_map"] = {"AutoTokenizer": ["excluded.Tokenizer", None]}
    tokenizer_path.write_text(json.dumps(tokenizer_config), encoding="utf-8")

    wrapper = GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu"), backend="torch")
    assert wrapper.model.config.model_type == "ernie5_5_moe"
    assert wrapper.tokenizer.encode("t4") == [4]
    expected = load_file(str(FIXTURES / "1_expected.safetensors"))["full"]
    actual = wrapper.model(
        input_ids=torch.tensor([[4, 7, 8, 9, 11, 12]]), use_cache=False
    ).logits
    assert (actual - expected).abs().max().item() == 0.0
    destination = tmp_path / "saved"
    wrapper.save(str(destination))
    saved_config = json.loads(
        (destination / "config.json").read_text(encoding="utf-8")
    )
    saved_tokenizer = json.loads(
        (destination / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    assert "auto_map" not in saved_config
    assert "auto_map" not in saved_tokenizer


def test_tokenizer_backend_and_explicit_tokenizer():
    source = GPTQModel.load(
        str(FIXTURES / "1"), placement=PlacementConfig(device="cpu"), backend="torch"
    )
    assert type(source.tokenizer).__name__ == "TokenizersBackend"
    assert source.tokenizer.encode("t4") == [4]
    explicit = GPTQModel.load(
        str(FIXTURES / "2"),
        placement=PlacementConfig(device="cpu"),
        backend="torch",
        tokenizer=source.tokenizer,
    )
    assert type(explicit.tokenizer).__name__ == "TokenizersBackend"
    assert explicit.tokenizer.encode("t4") == [4]


def test_definition_rejections():
    with pytest.raises(ValueError, match="fused"):
        GPTQModel.load(
            str(FIXTURES / "1"),
            placement=PlacementConfig(device="cpu"),
            backend="torch",
            fuse=True,
        )
    with pytest.raises(ValueError, match="module tree"):
        GPTQModel.load(
            str(FIXTURES / "1"),
            placement=PlacementConfig(device="cpu"),
            backend="torch",
            module_tree=[],
        )
    with pytest.raises(ValueError, match="module tree"):
        GPTQModel.load(
            str(FIXTURES / "1"),
            placement=PlacementConfig(device="cpu"),
            backend=BACKEND.MARLIN,
        )
    from gptqmodel.adapter.adapter import Lora

    with pytest.raises(ValueError, match="adapters"):
        GPTQModel.load(
            str(FIXTURES / "1"),
            placement=PlacementConfig(device="cpu"),
            backend="torch",
            adapter=Lora(rank=2, path="adapter"),
        )
    with pytest.raises(ValueError, match="default load profile"):
        Ernie5_5QModel._load_source(
            str(FIXTURES / "1"), profile=PROFILE.FAST
        )


def test_projection_gptq_grouped_dynamic_and_exercise(tmp_path, monkeypatch):
    calibration_rows = [[4, 7, 8, 9, 11, 12], [21, 20, 16, 15, 10, 13]]
    calibration = CalibrationConfig(dataset=calibration_rows, min_length=0)

    def config(**extra):
        return QuantizeConfig(
            bits=4,
            group_size=32,
            desc_act=False,
            act_group_aware=False,
            offload=OffloadConfig(enabled=False),
            **extra,
        )

    wrapper = GPTQModel.load(
        str(FIXTURES / "2"),
        quantization=config(),
        placement=PlacementConfig(device="cpu"),
        backend="torch",
    )
    wrapper.quantize(
        calibration=calibration,
        projections=["layers.0.self_attn.wo_a"],
    )
    grouped = wrapper.model.get_submodule("layers.0.self_attn.wo_a")
    assert isinstance(grouped, ErnieGPTQLinear)
    assert grouped.groups == 2
    assert grouped.node_name == "wo_a"
    assert grouped.node_path == ".text.layer.0.self_attn.wo_a"
    spec = {
        "bits": 4,
        "group_size": 32,
        "sym": True,
        "desc_act": False,
        "pack_dtype": "int32",
    }
    assert wrapper.model.config.gptqmodel_ernie_projections == {
        "layers.0.self_attn.wo_a": spec
    }
    ids = torch.tensor(calibration_rows)
    logits = wrapper.model(input_ids=ids, use_cache=False).logits
    assert torch.isfinite(logits).all()
    destination = tmp_path / "grouped"
    wrapper.save(str(destination))
    reloaded = GPTQModel.load(
        str(destination), placement=PlacementConfig(device="cpu"), backend="torch"
    ).model.eval()
    reloaded_logits = reloaded(input_ids=ids, use_cache=False).logits
    assert (reloaded_logits - logits).abs().max().item() <= 1e-5
    x = torch.ones(1, grouped.in_features * grouped.groups, dtype=torch.bfloat16)
    for projection in (grouped, reloaded.layers[0].self_attn.wo_a):
        assert projection.node_path == ".text.layer.0.self_attn.wo_a"
        expected = projection(x)
        with pytest.raises(RuntimeError, match="forward received torch.float32"):
            projection(x.float())
        with pytest.raises(RuntimeError, match="after the module's first forward"):
            projection.float()
        torch.testing.assert_close(projection(x), expected, atol=0, rtol=0)

    duplicate = GPTQModel.load(
        str(FIXTURES / "2"),
        quantization=config(),
        placement=PlacementConfig(device="cpu"),
        backend="torch",
    )
    with pytest.raises(ValueError, match="unique"):
        duplicate.quantize(
            calibration=calibration,
            projections=["layers.0.self_attn.wq_a", "layers.0.self_attn.wq_a"],
        )

    excluded = GPTQModel.load(
        str(FIXTURES / "2"),
        quantization=config(
            dynamic={r"-:^layers\.0\.self_attn\.wq_a$": {}}
        ),
        placement=PlacementConfig(device="cpu"),
        backend="torch",
    )
    excluded.quantize(
        calibration=calibration,
        projections=["layers.0.self_attn.wq_a", "layers.1.self_attn.wkv_b"],
    )
    assert set(excluded.model.config.gptqmodel_ernie_projections) == {
        "layers.1.self_attn.wkv_b"
    }

    all_excluded = GPTQModel.load(
        str(FIXTURES / "2"),
        quantization=config(
            dynamic={r"-:^layers\.0\.self_attn\.wq_a$": {}}
        ),
        placement=PlacementConfig(device="cpu"),
        backend="torch",
    )
    with pytest.raises(ValueError, match="No ERNIE projections matched"):
        all_excluded.quantize(
            calibration=calibration, projections=["layers.0.self_attn.wq_a"]
        )

    import gptqmodel.models.ports.ernie5_5.gptq as gptq_module

    unexercised = GPTQModel.load(
        str(FIXTURES / "2"),
        quantization=config(),
        placement=PlacementConfig(device="cpu"),
        backend="torch",
    )
    original = unexercised.model.get_submodule("layers.0.self_attn.wq_a")
    monkeypatch.setattr(
        gptq_module, "prepare_calibration_dataset_once", lambda *args, **kwargs: []
    )
    with pytest.raises(ValueError, match="exercise"):
        unexercised.quantize(
            calibration=calibration, projections=["layers.0.self_attn.wq_a"]
        )
    assert unexercised.quantized is False
    assert unexercised.model.get_submodule("layers.0.self_attn.wq_a") is original
    assert unexercised.model.config.gptqmodel_ernie_projections == {}


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two accelerator devices")
def test_multi_device_forward_draft_and_generate():
    expected = load_file(str(FIXTURES / "1_expected.safetensors"))
    inputs = load_file(str(FIXTURES / "1_inputs.safetensors"))
    wrapper = GPTQModel.load(
        str(FIXTURES / "1"),
        placement=PlacementConfig(device="cuda:0", plan=Placement.budget({"cuda:0": "70KiB", "cuda:1": "1GiB"})),
        backend="torch",
    )
    model = wrapper.model
    assert len(set(model.hf_device_map.values())) >= 2
    assert all(value.startswith("cuda") for value in model.hf_device_map.values())
    embedding_device = model.token_embedding.weight.device
    output = model(
        input_ids=inputs["prompt"],
        use_cache=False,
        output_mtp_features=True,
    )
    assert output.logits.device == embedding_device
    assert (output.logits.cpu() - expected["full"]).abs().max().item() <= 1e-5
    assert (output.mtp_features.cpu() - expected["features"]).abs().max().item() <= 1e-5

    draft_cache = ErnieDraftCache(model.config)
    draft_ids, draft_logits, confidence = model.forward_spec(
        inputs["prompt"][:, -1],
        output.mtp_features,
        cache=draft_cache,
        temperature=0.0,
    )
    assert torch.equal(draft_ids.cpu(), expected["draft_ids"])
    assert draft_logits.device == embedding_device
    assert (draft_logits.cpu() - expected["draft_logits"]).abs().max().item() <= 1e-5
    assert (confidence.cpu() - expected["confidence"]).abs().max().item() <= 1e-6

    torch.manual_seed(456)
    generated = model.generate(
        input_ids=inputs["prompt"],
        max_new_tokens=4,
        do_sample=False,
        use_cache=True,
    )
    assert torch.equal(generated.cpu(), expected["generate_True_False"])

    auto = GPTQModel.load(
        str(FIXTURES / "1"),
        placement=PlacementConfig(device="cuda:0", plan=Placement({"": "accel"})),
        backend="torch",
    )
    auto_output = auto.model(
        input_ids=inputs["prompt"],
        use_cache=False,
        output_mtp_features=True,
    )
    assert auto_output.logits.device == auto.model.token_embedding.weight.device
    assert (auto_output.logits.cpu() - expected["full"]).abs().max().item() <= 1e-5
    auto_cache = ErnieDraftCache(auto.model.config)
    auto_ids, auto_logits, auto_confidence = auto.model.forward_spec(
        inputs["prompt"][:, -1],
        auto_output.mtp_features,
        cache=auto_cache,
        temperature=0.0,
    )
    assert torch.equal(auto_ids.cpu(), expected["draft_ids"])
    assert auto_logits.device == auto.model.token_embedding.weight.device
    assert (auto_logits.cpu() - expected["draft_logits"]).abs().max().item() <= 1e-5
    assert (
        auto_confidence.cpu() - expected["confidence"]
    ).abs().max().item() <= 1e-6


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two accelerator devices")
def test_explicit_draft_layer_placement_matches_cpu():
    expected = load_file(str(FIXTURES / "1_expected.safetensors"))
    inputs = load_file(str(FIXTURES / "1_inputs.safetensors"))
    model = GPTQModel.load(
        str(FIXTURES / "1"),
        backend="torch",
        placement=PlacementConfig(plan=Placement({"": "cuda:0", "mtp.layers.1": "cuda:1"})),
    ).model
    assert model.hf_device_map["mtp.layers.0"] == "cuda:0"
    assert model.hf_device_map["mtp.layers.1"] == "cuda:1"
    prompt = inputs["prompt"]
    features = model(input_ids=prompt, use_cache=False, output_mtp_features=True).mtp_features
    draft_ids, logits, confidence = model.forward_spec(
        prompt[:, -1], features, cache=ErnieDraftCache(model.config), temperature=0.0,
    )
    torch.testing.assert_close(draft_ids.cpu(), expected["draft_ids"], atol=0, rtol=0)
    torch.testing.assert_close(logits.cpu(), expected["draft_logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(confidence.cpu(), expected["confidence"], atol=1e-6, rtol=1e-6)


def test_standalone_runtime_without_transformers():
    code = r'''
import sys, importlib.abc

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError("transformers is blocked for standalone execution")
        return None

sys.meta_path.insert(0, BlockTransformers())
import torch
from gptqmodel_torch.ernie5_5 import ErnieCache, StandaloneErnie5_5

torch.set_num_threads(1)
torch.manual_seed(0)
values = dict(
    vocab_size=32, hidden_size=16, num_hidden_layers=2,
    compress_ratios=(128, -2), num_attention_heads=2, head_dim=8,
    qk_nope_head_dim=4, qk_rope_head_dim=4, qk_pos_emb_head_dim=4,
    q_lora_rank=8, kv_lora_rank=8, o_lora_rank=4, o_groups=1,
    intermediate_size=16, moe_intermediate_size=32, moe_latent_size=32,
    n_routed_experts=2, num_experts_per_tok=1, n_shared_experts=1,
    first_k_dense_replace=1, hybrid_mla_num_attention_heads=2,
    hybrid_mla_num_key_value_heads=2, hybrid_mla_q_lora_rank=8,
    hybrid_mla_kv_lora_rank=8, hybrid_mla_qk_nope_head_dim=4,
    hybrid_mla_qk_rope_head_dim=4, hybrid_mla_v_head_dim=8,
    index_n_heads=1, index_head_dim=4, index_topk=2, sliding_window=4,
    hc_mult=2, hc_sinkhorn_iters=2, dspark_target_layer_ids=(),
    dspark_block_size=1, dspark_markov_rank=1, dspark_noise_token_id=0,
    dtype="bfloat16",
)
model = StandaloneErnie5_5(values)
for parameter in model.parameters():
    parameter.data.uniform_(-0.05, 0.05)
for module in model.modules():
    for name, buffer in module.named_buffers(recurse=False):
        if buffer.dtype == torch.float8_e4m3fn:
            buffer.view(torch.uint8).zero_()
        elif buffer.dtype == torch.float8_e8m0fnu:
            buffer.view(torch.uint8).fill_(127)
        elif buffer.dtype == torch.uint8:
            buffer.zero_()
model.eval()
ids = torch.tensor([[1, 2, 3]])
out = model(input_ids=ids, use_cache=False, output_mtp_features=False)
assert out.logits.shape == (1, 3, 32) and out.logits.dtype == torch.float32
assert torch.isfinite(out.logits).all()
cache = ErnieCache(model.config)
cache.ensure_batch(1)
first = model(input_ids=ids[:, :2], cache=cache, use_cache=True)
second = model(input_ids=ids[:, 2:], cache=cache, use_cache=True, logits_to_keep=1)
assert first.logits.shape == (1, 2, 32)
assert second.logits.shape == (1, 1, 32)
assert cache.row_lengths == [3]
assert "transformers" not in sys.modules
print("standalone-ok")
'''
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "standalone-ok" in result.stdout
