# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Synthetic GPTQ and plain-AWQ round trips for the Step-5 text backbone."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.models.ports.step5 import (
    Step5Config,
    Step5ForCausalLM,
    Step5ForConditionalGeneration,
    Step5TextConfig,
    Step5VisionConfig,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig


def _mixed_text_config():
    return Step5TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_attention_groups=1,
        head_dim=8,
        max_seq_len=64,
        max_position_embeddings=64,
        sliding_window=4,
        layer_types=["full_attention", "sliding_attention"],
        rope_theta=[10000.0, 10000.0],
        partial_rotary_factors=[0.5, 0.5],
        swiglu_limits=[7.0, 7.0],
        swiglu_limits_shared=[7.0, 7.0],
        use_head_wise_attn_gate=True,
        use_moe=True,
        moe_num_experts=4,
        moe_top_k=2,
        moe_intermediate_size=8,
        share_expert_dim=8,
        moe_layer_list=[1],
        moe_layers_enum="1",
        use_moe_router_bias=True,
        moe_router_scaling_factor=3.0,
        sparse_config={
            "enabled": True,
            "proxy_dim": 4,
            "sparse_indexer_rope_dim": 2,
            "sparse_indexer_num_heads": 2,
            "sparse_indexer_num_k_heads": 1,
            "num_provider_groups": 1,
            "topk": 2,
            "region_block_size": 2,
            "apply_to_layer_types": ["full_attention"],
        },
    )


def _write_source(path: Path, seed: int) -> None:
    path.mkdir(parents=True)
    torch.manual_seed(seed)
    Step5ForCausalLM(_mixed_text_config()).save_pretrained(path)
    _write_tokenizer(path)


def _write_tokenizer(path: Path) -> None:
    backend = Tokenizer(
        WordLevel(
            {str(index): index for index in range(32)},
            unk_token="0",
        )
    )
    TokenizersBackend(
        tokenizer_object=backend,
        unk_token="0",
        pad_token="0",
    ).save_pretrained(path)


def _expected_text_modules(
    *,
    layers: int,
    dense_layers: tuple[int, ...],
    moe_layers: tuple[int, ...],
    experts: int = 4,
) -> set[str]:
    expected = {
        f"model.layers.{layer}.self_attn.{projection}"
        for layer in range(layers)
        for projection in ("q", "k", "v", "out")
    }
    for layer in dense_layers:
        expected.update(
            {
                f"model.layers.{layer}.mlp.{projection}"
                for projection in ("gate", "up", "down")
            }
        )
    for layer in moe_layers:
        for expert in range(experts):
            expected.update(
                {
                    f"model.layers.{layer}.mlp.experts.{expert}.{projection}"
                    for projection in ("gate", "up", "down")
                }
            )
        expected.update(
            {
                f"model.layers.{layer}.mlp.shared_experts.{projection}"
                for projection in ("gate", "up", "down")
            }
        )
    return expected


def _packed_modules(model):
    return {
        name: module
        for name, module in model.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }


def _snapshot_excluded(model, quantized: set[str]) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().clone()
        for name, value in model.model.state_dict().items()
        if not any(
            name == owner or name.startswith(f"{owner}.")
            for owner in quantized
        )
    }


def _assert_excluded_preserved(model, snapshot: dict[str, torch.Tensor]) -> None:
    state = model.model.state_dict()
    for name, expected in snapshot.items():
        assert name in state, name
        torch.testing.assert_close(state[name], expected, rtol=0, atol=0)


def _assert_packed(
    model,
    expected: set[str],
    *,
    module_type: type,
) -> None:
    packed = _packed_modules(model)
    assert set(packed) == expected
    assert len(packed) == len(expected)
    assert {type(module) for module in packed.values()} == {module_type}
    for name, module in packed.items():
        assert module.qweight.numel() > 0, name
        assert module.qweight.dtype == torch.int32, name
        assert module.qzeros.numel() > 0, name
        assert module.scales.numel() > 0, name
        assert torch.isfinite(module.scales).all(), name


def _assert_capture_records(
    result: dict,
    *,
    method: str,
    expected: set[str],
    calibration_batches: int,
) -> None:
    assert set(result) == {method}
    records = result[method]
    assert len(records) == len(expected)
    reported = {
        f"model.layers.{record['layer']}.{record['module']}"
        for record in records
    }
    assert reported == expected
    for record in records:
        if method == "gptq":
            assert int(record["samples"]) > 0
            assert math.isfinite(float(record["loss"]))
        else:
            assert int(record["activation_batches"]) == calibration_batches
            assert int(record["scale_batches"]) == calibration_batches
            assert int(record["activation_raw_tokens"]) > 0
            assert int(record["scale_raw_tokens"]) > 0
            assert int(record["activation_retained_tokens"]) > 0
            assert int(record["scale_retained_tokens"]) > 0


def _watch_capture_and_replay(monkeypatch, model):
    counters = {"capture": 0, "replay": 0}
    capture = model.run_input_capture
    replay = model.prepare_layer_replay_kwargs

    def wrapped_capture(*args, **kwargs):
        counters["capture"] += 1
        return capture(*args, **kwargs)

    def wrapped_replay(*args, **kwargs):
        counters["replay"] += 1
        return replay(*args, **kwargs)

    monkeypatch.setattr(model, "run_input_capture", wrapped_capture)
    monkeypatch.setattr(model, "prepare_layer_replay_kwargs", wrapped_replay)
    return counters


@pytest.mark.parametrize(
    ("quantizer", "quantize_config", "backend", "module_type"),
    [
        (
            "gptq",
            GPTQConfig(
                bits=4,
                group_size=16,
                device="cpu",
                offload_to_disk=False,
                fallback=None,
            ),
            BACKEND.TORCH,
            TorchLinear,
        ),
        (
            "awq",
            AWQConfig(
                bits=4,
                group_size=-1,
                device="cpu",
                offload_to_disk=False,
                fallback=None,
            ),
            BACKEND.AWQ_TORCH,
            AwqTorchLinear,
        ),
    ],
)
def test_step5_plain_quantization_round_trip_and_generate(
    tmp_path,
    monkeypatch,
    quantizer,
    quantize_config,
    backend,
    module_type,
):
    source = tmp_path / "source"
    _write_source(source, seed=7)
    ids = torch.tensor(
        [[2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2]]
    )
    calibration = [
        {
            "input_ids": row.tolist(),
            "attention_mask": [1] * len(row),
        }
        for row in ids
    ]
    model = GPTQModel.load(
        str(source),
        quantize_config=quantize_config,
        dtype=torch.float16,
        backend=backend,
        attn_implementation="eager",
    )
    assert type(model.model) is Step5ForCausalLM
    with torch.inference_mode():
        dense_logits = model.model(
            input_ids=ids[:1], use_cache=False
        ).logits.float()
    assert torch.isfinite(dense_logits).all()

    expected = _expected_text_modules(
        layers=2, dense_layers=(0,), moe_layers=(1,)
    )
    excluded = _snapshot_excluded(model, expected)
    replay_counts = _watch_capture_and_replay(monkeypatch, model)
    result = model.quantize(
        CalibrationConfig(
            dataset=calibration,
            min_length=1,
            batch_size=1,
        ),
        backend=backend,
    )
    assert replay_counts["capture"] >= len(calibration)
    assert replay_counts["replay"] >= len(model.model.model.layers)
    _assert_capture_records(
        result,
        method=quantizer,
        expected=expected,
        calibration_batches=len(calibration),
    )
    _assert_packed(model, expected, module_type=module_type)
    _assert_excluded_preserved(model, excluded)
    assert "model.layers.0.self_attn.gate" not in expected
    assert "model.layers.0.self_attn.indexer.q" not in expected
    assert "model.layers.1.mlp.router" not in expected

    with torch.inference_mode():
        quantized_logits = model.model(
            input_ids=ids[:1], use_cache=False
        ).logits
    relative_error = (
        (quantized_logits.float() - dense_logits).norm()
        / dense_logits.norm().clamp_min(1e-6)
    )
    assert torch.isfinite(quantized_logits).all()
    assert torch.isfinite(relative_error)

    destination = tmp_path / f"{quantizer}_quantized"
    model.save(str(destination))
    assert list(destination.glob("*.safetensors"))
    assert not list(destination.rglob("*.py"))
    assert not list(destination.glob("*.bin"))
    assert not list(destination.glob("*.pt"))
    config = json.loads((destination / "config.json").read_text())
    assert config["quantization_config"]["bits"] == 4

    reloaded = GPTQModel.load(
        str(destination),
        backend=backend,
        device="cpu",
        dtype=torch.float16,
    )
    _assert_packed(reloaded, expected, module_type=module_type)
    _assert_excluded_preserved(reloaded, excluded)
    state = reloaded.model.state_dict()
    for owner in expected:
        assert {
            f"{owner}.qweight",
            f"{owner}.qzeros",
            f"{owner}.scales",
        } <= set(state)

    with torch.inference_mode():
        reloaded_logits = reloaded.model(
            input_ids=ids[:1], use_cache=False
        ).logits
        torch.testing.assert_close(
            reloaded_logits,
            quantized_logits,
            atol=0,
            rtol=0,
        )
        cached = reloaded.model.generate(
            input_ids=ids[:1],
            max_new_tokens=3,
            do_sample=False,
            use_cache=True,
        )
        uncached = reloaded.model.generate(
            input_ids=ids[:1],
            max_new_tokens=3,
            do_sample=False,
            use_cache=False,
        )
    assert cached.shape == (1, ids.shape[1] + 3)
    assert torch.equal(cached, uncached)


def _tiny_vl_config() -> Step5Config:
    return Step5Config(
        text_config=Step5TextConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_nextn_predict_layers=1,
            num_attention_heads=2,
            num_attention_groups=1,
            head_dim=8,
            max_seq_len=64,
            max_position_embeddings=64,
            sliding_window=4,
            layer_types=[
                "sliding_attention",
                "full_attention",
                "sliding_attention",
            ],
            rope_theta=[10000.0, 10000.0, 10000.0],
            partial_rotary_factors=[0.5, 0.5, 0.5],
            swiglu_limits=[7.0, 7.0, 7.0],
            swiglu_limits_shared=[7.0, 7.0, 7.0],
            use_head_wise_attn_gate=True,
            use_moe=True,
            moe_num_experts=4,
            moe_top_k=2,
            moe_intermediate_size=8,
            share_expert_dim=8,
            moe_layer_list=[1],
            moe_layers_enum="1",
            use_moe_router_bias=True,
            moe_router_scaling_factor=3.0,
            sparse_config={
                "enabled": True,
                "proxy_dim": 4,
                "sparse_indexer_rope_dim": 2,
                "sparse_indexer_num_heads": 2,
                "sparse_indexer_num_k_heads": 1,
                "num_provider_groups": 1,
                "topk": 2,
                "region_block_size": 2,
                "apply_to_layer_types": ["full_attention"],
            },
        ),
        vision_config=Step5VisionConfig(
            image_size=8,
            patch_size=2,
            width=8,
            layers=1,
            heads=2,
            mlp_ratio=2.0,
        ),
        image_token_id=30,
        image_token_len=1,
        patch_token_len=1,
        projector_bias=False,
    )


def _write_vl_source(path: Path, seed: int) -> torch.Tensor:
    path.mkdir(parents=True)
    torch.manual_seed(seed)
    config = _tiny_vl_config()
    Step5ForConditionalGeneration(config).save_pretrained(path)
    _write_tokenizer(path)
    shard = next(path.glob("*.safetensors"))
    state = load_file(str(shard))
    mtp = torch.arange(
        16 * 32, dtype=torch.float16
    ).reshape(16, 32)
    state["model.layers.2.eh_proj.weight"] = mtp
    save_file(state, str(shard), metadata={"format": "pt"})
    return mtp


@pytest.mark.parametrize(
    ("quantizer", "quantize_config", "backend", "module_type"),
    [
        (
            "gptq",
            GPTQConfig(
                bits=4,
                group_size=16,
                device="cpu",
                offload_to_disk=False,
                fallback=None,
            ),
            BACKEND.TORCH,
            TorchLinear,
        ),
        (
            "awq",
            AWQConfig(
                bits=4,
                group_size=-1,
                device="cpu",
                offload_to_disk=False,
                fallback=None,
            ),
            BACKEND.AWQ_TORCH,
            AwqTorchLinear,
        ),
    ],
)
def test_step5_multimodal_quantization_preserves_vision_and_mtp(
    tmp_path,
    monkeypatch,
    quantizer,
    quantize_config,
    backend,
    module_type,
):
    source = tmp_path / "source"
    mtp = _write_vl_source(source, seed=11)
    ids = torch.tensor(
        [[2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2]]
    )
    calibration = [
        {
            "input_ids": row.tolist(),
            "attention_mask": [1] * len(row),
        }
        for row in ids
    ]
    model = GPTQModel.load(
        str(source),
        quantize_config=quantize_config,
        dtype=torch.float16,
        backend=backend,
    )
    assert type(model.model) is Step5ForConditionalGeneration
    expected = _expected_text_modules(
        layers=2, dense_layers=(0,), moe_layers=(1,)
    )
    excluded = _snapshot_excluded(model, expected)
    assert "vision_model.patch_embedding.weight" in excluded
    assert "modality_projector.weight" in excluded
    assert "model.token_embedding.weight" in excluded
    assert "lm_head.weight" in excluded

    replay_counts = _watch_capture_and_replay(monkeypatch, model)
    result = model.quantize(
        CalibrationConfig(
            dataset=calibration,
            min_length=1,
            batch_size=1,
        ),
        backend=backend,
    )
    assert replay_counts["capture"] >= len(calibration)
    assert replay_counts["replay"] >= len(model.model.model.layers)
    _assert_capture_records(
        result,
        method=quantizer,
        expected=expected,
        calibration_batches=len(calibration),
    )
    _assert_packed(model, expected, module_type=module_type)
    _assert_excluded_preserved(model, excluded)
    assert not any(
        "vision_model" in name
        or "modality_projector" in name
        or "lm_head" in name
        or "token_embedding" in name
        for name in expected
    )

    destination = tmp_path / f"{quantizer}_multimodal"
    model.save(str(destination))
    shards = list(destination.glob("*.safetensors"))
    assert shards
    assert not list(destination.glob("*.bin"))
    assert not list(destination.glob("*.pt"))
    saved = {}
    for shard in shards:
        saved.update(load_file(str(shard)))
    assert torch.equal(saved["model.layers.2.eh_proj.weight"], mtp)
    assert "vision_model.conv1.weight" in saved
    assert "vit_large_projector.weight" in saved

    reloaded = GPTQModel.load(
        str(destination),
        backend=backend,
        device="cpu",
        dtype=torch.float16,
    )
    _assert_packed(reloaded, expected, module_type=module_type)
    _assert_excluded_preserved(reloaded, excluded)
    state = reloaded.model.state_dict()
    for owner in expected:
        assert {
            f"{owner}.qweight",
            f"{owner}.qzeros",
            f"{owner}.scales",
        } <= set(state)

    multimodal_ids = torch.tensor([[1, 30, 2, 3, 4]])
    attention_mask = torch.ones_like(multimodal_ids)
    pixels = torch.randn(1, 3, 8, 8)
    with torch.inference_mode():
        logits = reloaded.model(
            input_ids=multimodal_ids,
            attention_mask=attention_mask,
            pixel_values=pixels,
            use_cache=False,
        ).logits
        assert torch.isfinite(logits).all()
        cached = reloaded.model.generate(
            input_ids=multimodal_ids,
            attention_mask=attention_mask,
            pixel_values=pixels,
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
        )
        uncached = reloaded.model.generate(
            input_ids=multimodal_ids,
            attention_mask=attention_mask,
            pixel_values=pixels,
            max_new_tokens=2,
            do_sample=False,
            use_cache=False,
        )
    assert cached.shape == (1, multimodal_ids.shape[1] + 2)
    assert torch.equal(cached, uncached)
