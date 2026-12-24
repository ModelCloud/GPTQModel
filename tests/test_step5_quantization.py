# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Synthetic GPTQ and plain-AWQ round trips for the Step-5 text backbone."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.models.ports.step5 import Step5ForCausalLM, Step5TextConfig
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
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


@pytest.mark.parametrize(
    ("quantizer", "quantize_config", "backend"),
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
        ),
    ],
)
def test_step5_plain_quantization_round_trip_and_generate(
    tmp_path,
    quantizer,
    quantize_config,
    backend,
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
    with torch.inference_mode():
        dense_logits = model.model(
            input_ids=ids[:1], use_cache=False
        ).logits.float()

    model.quantize(
        CalibrationConfig(
            dataset=calibration,
            min_length=1,
            batch_size=1,
        ),
        backend=backend,
    )

    expected = {
        f"model.layers.{layer}.self_attn.{projection}"
        for layer in range(2)
        for projection in ("q", "k", "v", "out")
    }
    expected.update(
        {
            f"model.layers.0.mlp.{projection}"
            for projection in ("gate", "up", "down")
        }
    )
    for expert in range(4):
        expected.update(
            {
                f"model.layers.1.mlp.experts.{expert}.{projection}"
                for projection in ("gate", "up", "down")
            }
        )
    expected.update(
        {
            f"model.layers.1.mlp.shared_experts.{projection}"
            for projection in ("gate", "up", "down")
        }
    )
    packed = {
        name
        for name, module in model.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert packed == expected
    assert "model.layers.0.self_attn.gate" not in packed
    assert "model.layers.0.self_attn.indexer.q" not in packed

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
    config = json.loads((destination / "config.json").read_text())
    assert config["quantization_config"]["bits"] == 4

    reloaded = GPTQModel.load(
        str(destination),
        backend=backend,
        device="cpu",
        dtype=torch.float16,
    )
    reloaded_packed = {
        name
        for name, module in reloaded.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert reloaded_packed == expected
    state = reloaded.model.state_dict()
    assert any(name.endswith(".qweight") for name in state)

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
