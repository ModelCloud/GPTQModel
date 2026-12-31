# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Original Inkling numerical parity at the standalone packed checkpoint entry point."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_beam import unpack_weights


_GROUP = 16
_MEDIA = {"image_token_id": 62, "audio_token_id": 61}


def tiny_text():
    return {
        "hidden_size": 32, "intermediate_size": 64, "moe_intermediate_size": 32,
        "num_hidden_layers": 2, "vocab_size": 64, "unpadded_vocab_size": 63,
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 8,
        "swa_num_attention_heads": 2, "swa_num_key_value_heads": 2, "swa_head_dim": 8,
        "layer_types": ["hybrid_sliding", "hybrid"], "mlp_layer_types": ["dense", "sparse"],
        "sliding_window_size": 4, "d_rel": 8, "rel_extent": 8, "hidden_act": "gelu",
        "n_routed_experts": 4, "n_shared_experts": 2, "num_experts_per_tok": 2,
        "log_scaling_n_floor": 5, "conv_kernel_size": 3,
    }


def reference_model(options):
    from gptqmodel.models.ports.native.inkling.configuration_inkling import InklingConfig, InklingTextConfig
    from gptqmodel.models.ports.native.inkling.modeling_inkling import (
        InklingForCausalLM,
        InklingForConditionalGeneration,
    )

    if options["model_type"] == "inkling_text":
        config = InklingTextConfig.from_dict(options)
        config._attn_implementation = "eager"
        return InklingForCausalLM(config).eval()
    config = InklingConfig.from_dict(options)
    config._attn_implementation = config.text_config._attn_implementation = "eager"
    return InklingForConditionalGeneration(config).eval()


@pytest.fixture(scope="module", params=["text", "media"])
def source(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("inkling-" + request.param)
    text = dict(tiny_text(), model_type="inkling_text")
    if request.param == "media":
        config = dict(
            model_type="inkling_mm_model", architectures=["InklingForConditionalGeneration"], text_config=text,
            vision_config={"patch_size": 4, "temporal_patch_size": 2, "n_layers": 3},
            audio_config={"n_mel_bins": 4, "mel_vocab_size": 8}, **_MEDIA,
        )
    else:
        config = dict(text, architectures=["InklingForCausalLM"])
    torch.manual_seed(763)
    model = reference_model(config)
    # A nonzero correction bias and visibly different consecutive expert rows
    # distinguish gate/up and expert order errors from symmetric toy values.
    with torch.no_grad():
        decoder = model.model.language_model if request.param == "media" else model.model
        decoder.layers[1].mlp.router.e_score_correction_bias.copy_(torch.tensor([0.03, 0.02, -0.01, -0.04]))
        decoder.layers[1].mlp.router.global_scale.fill_(0.376)
        decoder.layers[1].mlp.shared_experts.down.mul_(1.5)
    state = dict(model.state_dict())
    if request.param == "media":
        # The official predictor stores padded head rows but exposes only the
        # unpadded outputs. Keep a large sentinel score in the unused row.
        state["lm_head.weight"] = torch.cat((state["lm_head.weight"], torch.full((1, 32), 128.0)))
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    SafeTensors.save(folder / "model.safetensors", state, metadata={"format": "pt"})
    return folder


def media_inputs(device, *, channels=3, patch=4, bins=4):
    pixels = torch.linspace(-0.9, 0.9, 2 * patch * patch * channels, device=device).reshape(1, 2, patch, patch, channels)
    return {
        "pixel_values": pixels,
        "audio_input_ids": (torch.arange(3 * bins, device=device) % 8).reshape(1, 3, bins),
        "audio_input_ids_mask": torch.tensor([[1, 0, 1]], device=device),
    }


def run_worker(source, target, fmt, calibration=False):
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_inkling", str(source), str(target), fmt, str(int(calibration))],
        cwd=root, env={**os.environ, "OMP_NUM_THREADS": "2"}, check=True, timeout=90,
    )


def dense_checkpoint(target, fmt, group, options):
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    is_media = options["model_type"] == "inkling_mm_model"
    text = options["text_config"] if is_media else options
    layers = "model.language_model.layers" if is_media else "model.layers"
    weights = unpack_weights(dict(checkpoint_tensors(target)), fmt, group, torch.float32)
    for layer in range(text["num_hidden_layers"]):
        base = f"{layers}.{layer}.mlp.experts."
        if base + "0.gate.weight" not in weights:
            continue
        experts = range(text["n_routed_experts"])
        gate_up = [torch.cat(tuple(weights.pop(f"{base}{i}.{name}.weight") for name in ("gate", "up"))) for i in experts]
        down = [weights.pop(f"{base}{i}.down.weight") for i in experts]
        weights[base + "gate_up_proj"] = torch.stack(gate_up)
        weights[base + "down_proj"] = torch.stack(down)
    if is_media:
        key = (
            "model.audio_tower.token_embedding.weight"
            if "model.audio_tower.token_embedding.weight" in weights
            else "model.audio_tower.embed_tokens.weight"
        )
        weight = weights.pop(key)
        weights["model.audio_tower.embed_audio_tokens.embed_audio_tokens.weight"] = weight
    limit = text.get("unpadded_vocab_size") or text["vocab_size"]
    weights["lm_head.weight"] = weights["lm_head.weight"][:limit].contiguous()
    return weights


def test_original_inkling_interleaved_checkpoint_row_order(tmp_path):
    from gptqmodel_torch.checkpoint import _checkpoint_index
    from gptqmodel_torch.inkling import inkling_text_config
    from gptqmodel_torch.inkling_checkpoint import normalize_inkling_index

    options = dict(tiny_text(), model_type="inkling_text")
    root = "model.llm.layers."
    dense = torch.arange(128 * 32, dtype=torch.float32).view(128, 32)
    bank = torch.arange(4 * 64 * 32, dtype=torch.float32).view(4, 64, 32) / 32
    shared = bank[:2] + 21
    SafeTensors.save(tmp_path / "model.safetensors", {
        root + "0.mlp.w13_dn.weight": dense,
        root + "1.mlp.experts.w13_weight": bank,
        root + "1.mlp.shared_experts.shared_w13_weight": shared,
    })
    raw = _checkpoint_index(tmp_path)
    index = normalize_inkling_index(raw, inkling_text_config(options), backbone="model")
    for row, name in enumerate(("gate_proj", "up_proj")):
        weight = index.refs[f"model.layers.0.mlp.{name}.weight"].load(rows=(5, 13))
        torch.testing.assert_close(weight, dense[row::2][5:13], rtol=0, atol=0)
        for i in range(4):
            weight = index.refs[f"model.layers.1.mlp.experts.{i}.{name}.weight"].load()
            torch.testing.assert_close(weight, bank[i, row::2], rtol=0, atol=0)
        weight = index.refs[f"model.layers.1.mlp.shared_experts.{name}"].load()
        torch.testing.assert_close(weight, shared[:, row::2], rtol=0, atol=0)


@pytest.mark.parametrize("fmt", ["gemm", "gptq_v2", "calibrated"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
@torch.inference_mode()
def test_original_inkling_prefill_cache_and_dispatch(source, tmp_path, fmt, device):
    from gptqmodel_torch import load_checkpoint

    packed = tmp_path / "packed"
    packed_fmt = "gptq_v2" if fmt == "calibrated" else fmt
    run_worker(source, packed, packed_fmt, fmt == "calibrated")
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    config = json.loads((source / "config.json").read_text())
    reference = reference_model(config).to(device)
    reference.load_state_dict(dense_checkpoint(packed, packed_fmt, _GROUP, config))
    context = media_inputs(device) if config["model_type"] == "inkling_mm_model" else {}
    ids = torch.tensor([[1, *([62, 61, 61] if context else [3, 4, 5]), 7, 8, 13]], device=device)
    control = torch.tensor([[1, 3, 4, 5, 7, 8, 13, 15]], device=device)
    tail = torch.tensor([[21, 23]], device=device)
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    engine.submit("seed", control[0].tolist(), max_new_tokens=1)
    for _ in range(control.size(1) + 1):
        engine.step()
    assert engine._prefix
    expected = {}
    for key, prompt, media in (("media", ids, context), ("control", control, {})):
        want = reference(prompt, use_cache=True, **media)
        have = model(prompt, use_cache=True, **media)
        assert have.logits.size(-1) == 63
        torch.testing.assert_close(have.logits, want.logits, atol=3e-5, rtol=2e-4)
        continued = model(tail, cache=have.cache, use_cache=True)
        expected_tail = reference(tail, cache=want.cache, use_cache=True)
        torch.testing.assert_close(continued.logits, expected_tail.logits, atol=3e-5, rtol=2e-4)
        assert len(continued.cache.convolution) == 8
        assert continued.cache.layers[0][0].size(2) == 3
        assert continued.cache.layers[1][0].size(2) == prompt.size(1) + 2
        token = have.logits[:, -1:].argmax(-1)
        expected[key] = [token.item(), model(token, cache=model(prompt, use_cache=True, **media).cache).logits.argmax(-1).item()]
        engine.submit(key, prompt[0].tolist(), processor_inputs=media or None, max_new_tokens=2)
    actual = {"media": [], "control": []}
    for _ in range(12):
        for key, token, _ in engine.step():
            actual[key].append(token)
    assert actual == expected


if __name__ == "__main__":
    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    options = {"calibration_data": [[1, 3, 7, 10, 11, 6], [5, 8, 4, 12, 13, 14, 3]], "desc_act": True} if int(sys.argv[4]) else {}
    quantize_checkpoint(sys.argv[1], sys.argv[2], group_size=_GROUP, checkpoint_format=sys.argv[3], **options)
