# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Intern-S1 Mini and MoE with prepared image and video tiles."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import BatchConfig, KVCacheConfig, RadixConfig


def _prompts():
    tiles = torch.randn(3, 3, 8, 8, generator=torch.Generator().manual_seed(1707))
    image = [9, 4, 4, 4, 4, 10]
    frame_one = [21, *image]
    frame_two = [22, *image]
    mixed = torch.tensor([[1, 11, *frame_one, *frame_two, 19, *image, 17]])
    return {
        "text": {"input_ids": torch.tensor([[1, 5, 19, 13, 7, 17]])},
        "image": {"input_ids": torch.tensor([[1, 11, *image, 17]]), "pixel_values": tiles[2:]},
        "video": {"input_ids": torch.tensor([[1, 11, *frame_one, *frame_two, 17]]), "pixel_values": tiles[:2]},
        "mixed": {"input_ids": mixed, "pixel_values": tiles},
        "reordered": {"input_ids": mixed, "pixel_values": tiles.flip(0)},
    }


@torch.inference_mode()
def _trace(model, prompts):
    traces, generated = {}, {}
    for label, prompt in prompts.items():
        prefill = model(**prompt, use_cache=True)
        token = prefill.logits[:, -1:].argmax(-1)
        cached = model(token, cache=prefill.cache, use_cache=True)
        traces[f"{label}.prefill"] = prefill.logits.cpu()
        traces[f"{label}.cached"] = cached.logits.cpu()
        generated[label] = [token.item(), cached.logits[:, -1:].argmax(-1).item()]
    return traces, generated


def _clean_worker(source, packed, output, fmt, calibrated):
    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    torch.set_num_threads(1)
    prompts = _prompts()
    calibration = [prompts[name] for name in ("mixed", "image", "reordered")] if calibrated == "True" else None
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=fmt,
                        calibration_data=calibration, desc_act=calibration is not None)
    model = load_checkpoint(packed, dtype=torch.float32)
    traces, expected = _trace(model, prompts)
    pixels = prompts["mixed"]["pixel_values"]
    with torch.inference_mode():
        traces["projected"] = model.get_image_features(pixels)
        with pytest.raises(ValueError, match="image placeholder tokens"):
            model(prompts["mixed"]["input_ids"], pixel_values=pixels[:1])
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()), batching=BatchConfig(batch=4))
    observed = {label: [] for label in prompts}
    calls = []
    with model.model.vision_tower.register_forward_hook(lambda *args: calls.append(True)):
        for label, values in prompts.items():
            prompt = values if "pixel_values" in values else None
            engine.submit(label, values["input_ids"][0], processor_inputs=prompt, max_new_tokens=2)
        for _ in range(16):
            for label, token, done in engine.step():
                observed[label].append(token)
                assert done == (len(observed[label]) == 2)
    assert observed == expected and len(calls) == 4
    assert engine._prefix.lookup(None, tuple(prompts["text"]["input_ids"][0, :4].tolist())) is not None
    assert engine._prefix.lookup(None, tuple(prompts["mixed"]["input_ids"][0, :4].tolist())) is None
    SafeTensors.save(output, traces)


@pytest.mark.parametrize(("moe", "fmt", "calibrated"), [
    (False, "gemm", False), (True, "gptq_v2", False),
    (False, "gptq_v2", True), (True, "gptq_v2", True),
])
@torch.inference_mode()
def test_interns1_packed_prepared_media(tmp_path, moe, fmt, calibrated):
    from gptqmodel.models.ports.interns1.modeling_interns1 import InternS1ForConditionalGeneration
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_interns1_local_port import tiny_config
    from tests.test_standalone_beam import unpack_weights

    config = tiny_config(moe, tie_word_embeddings=False)
    config.vision_config.layer_norm_eps = 1e-4
    config.vision_config.use_mean_pooling = moe
    if moe:
        config.text_config.mlp_only_layers = [0]
    torch.manual_seed(6370)
    oracle = InternS1ForConditionalGeneration.build(config, attn_implementation="sdpa").eval()
    source = tmp_path / "source"
    source.mkdir()
    mapping = {"AutoModelForCausalLM": "fail.Model"}
    payload = config.to_dict() | {"architectures": ["InternS1ForConditionalGeneration"], "auto_map": mapping}
    if not moe:
        for key in ("num_experts", "num_experts_per_tok", "moe_intermediate_size"):
            payload["text_config"].pop(key, None)
    (source / "config.json").write_text(json.dumps(payload))
    (source / "fail.py").write_text("raise AssertionError('checkpoint code ran')\n")
    state = oracle.state_dict()
    SafeTensors.save(source / "model.safetensors", state)
    output, packed = tmp_path / "traces.safetensors", tmp_path / "packed"
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_interns1", str(source), str(packed), str(output), fmt, str(calibrated)],
        cwd=Path(__file__).resolve().parents[1], check=True, timeout=120,
    )
    tensors = dict(checkpoint_tensors(packed))
    projections = {
        key.removesuffix(".weight") + ".qweight" for key, value in state.items()
        if key.startswith("model.language_model.layers.") and value.ndim == 2 and not key.endswith(".mlp.router.weight")
    }
    assert {key for key in tensors if key.endswith(".qweight")} == projections

    def released_vision_key(key):
        # The port keeps the canonical vision MLP names while the released
        # checkpoint (and the CLIP runtime) spell them fc1/fc2.
        return key.replace(".mlp.up.", ".mlp.fc1.").replace(".mlp.down.", ".mlp.fc2.")

    def canonical_vision_key(key):
        return key.replace(".mlp.fc1.", ".mlp.up.").replace(".mlp.fc2.", ".mlp.down.")

    assert all(torch.equal(tensors[released_vision_key(key)], value) for key, value in state.items()
               if key.startswith(("model.vision_tower.", "model.multi_modal_projector.")))
    prompts = _prompts()
    if calibrated:
        captured = []
        projection = oracle.model.language_model.layers[0].self_attn.q
        with projection.register_forward_pre_hook(lambda _, args: captured.append(args[0])):
            for label in ("mixed", "image", "reordered"):
                oracle(**prompts[label])
            for label in ("mixed", "image", "reordered"):
                oracle(prompts[label]["input_ids"])
        group = tensors["model.language_model.layers.0.self_attn.q.g_idx"]
        for inputs, should_match in ((captured[:3], True), (captured[3:], False)):
            order = torch.cat(inputs, dim=1).square().sum((0, 1)).argsort(descending=True, stable=True)
            expected_group = torch.empty_like(group)
            expected_group[order] = torch.arange(order.numel(), dtype=group.dtype) // 16
            assert torch.equal(group, expected_group) == should_match
    unpacked = {
        canonical_vision_key(key): value
        for key, value in unpack_weights(tensors, fmt, 16, torch.float32).items()
    }
    oracle.load_state_dict(unpacked, strict=True)
    expected, _ = _trace(oracle, prompts)
    expected["projected"] = oracle.get_image_features(prompts["mixed"]["pixel_values"])
    with SafeTensors.load(output) as trace:
        for name, reference in expected.items():
            candidate = trace.torch(name)
            torch.testing.assert_close(candidate, reference, atol=2e-5, rtol=2e-4)
            if name != "projected":
                assert torch.equal(candidate.argmax(-1), reference.argmax(-1))
        assert (trace.torch("mixed.prefill") - trace.torch("reordered.prefill")).abs().max() > 1e-4


@pytest.mark.parametrize(("moe", "count", "packed_projections", "digest"), [
    (False, 841, 252, "45307279af3f8d2d85381af24c7692e2002104348303539ab17b9eb0e4b0feac"),
    (True, 37630, 36472, "4a7f7ed7911f5fd3f0cf1f29c6b62d99c44cd909b0bdbdfd5aafde35a6f1a04f"),
])
def test_interns1_released_headers(moe, count, packed_projections, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    vision = {"attention_bias": True}
    text = {
        "model_type": "qwen3", "hidden_size": 4096, "intermediate_size": 12288, "head_dim": 128,
        "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 153216,
    }
    if moe:
        vision = {
            "hidden_size": 3200, "intermediate_size": 12800, "num_hidden_layers": 45, "num_attention_heads": 25,
            "norm_type": "rms_norm", "use_qk_norm": True, "attention_bias": False,
        }
        text.update(
            model_type="qwen3_moe", num_hidden_layers=94, num_attention_heads=64, num_key_value_heads=4,
            num_experts=128, num_experts_per_tok=8, intermediate_size=8192, moe_intermediate_size=1536,
        )
    config = {
        "model_type": "interns1", "architectures": ["InternS1ForConditionalGeneration"],
        "image_token_id": 152957, "vision_config": vision, "text_config": text,
        "quantization_config": {"bits": 4, "group_size": 128, "quant_method": "gptq", "checkpoint_format": "gptq_v2"},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    assert len(shapes) == count and len(projections) == packed_projections
    # The released inventory digest predates the canonical decoder norm spelling.
    assert any(".post_attn_layernorm." in key for key in shapes)
    assert not any(".post_attention_layernorm." in key for key in shapes)
    shapes = {key.replace(".post_attn_layernorm.", ".post_attention_layernorm."): shape
              for key, shape in shapes.items()}
    assert sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest


if __name__ == "__main__":
    _clean_worker(*sys.argv[1:])
