# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Intern-S2 Preview packing, official video timing and paged multimodal decoding."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


def _prepared_prompts():
    from tests.test_intern_s2_preview_local_port import tiny_processor

    processor = tiny_processor()
    processor.video_processor.size = {"shortest_edge": 16, "longest_edge": 512}
    timestamps = ["<0.8 seconds>", "<4.5 seconds>"]
    processor.tokenizer.add_tokens(timestamps)
    video_prompt = "token_5 <|vision_start|><|video_pad|><|vision_end|> token_13"
    image_prompt = "token_12 <|vision_start|><|image_pad|><|vision_end|>"
    generator = torch.Generator().manual_seed(1467)
    frames = torch.randint(0, 256, (3, 3, 8, 8), dtype=torch.uint8, generator=generator)
    image = torch.randint(0, 256, (3, 8, 8), dtype=torch.uint8, generator=generator)

    def prepare(mixed):
        return dict(processor(
            text=[f"{image_prompt} {video_prompt}" if mixed else video_prompt],
            images=[image] if mixed else None,
            videos=[frames],
            video_metadata=[{"fps": 2.0, "total_num_frames": 10, "frames_indices": [0, 3, 9]}],
            return_tensors="pt",
            return_mm_token_type_ids=True,
        ))

    mixed, video = prepare(True), prepare(False)
    ids = mixed["input_ids"][0].tolist()
    timing = processor.tokenizer.convert_tokens_to_ids(timestamps)
    assert mixed["video_grid_thw"][0, 0] == 2
    assert ids.index(timing[0]) < ids.index(timing[1])
    for token in timing:
        offset = ids.index(token)
        assert ids[offset + 1:offset + 3] == [82, 81]
    assert (mixed["mm_token_type_ids"][mixed["input_ids"] == 81] == 0).all()
    assert (mixed["mm_token_type_ids"][mixed["input_ids"] == 80] == 1).all()
    video.pop("mm_token_type_ids")
    padded = {
        **mixed,
        **{key: torch.nn.functional.pad(mixed[key], (2, 0)) for key in (
            "input_ids", "attention_mask", "mm_token_type_ids",
        )},
    }
    return {
        "text": {"input_ids": torch.tensor([[1, 7, 17, 19, 11, 13]])},
        "mixed": mixed,
        "video": video,
        "padded": padded,
    }


@torch.inference_mode()
def _trace(model, prompts, *, integrated=False):
    traces, tokens = {}, {}
    for label, values in prompts.items():
        ids, mask = values["input_ids"], values.get("attention_mask")
        image_grid, video_grid = values.get("image_grid_thw"), values.get("video_grid_thw")
        model_inputs, continuation = values, {}
        if integrated:
            model.model.rope_deltas = None
        if video_grid is not None:
            if integrated:
                positions, delta = model.model.get_rope_index(ids, image_grid, video_grid, mask)
                generation_positions = model._prepare_position_ids_for_generation(ids, values)
                model_inputs = {**values, "position_ids": generation_positions}
                continuation["position_ids"] = generation_positions[..., -1:] + 1
            else:
                positions, _ = model._positions(
                    ids, values.get("mm_token_type_ids"), mask, image_grid, video_grid, None,
                )
            traces[f"{label}.positions"] = positions
        prefill = model(**model_inputs, use_cache=True)
        if video_grid is not None:
            traces[f"{label}.delta"] = delta if integrated else prefill.cache.qwen_vl_rope_delta
        traces[f"{label}.prefill"] = prefill.logits if mask is None else prefill.logits[mask.bool()]
        token = prefill.logits[:, -1:].argmax(-1)
        next_mask = torch.cat((mask, torch.ones_like(token)), dim=-1) if mask is not None else None
        cached = model(token, attention_mask=next_mask, cache=prefill.cache, use_cache=True, **continuation)
        traces[f"{label}.cached"] = cached.logits
        tokens[label] = [token.item(), cached.logits[:, -1:].argmax(-1).item()]
    return traces, tokens


def _clean_worker(source, packed, input_file, output_file, fmt, calibrated):
    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    torch.set_num_threads(1)
    prompts = {}
    with SafeTensors.load(input_file) as inputs:
        for key in inputs.wire.tensors:
            label, field = key.split(".", 1)
            prompts.setdefault(label, {})[field] = inputs.torch(key).clone()
    rows = [prompts[label] for label in ("mixed", "video", "text")] if calibrated == "True" else None
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=fmt, calibration_data=rows, desc_act=rows is not None)
    model = load_checkpoint(packed, dtype=torch.float32)
    traces, expected = _trace(model, prompts)
    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=4))
    observed = {label: [] for label in prompts}
    calls = []
    with model.model.visual.register_forward_hook(lambda *_: calls.append(True)):
        for label, values in prompts.items():
            dispatcher.submit(label, values["input_ids"][0], max_new_tokens=2,
                              processor_inputs=values if label != "text" else None)
        for _ in range(20):
            for label, token, done in dispatcher.step():
                observed[label].append(token)
                assert done == (len(observed[label]) == 2)
    assert observed == expected and len(calls) == 5
    assert dispatcher._prefix.lookup(None, tuple(prompts["text"]["input_ids"][0, :2].tolist())) is not None
    assert dispatcher._prefix.lookup(None, tuple(prompts["mixed"]["input_ids"][0, :2].tolist())) is None
    SafeTensors.save(output_file, traces)


def _split_experts(state, config):
    for layer in range(config.num_hidden_layers):
        prefix = f"model.language_model.layers.{layer}.mlp.experts."
        gates = state.pop(prefix + "gate_up_proj")
        downs = state.pop(prefix + "down")
        for index, (gate, down) in enumerate(zip(gates, downs, strict=True)):
            g, u = gate.chunk(2)
            state[f"{prefix}{index}.gate_proj.weight"] = g.clone()
            state[f"{prefix}{index}.up_proj.weight"] = u.clone()
            state[f"{prefix}{index}.down_proj.weight"] = down.clone()


@pytest.mark.parametrize(("split", "fmt", "calibrated"), [(False, "gemm", False), (True, "gptq_v2", True)])
@torch.inference_mode()
def test_intern_s2_packed_official_video_and_cache(tmp_path, split, fmt, calibrated):
    from eager_ssm_kernels import eager_torch_ssm_kernels

    from gptqmodel.models.ports.intern_s2_preview.modeling_interns2_preview import (
        InternS2PreviewForConditionalGeneration,
    )
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_intern_s2_preview_local_port import tiny_config
    from tests.test_standalone_beam import unpack_weights
    from tests.test_standalone_qwen2_vl import _glm_fuse_reference_experts

    config = tiny_config()
    torch.manual_seed(591)
    oracle = InternS2PreviewForConditionalGeneration(config).eval()
    for layer in oracle.model.language_model.layers:
        router = getattr(layer.mlp, "router", None)
        (router if router is not None else layer.mlp.gate).weight.normal_(std=0.15)
    prompts = _prepared_prompts()
    source = tmp_path / "source"
    source.mkdir()
    payload = config.to_dict() | {"auto_map": {"AutoModel": "fail.Model"}}
    (source / "config.json").write_text(json.dumps(payload))
    (source / "fail.py").write_text("raise AssertionError('checkpoint Python executed')\n")
    physical = oracle.state_dict()
    physical["mtp.fc.weight"] = torch.randn(8, 8, dtype=torch.bfloat16)
    physical["time_series_forecaster.aligner.horizon_head.weight"] = torch.randn(8, 8, dtype=torch.float32)
    if split:
        _split_experts(physical, config.text_config)
    SafeTensors.save(source / "model.safetensors", physical)
    packed, input_file, output_file = (tmp_path / name for name in ("packed", "inputs.safetensors", "results.safetensors"))
    SafeTensors.save(input_file, {f"{label}.{key}": value for label, row in prompts.items() for key, value in row.items()})
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_intern_s2_preview", str(source), str(packed), str(input_file),
         str(output_file), fmt, str(calibrated)],
        cwd=Path(__file__).resolve().parents[1], check=True, timeout=150,
    )
    tensors = dict(checkpoint_tensors(packed))
    for name, tensor in physical.items():
        if name.startswith(("model.time_series.", "mtp.", "time_series_forecaster.", "model.visual.")):
            assert tensors[name].dtype == tensor.dtype and torch.equal(tensors[name], tensor)
    assert not any(key.endswith(".qweight") and not key.startswith("model.language_model.layers.") for key in tensors)
    unpacked = unpack_weights(tensors, fmt, 16, torch.float32)
    _glm_fuse_reference_experts(unpacked, config.text_config.num_experts)
    for name in list(unpacked):
        if name.endswith(".experts.down_proj"):
            unpacked[name.removesuffix("down_proj") + "down"] = unpacked.pop(name)
    for name in ("mtp.fc.weight", "time_series_forecaster.aligner.horizon_head.weight"):
        unpacked.pop(name)
    oracle.load_state_dict(unpacked, strict=True)
    with eager_torch_ssm_kernels():
        expected, tokens = _trace(oracle, prompts, integrated=True)
        for label in ("mixed", "padded"):
            payload = {key: value for key, value in prompts[label].items() if key != "mm_token_type_ids"}
            oracle.model.rope_deltas = None
            generated = oracle.generate(**payload, max_new_tokens=2, do_sample=False)
            assert generated[0, -2:].tolist() == tokens[label]
    with SafeTensors.load(output_file) as actual:
        for key, value in expected.items():
            rtol, atol = (2e-4, 3e-5) if value.is_floating_point() else (0, 0)
            torch.testing.assert_close(actual.torch(key), value, rtol=rtol, atol=atol)
            if value.is_floating_point():
                assert torch.equal(actual.torch(key).argmax(-1), value.argmax(-1))


@pytest.mark.parametrize(("large", "count", "packed_count", "digest"), [
    (False, 31666, 30970, "fac5f8a8f2e571974cfa448f9ae8e4701fecd0413190add00dfc69a385751e4b"),
    (True, 93411, 92535, "3efe2a1c7f9431531df3ca0f38ff6987456c3f495d53c119223b61cb4adfdce4"),
])
def test_intern_s2_released_causal_headers(large, count, packed_count, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    fixture = Path(__file__).parent / "fixtures/ports/intern_s2_preview/upstream_config.json"
    config = json.loads(fixture.read_text())
    if large:
        config["text_config"].update(
            hidden_size=4096, num_hidden_layers=60, num_attention_heads=32, linear_num_value_heads=64,
            moe_intermediate_size=1024, shared_expert_intermediate_size=1024, num_experts=512, num_experts_per_tok=10,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 15,
        )
        config["vision_config"]["out_hidden_size"] = 4096
    config["quantization_config"] = {
        "quant_method": "gptq", "checkpoint_format": "gptq_v2", "bits": 4, "group_size": 128,
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    assert len(shapes) == count and len(projections) == packed_count
    assert sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest


if __name__ == "__main__":
    _clean_worker(*sys.argv[1:])
