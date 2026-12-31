# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dots3 Note checkpoint ownership and private multimodal request pages."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_mimo_v2_media import _tokens


_QUANT = {"quant_method": "awq", "bits": 4, "group_size": 16}
_RELEASE = {
    "model_type": "dots3_note", "architectures": ["Dots3NoteForCausalLM"], "hidden_size": 5120,
    "intermediate_size": 13824, "num_hidden_layers": 46, "vocab_size": 152064, "sliding_window_size": 513,
    "vision_config": {}, "audio_config": {}, "quantization_config": _QUANT | {"group_size": 128},
}


def _tiny_config():
    path = Path(__file__).parent / "fixtures/ports/native_parity/dots3_note.json"
    config = json.loads(path.read_text())["config"]
    config.update(image_token_id=121, video_token_id=122, audio_token_id=123)
    for kind in ("audio", "vision", "text"):
        config[f"{kind}_config"]["hidden_act"] = "silu"
    text = config["text_config"]
    text.update(vocab_size=128, sliding_window=4, num_attention_heads=8, num_key_value_heads=8, index_n_heads=16)
    text["per_layer_config"] = {"1": {
        "num_attention_heads": 8, "num_key_value_heads": 8, "q_lora_rank": 16, "kv_lora_rank": 16,
        "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "v_head_dim": 16, "head_dim": 16,
    }}
    config["vision_config"]["num_local_experts"] = 4
    config["vision_config"]["moe_intermediate_size"] = 16
    config["auto_map"] = {"AutoModelForCausalLM": "untrusted.Model"}
    return config


def _reference_model(config):
    from gptqmodel.models.ports.native.dots3_note.configuration_dots3_note import Dots3NoteConfig
    from gptqmodel.models.ports.native.dots3_note.modeling_dots3_note import Dots3NoteForConditionalGeneration

    model = Dots3NoteForConditionalGeneration.build(Dots3NoteConfig(**config), attn_implementation="eager")
    model.set_experts_implementation("eager")
    return model.eval()


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    from datashoal import SafeTensors

    source = tmp_path_factory.mktemp("dots3-note")
    config = _tiny_config()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(413)
        model = _reference_model(config)
    weights = {name: tensor.contiguous() for name, tensor in model.state_dict().items()}
    assert "model.language_model.layers.1.mlp.experts.gate_up_proj" in weights
    assert "model.vision_tower.blocks.1.mlp.experts.gate_up_proj" in weights
    SafeTensors.save(source / "model.safetensors", weights)
    (source / "config.json").write_text(json.dumps(config))
    return source


@pytest.mark.parametrize("mode", ["gemm", "gptq_v2", "calibrated"])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_packed_dots3_note_media_matches_reference(source, tmp_path, mode, device):
    from safetensors.torch import load_file

    for entry in ("standalone", "reference"):
        subprocess.run(
            [sys.executable, "-m", __name__, entry, str(source), str(tmp_path), mode, device],
            check=True, timeout=180,
        )
    actual, expected = (load_file(tmp_path / f"{entry}.safetensors") for entry in ("standalone", "reference"))
    for key in actual:
        if key == "tokens":
            assert torch.equal(actual[key], expected[key])
        else:
            torch.testing.assert_close(actual[key], expected[key], rtol=2e-3, atol=1e-3)


@pytest.mark.parametrize("text_only,count,digest", [
    (False, 37987, "4bcad7f106dd7748cc593fae9eaaf0e04f0de12322146568d7c757d63bb35d74"),
    (True, 35362, "bac12abcb8fc46a3768f739d0441496eb00727c021e55ac7e84e2bf5dc89e98a"),
])
def test_dots3_note_released_inventory(text_only, count, digest):
    from gptqmodel_torch.calibration import calibration_plan
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.dots3_note import dots3_note_text_config
    from gptqmodel_torch.llama import decoder_class

    config = dots3_note_text_config(_RELEASE) if text_only else _RELEASE
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    assert len(shapes) == count and len(projections) == 35000
    assert len(model.unpacked_fp8_projections) == 13
    assert calibration_plan(config["model_type"]).projection_keys(model) == projections
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest


def _inputs(device):
    rng = torch.Generator().manual_seed(439)
    return {
        "pixel_values": torch.randn(32, 12, generator=rng).to(device),
        "image_grid_thw": torch.tensor([[1, 2, 4], [1, 4, 6]], device=device),
        "pixel_values_videos": torch.randn(16, 12, generator=rng).to(device),
        "video_grid_thw": torch.tensor([[2, 2, 4]], device=device),
        "input_features": torch.randn(2, 8, 24, generator=rng).to(device),
        "chunk_sample_lengths": torch.tensor([52, 80], device=device),
    }


@torch.inference_mode()
def _run(entry, source, root, mode, device):
    from safetensors.torch import save_file

    torch.set_num_threads(2)
    config = json.loads((source / "config.json").read_text())
    packed = root / "packed"
    if entry == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint
        from gptqmodel_torch.checkpoint import _checkpoint_index, quantize_checkpoint
        from gptqmodel_torch.dots3_note import dots3_note_text_config

        calibration = {"calibration_data": [[3, 7, 13, 5, 11], [19, 9, 4, 2, 8]], "desc_act": True}
        quantize_checkpoint(
            source, packed, group_size=16, checkpoint_format="gptq_v2" if mode == "calibrated" else mode,
            **(calibration if mode == "calibrated" else {}),
        )
        model = load_checkpoint(packed, device=device, dtype=torch.float32)
        raw, written = (_checkpoint_index(path).refs for path in (source, packed))
        for name, ref in written.items():
            if name.startswith(("model.vision_tower.", "model.audio_tower.")) and name in raw:
                assert torch.equal(ref.load(), raw[name].load()), name
        if mode == "calibrated":
            text_source = root / "text"
            text_source.mkdir()
            (text_source / "config.json").write_text(json.dumps(dots3_note_text_config(config)))
            shutil.copyfile(source / "model.safetensors", text_source / "model.safetensors")
            text_pack = quantize_checkpoint(text_source, root / "text-pack", group_size=16, checkpoint_format="gptq_v2", **calibration)
            text_model = load_checkpoint(text_pack, device=device)
            ids = torch.tensor([[3, 7, 13, 5, 11]], device=device)
            torch.testing.assert_close(text_model(ids).logits, model(ids).logits, atol=0, rtol=0)
    else:
        from tests.test_standalone_qwen2_vl import _glm_fuse_reference_experts, _glm_unpacked_state

        state = _glm_unpacked_state(packed, device)
        _glm_fuse_reference_experts(state, 4)
        model = _reference_model(config).to(device)
        model.load_state_dict(state, strict=True)

    raw = _inputs(device)
    changed = raw | {"pixel_values": -raw["pixel_values"], "input_features": raw["input_features"].flip(0)}
    prompt = [3, *([121] * 8), 4, *([122] * 4), *([123] * 5), 7, 9]
    ids = torch.tensor([prompt], device=device)
    outputs, sequences = {}, {}
    for label, values in (("a", raw), ("b", changed)):
        prefill = model(ids, use_cache=True, **values)
        cached = model(torch.tensor([[13, 17]], device=device), cache=prefill.cache, use_cache=True)
        outputs[f"{label}.prefill"] = prefill.logits.cpu()
        outputs[f"{label}.append"] = cached.logits.cpu()
        step = model(ids, use_cache=True, **values)
        sequences[label] = []
        for _ in range(3):
            token = step.logits[:, -1].argmax(dim=-1, keepdim=True)
            sequences[label].append(token.item())
            step = model(token, cache=step.cache, use_cache=True)
    assert not torch.equal(outputs["a.prefill"], outputs["b.prefill"])
    if entry == "standalone":
        encoded = {
            "image": model.get_image_features(raw["pixel_values"], raw["image_grid_thw"]),
            "video": model.get_video_features(raw["pixel_values_videos"], raw["video_grid_thw"]),
            "audio": model.get_audio_features(raw["input_features"], raw["chunk_sample_lengths"]),
        }
        precomputed = model(ids, mm_encoder_outputs=encoded).logits
        torch.testing.assert_close(precomputed.cpu(), outputs["a.prefill"], atol=0, rtol=0)

        dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        dispatcher.submit("text", prompt, max_new_tokens=1)
        assert len(_tokens(dispatcher, 1, steps=len(prompt) + 10)["text"]) == 1
        text_pages = set(map(id, dispatcher._prefix.values()))
        assert text_pages
        media_pages = []

        def trace(_, _args, kwargs, _output):
            if "pixel_values" in kwargs:
                media_pages.append({id(page) for page in kwargs["cache"].requests[0].pages})

        handle = model.register_forward_hook(trace, with_kwargs=True)
        payload = raw | {"pixel_values": raw["pixel_values"].clone(), "input_features": raw["input_features"].clone()}
        dispatcher.submit("a", prompt, processor_inputs=payload, max_new_tokens=3)
        payload["pixel_values"].copy_(changed["pixel_values"])
        payload["input_features"].copy_(changed["input_features"])
        first = dispatcher.step()
        dispatcher.submit("b", prompt, processor_inputs=payload, max_new_tokens=3)
        assert _tokens(dispatcher, 2, first) == sequences
        handle.remove()
        assert len(media_pages) == 2 and all(media_pages)
        assert media_pages[0].isdisjoint(media_pages[1])
        assert text_pages.isdisjoint(media_pages[0] | media_pages[1])
    outputs["tokens"] = torch.tensor(list(sequences.values()))
    save_file({name: value.contiguous() for name, value in outputs.items()}, root / f"{entry}.safetensors")


if __name__ == "__main__":
    _run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5])
