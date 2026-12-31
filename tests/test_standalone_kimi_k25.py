# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kimi K2.5 publisher packaging and Transformers-free multimodal decoding."""

import json
import math
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors
from safetensors.torch import load_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _block_model_dependencies


_GROUP = 32
_IMAGE, _VIDEO = 46, 48


def _config():
    from tests.test_kimi_k25_local_port import tiny_config

    return tiny_config(
        q_lora_rank=32, vision_patch_size=2, image_token_id=_IMAGE, video_token_id=_VIDEO,
        vocab_size=48, hidden_size=64, intermediate_size=64, moe_intermediate_size=32, kv_lora_rank=32,
        qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=16,
    )


def _symmetric_int4_config():
    return {
        "quant_method": "compressed-tensors", "quantization_status": "compressed", "format": "pack-quantized",
        "kv_cache_scheme": None,
        "config_groups": {"group_0": {
            "targets": ["Linear"], "input_activations": None, "output_activations": None,
            "weights": {"type": "int", "num_bits": 4, "symmetric": True, "strategy": "group",
                        "dynamic": False, "group_size": _GROUP, "actorder": None},
        }},
    }


def _compressed_experts(weights):
    compressed = {}
    for name, value in weights.items():
        if ".mlp.experts." not in name:
            compressed[name] = value
            continue
        prefix = name.removesuffix("weight")
        # Independent encoding of the publisher's signed -8..7 codes.
        codes = (value.float() * 43).round().clamp(-8, 7).to(torch.int32)
        scales = (torch.arange(value.shape[0] * (value.shape[1] // _GROUP)).reshape(value.shape[0], -1) % 11 + 1)
        scales = (scales / 128).to(torch.bfloat16)
        packed = sum(((codes[..., lane::8] + 8) << (4 * lane)) for lane in range(8))
        compressed[prefix + "weight_packed"] = packed
        compressed[prefix + "weight_scale"] = scales
        compressed[prefix + "weight_shape"] = torch.tensor(value.shape, dtype=torch.int32)
    return compressed


@pytest.fixture(scope="module", params=["gemm", "calibrated", "publisher"])
def source(tmp_path_factory, request):
    from tests.test_kimi_k25_local_port import PackagedKimi, released_state, split_expert_state

    torch.manual_seed(712)
    config = _config()
    model = PackagedKimi(config).eval()
    options = config.to_dict()
    options["auto_map"] = {"AutoModel": "hostile.Invalid"}
    if request.param == "publisher":
        options["architectures"] = ["KimiK25ForConditionalGeneration"]
        options["text_config"].update(model_type="kimi_k2", quantization_config=_symmetric_int4_config())
        weights = _compressed_experts(released_state(model))
    else:
        weights = split_expert_state(model)
    root = tmp_path_factory.mktemp(request.param)
    (root / "config.json").write_text(json.dumps(options), encoding="utf-8")
    SafeTensors.save(root / "model.safetensors", {k: t.contiguous() for k, t in weights.items()})
    return root, request.param


def _worker(*args):
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_kimi_k25", *map(str, args)],
        cwd=Path(__file__).resolve().parents[1], check=True, timeout=180,
    )


def _media_requests():
    rng = torch.Generator().manual_seed(792)
    image = torch.randn(12, 3, 2, 2, generator=rng)
    video = torch.randn(28, 3, 2, 2, generator=rng)
    images = torch.tensor([[1, 2, 4], [1, 2, 2]])
    videos = torch.tensor([[2, 4, 2], [3, 2, 2]])
    visual = [_IMAGE, _IMAGE, _IMAGE, 4, _VIDEO, _VIDEO, _VIDEO]
    args = {"pixel_values": image, "image_grid_thw": images, "pixel_values_videos": video, "video_grid_thw": videos}
    return (
        (torch.tensor([[1, *visual, 8, 9]]), args),
        (torch.tensor([[1, *visual, 8, 9]]), {**args, "pixel_values": -image, "pixel_values_videos": video.flip(0)}),
        (torch.tensor([[1, 9, 10, 11]]), {}),
    )


def _reference_weights(model, state):
    from tests.test_standalone_minimax_m3 import _load_text_reference

    text_prefix = "model.language_model."
    language = {k.removeprefix(text_prefix): v for k, v in state.items() if k.startswith(text_prefix)}
    _load_text_reference(model.model.language_model, language, {"num_local_experts": model.config.text_config.n_routed_experts})
    vision = {}
    for name in model.model.vision_tower.state_dict():
        canonical = name.replace("patch_embed.pos_emb.position_embeddings", "position_embedding")
        for original, runtime in (("patch_embed.proj.", "patch_embed."), ("final_layernorm.", "final_norm."),
                                  (".q_proj.", ".q."), (".k_proj.", ".k."), (".v_proj.", ".v.")):
            canonical = canonical.replace(original, runtime)
        vision[name] = state["model.vision_tower." + canonical]
    model.model.vision_tower.load_state_dict(vision, strict=True)
    projector = {
        name: state["model.mm_projector." + name.replace("in_proj.", "linear_1.").replace("out_proj.", "linear_2.")]
        for name in model.model.mm_projector.state_dict()
    }
    model.model.mm_projector.load_state_dict(projector, strict=True)
    model.lm_head.weight.copy_(state["lm_head.weight"])


@pytest.fixture(scope="module")
def packed(source):
    directory, mode = source
    path = directory / "packed"
    _worker("convert", directory, path, mode)
    return path


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
@torch.inference_mode()
def test_kimi_k25_packed_runtime(source, packed, tmp_path, device):
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_kimi_k25_local_port import PackagedKimi
    from tests.test_standalone_beam import unpack_weights

    destination = tmp_path / "observed.safetensors"
    _worker("load", packed, destination, device)
    actual = load_file(destination)
    state = dict(checkpoint_tensors(packed))
    directory, mode = source
    fmt = "gemm" if mode == "gemm" else "gptq_v2"
    if mode == "publisher":
        publisher = dict(checkpoint_tensors(directory))
        experts = 0
        for name, words in publisher.items():
            if not name.endswith(".weight_packed"):
                continue
            experts += 1
            original = name.removesuffix("weight_packed")
            owner = original.replace("language_model.model.", "model.language_model.")
            # Published experts keep the released ``*_proj`` leaves; the
            # runtime registers the canonical ``gate``/``up``/``down``.
            for released, canonical in (
                (".gate_proj.", ".gate."), (".up_proj.", ".up."), (".down_proj.", ".down."),
            ):
                owner = owner.replace(released, canonical)
            assert torch.equal(state[owner + "qweight"], words.T)
            assert torch.equal(state[owner + "scales"], publisher[original + "weight_scale"].T)
            assert (state[owner + "qzeros"] == -2004318072).all()
        assert experts == 12
        attn = "layers.1.self_attn.q_a_proj.weight"
        assert torch.equal(state["model.language_model." + attn], publisher["language_model.model." + attn])
    if mode == "calibrated":
        order = state["model.language_model.layers.0.self_attn.q_a_proj.g_idx"]
        assert not torch.equal(order, torch.arange(64, dtype=torch.int32) // _GROUP)
    reference = PackagedKimi(_config()).eval().to(device)
    _reference_weights(reference, unpack_weights(state, fmt, _GROUP, torch.float32))
    for i, (ids, options) in enumerate(_media_requests()):
        ids = ids.to(device)
        media = {key: value.to(device) for key, value in options.items()}
        direct = reference(ids, **media, use_cache=True)
        token = direct.logits[:, -1:].argmax(-1)
        cached = reference(token, cache=direct.cache, use_cache=True).logits
        torch.testing.assert_close(actual[f"{i}.prefill"], direct.logits.cpu(), atol=4e-5, rtol=4e-4)
        torch.testing.assert_close(actual[f"{i}.cached"], cached.cpu(), atol=4e-5, rtol=4e-4)
        assert actual[f"{i}.emitted"].tolist() == [token.item(), cached[:, -1:].argmax(-1).item()]
        if options:
            images = reference.get_image_features(media["pixel_values"], media["image_grid_thw"]).pooler_output
            videos = reference.get_video_features(media["pixel_values_videos"], media["video_grid_thw"]).pooler_output
            torch.testing.assert_close(actual[f"{i}.images"], torch.cat(images).cpu(), atol=4e-6, rtol=4e-4)
            torch.testing.assert_close(actual[f"{i}.videos"], torch.cat(videos).cpu(), atol=4e-6, rtol=4e-4)


@pytest.mark.parametrize("source", ["publisher"], indirect=True)
def test_kimi_k25_publisher_rejects_invalid_shape_payload(source, tmp_path):
    directory, _ = source
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    damaged = tmp_path / "damaged"
    damaged.mkdir()
    (damaged / "config.json").write_bytes((directory / "config.json").read_bytes())
    state = dict(checkpoint_tensors(directory))
    owner = "language_model.model.layers.1.mlp.experts.0.gate_proj.weight_shape"
    state[owner] = state[owner] - torch.tensor([0, 1])
    SafeTensors.save(damaged / "model.safetensors", state)
    output = tmp_path / "packed"
    with pytest.raises(ValueError, match="shape payload"):
        quantize_checkpoint(damaged, output, group_size=32, checkpoint_format="gptq_v2")
    assert not output.exists()


def test_kimi_k25_released_vision_inventory():
    from datashoal.safetensors import WireTensor
    from datashoal.torch_ranges import TensorRef

    from gptqmodel_torch.checkpoint import CheckpointIndexView
    from gptqmodel_torch.kimi_k25 import StandaloneKimiK25
    from tests.test_kimi_k25_local_port import TOKENIZER_FIXTURES, PackagedKimi, released_state

    original = json.loads((TOKENIZER_FIXTURES / "upstream_config.json").read_text())
    config = _config()
    config.text_config.hidden_size = original["text_config"]["hidden_size"]
    config.vision_config.hidden_size = original["vision_config"]["vt_hidden_size"]
    config.vision_config.num_attention_heads = original["vision_config"]["vt_num_attention_heads"]
    config.vision_config.intermediate_size = original["vision_config"]["vt_intermediate_size"]
    config.vision_config.num_hidden_layers = original["vision_config"]["vt_num_hidden_layers"]
    config.vision_config.patch_size = original["vision_config"]["patch_size"]
    config.vision_config.pos_emb_height = original["vision_config"]["init_pos_emb_height"]
    config.vision_config.pos_emb_width = original["vision_config"]["init_pos_emb_width"]
    config.projection_hidden_size = original["vision_config"]["mm_hidden_size"]
    options = config.to_dict()
    options["vision_config"] = original["vision_config"]
    options["quantization_config"] = {"quant_method": "gptq", "bits": 4, "group_size": 32, "format": "gptq_v2"}
    with torch.device("meta"):
        reference, runtime = PackagedKimi(config), StandaloneKimiK25(options)
        released = {name: tuple(tensor.shape) for name, tensor in released_state(reference).items()
                    if not name.startswith("language_model.")}
    encoded = json.dumps(released, sort_keys=True, separators=(",", ":")).encode()
    assert len(released) == 335
    assert sha256(encoded).hexdigest() == "3f79c85430751197b42339ff8b3d36576b7c72d8a083e6c1f7430c988df67704"
    refs = {name: TensorRef(name, "", WireTensor("BF16", shape, 0, 2 * math.prod(shape)), ())
            for name, shape in released.items()}
    mapped = runtime.normalize_checkpoint_index(CheckpointIndexView(refs)).refs
    actual = {name: tuple(value.shape) for name, value in runtime.state_dict().items()
              if name.startswith(("model.vision_tower.", "model.mm_projector."))}
    assert {name: value.shape for name, value in mapped.items()} == actual


def test_kimi_k25_released_state_fuses_vision_qkv():
    from tests.test_kimi_k25_local_port import PackagedKimi, released_state

    model = PackagedKimi(_config()).eval()
    released = released_state(model)
    heads = model.config.vision_config.num_attention_heads

    def permute(tensor):
        shape = tensor.shape
        return tensor.reshape(heads, 2, shape[0] // heads // 2, *shape[1:]).transpose(1, 2).reshape(shape)

    for index, layer in enumerate(model.model.vision_tower.layers):
        for suffix in ("weight", "bias"):
            expected = torch.cat([
                permute(getattr(layer.self_attn.q, suffix)),
                permute(getattr(layer.self_attn.k, suffix)),
                getattr(layer.self_attn.v, suffix),
            ])
            actual = released[f"vision_tower.encoder.blocks.{index}.wqkv.{suffix}"]
            torch.testing.assert_close(actual, expected)
            assert not any(
                f"vision_tower.encoder.blocks.{index}.attn.{projection}.{suffix}" in released
                for projection in "qkv"
            )


@torch.inference_mode()
def _run(mode, source, destination, argument):
    _block_model_dependencies()
    if mode == "convert":
        from gptqmodel_torch.checkpoint import quantize_checkpoint

        calibration = [{"input_ids": ids, **media} for ids, media in _media_requests()]
        options = {"calibration_data": calibration, "desc_act": True} if argument == "calibrated" else {}
        quantize_checkpoint(
            source, destination, group_size=_GROUP, checkpoint_format="gemm" if argument == "gemm" else "gptq_v2",
            **options,
        )
        assert "compressed_tensors" not in sys.modules
        return
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(source, device=argument, dtype=torch.float32)
    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    result, emitted = {}, [[], [], []]
    for i, (ids, options) in enumerate(_media_requests()):
        ids = ids.to(argument)
        media = {key: value.to(argument) for key, value in options.items()}
        first = model(ids, **media, use_cache=True)
        result[f"{i}.prefill"] = first.logits.cpu()
        token = first.logits[:, -1:].argmax(-1)
        result[f"{i}.cached"] = model(token, use_cache=True, cache=first.cache).logits.cpu()
        dispatcher.submit(i, ids[0].tolist(), max_new_tokens=2, processor_inputs=media or None)
        if media:
            result[f"{i}.images"] = model.get_image_features(media["pixel_values"], media["image_grid_thw"]).cpu()
            result[f"{i}.videos"] = model.get_video_features(media["pixel_values_videos"], media["video_grid_thw"]).cpu()
            combined = torch.cat((media["pixel_values"], media["pixel_values_videos"]))
            grids = torch.cat((media["image_grid_thw"], media["video_grid_thw"]))
            unified_ids = ids.masked_fill(ids == _VIDEO, _IMAGE)
            torch.testing.assert_close(model(unified_ids, pixel_values=combined, grid_thws=grids).logits, first.logits)
    for _ in range(18):
        for ident, token, finished in dispatcher.step():
            emitted[ident].append(token)
            assert finished == (len(emitted[ident]) == 2)
    result.update({f"{i}.emitted": torch.tensor(values) for i, values in enumerate(emitted)})
    assert not torch.equal(result["0.prefill"], result["1.prefill"])
    SafeTensors.save(destination, result)


if __name__ == "__main__":
    torch.set_num_threads(2)
    _run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
