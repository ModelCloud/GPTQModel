# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ovis checkpoint layouts, soft visual vocabulary, cache and isolated dispatch."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


_ROOT = Path(__file__).resolve().parents[1]
_GROUP = 16


# Sorted canonical runtime names and shapes for each pinned release inventory.
_RELEASES = {
    "2B": (751, 196, "001546be6244d59d9f2e8832f1db308ebd65322599114bb082741238c4a5131a"),
    "9B": (840, 252, "8adf2cead5589a097b2cadfae1a6ddc063ab8aa995bfd3812b55e6d0324b1a2c"),
    "30B": (19308, 18624, "26e89d90092d4f6c9943aca9b1e7b1aa932048c50425588ff277b2c15da0df46"),
    "80B": (74832, 73992, "1824dcbe4810aa83f74e4125d0d2b86a3cdf6ea54c619502bf18d981fde7d18f"),
}


@pytest.mark.parametrize("release", _RELEASES)
def test_exact_released_safetensors_inventory(release):
    from gptqmodel_torch.checkpoint import _source_shapes, checkpoint_tied_keys
    from gptqmodel_torch.ovis_navit import StandaloneOvisNaViT

    if release in ("2B", "9B"):
        from tests.module_tree.test_ovis2_5_local_port import _LLM, _VIT, RELEASES

        text = _LLM | RELEASES[release][0]
        config = {"model_type": "ovis2_5", "llm_config": text, "vit_config": _VIT}
    else:
        path = _ROOT / "tests/fixtures/ports/ovis2_6_moe/fixtures" / f"{release}_config.json"
        config = json.loads(path.read_text())
    config["quantization_config"] = {"bits": 4, "group_size": 128, "quant_method": "gptq",
                                     "checkpoint_format": "gptq_v2"}
    with torch.device("meta"):
        model = StandaloneOvisNaViT(config)
    shapes, projections = _source_shapes(model)
    tied = checkpoint_tied_keys(model)
    assert bool(tied) == (release == "2B")
    if tied:
        del shapes[tied[1]]
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert (len(shapes), len(projections), digest) == _RELEASES[release]


def test_unindexed_ovis_norm_requires_exact_release_map_shard_and_geometry(tmp_path, monkeypatch):
    from gptqmodel_torch.checkpoint import _OVIS26_FINAL_VISION_NORM, _checkpoint_index, _weight_map_digest

    shard = "model-00013-of-00013.safetensors"
    keys = _OVIS26_FINAL_VISION_NORM
    tensors = {"example.weight": torch.zeros(4)} | {key: torch.zeros(1152, dtype=torch.bfloat16) for key in keys}
    weight_map = {"example.weight": shard}
    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"weight_map": weight_map}))
    SafeTensors.save(tmp_path / shard, tensors)
    with pytest.raises(ValueError, match="do not match"):
        _checkpoint_index(tmp_path, model_type="ovis2_6_moe")
    monkeypatch.setattr("gptqmodel_torch.checkpoint._OVIS26_MOE_RELEASE_SHARD_MAP_SHA256", _weight_map_digest(weight_map))
    assert set(_checkpoint_index(tmp_path, model_type="ovis2_6_moe").keys()) == tensors.keys()
    with pytest.raises(ValueError, match="do not match"):
        _checkpoint_index(tmp_path, model_type="ovis2_6_next")
    tensors[min(keys)] = torch.zeros(1152, dtype=torch.float32)
    SafeTensors.save(tmp_path / shard, tensors)
    with pytest.raises(ValueError, match="do not match"):
        _checkpoint_index(tmp_path, model_type="ovis2_6_moe")


def test_nonfinite_unused_norm_is_preserved_and_active_vision_weights_are_rejected(tmp_path):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
    from tests.test_ovis2_6_moe_local_port import CASES, tiny_config

    definition, config_class = CASES[1]
    config = tiny_config(config_class).to_dict()
    config["vit_config"].update(hidden_size=1152, num_attention_heads=16, num_hidden_layers=1)
    source_model = definition.loader.build(config_class.from_dict(config), dtype=torch.bfloat16)
    tensors = source_model.state_dict()
    prefix = "visual_tokenizer.vit.vision_model"
    # #7759 renamed the preserved-but-unused norm to the canonical spelling.
    # The released archive keeps ``post_layernorm``; both must be allowed.
    archive = f"{prefix}.final_layernorm.bias"
    released_archive = f"{prefix}.post_layernorm.bias"
    active = f"{prefix}.embeddings.patch_embedding.bias"
    tensors[archive][0] = float("nan")
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config))
    SafeTensors.save(source / "model.safetensors", tensors)
    packed = tmp_path / "packed"
    quantize_checkpoint(source, packed, group_size=_GROUP)
    saved = dict(checkpoint_tensors(packed))
    assert torch.equal(saved[archive].view(torch.int16), tensors[archive].view(torch.int16))

    tensors[active][0] = float("nan")
    SafeTensors.save(source / "model.safetensors", tensors)
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match="Non-finite dense checkpoint tensor"):
        quantize_checkpoint(source, rejected, group_size=_GROUP)
    assert not rejected.exists()
    model = load_checkpoint(packed, device="cpu", dtype=torch.bfloat16)
    assert model.allows_nonfinite_dense(released_archive, tensors[archive])
    assert not model.allows_nonfinite_dense(archive, tensors[archive].float())
    assert not model.allows_nonfinite_dense(archive, tensors[archive][:1])


def _source(variant):
    if variant == "community":
        from transformers import Ovis2_5Config, Ovis2_5ForConditionalGeneration

        config = Ovis2_5Config(
            text_config={"model_type": "qwen3", "vocab_size": 88, "hidden_size": 32, "intermediate_size": 64,
                             "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8},
            vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
                               "patch_size": 2, "spatial_merge_size": 2, "image_size": 8, "window_size": 4,
                               "vocab_size": 19, "layer_types": ["full_attention", "window_attention"]},
            image_token_id=64, video_token_id=65, image_start_token_id=66, image_end_token_id=67,
            video_start_token_id=68, video_end_token_id=69,
        )
        config._attn_implementation = "eager"
        return Ovis2_5ForConditionalGeneration(config).eval()
    if variant == "publisher":
        from gptqmodel.models.ports.ovis2_5.modeling_ovis2_5 import Ovis2_5
        from tests.test_ovis2_5_local_port import _config

        return Ovis2_5(_config()).eval()
    from tests.test_ovis2_6_moe_local_port import CASES, tiny_config

    definition, config_class = CASES[0 if variant == "moe" else 1]
    config = tiny_config(config_class, fullatt_block_indexes=[0])
    config._attn_implementation = "eager"
    reference = definition.loader.build(config, dtype=torch.float32).eval()
    reference.llm.set_experts_implementation("eager")
    return reference


def _requests(variant):
    generator = torch.Generator().manual_seed(72)
    image_grid, video_grid = torch.tensor([[1, 2, 6]]), torch.tensor([[2, 2, 2]])
    image_pixels = torch.randn(12, 12, generator=generator)
    video_pixels = torch.randn(8, 12, generator=generator)
    if variant == "community":
        image, video = [66, 64, 64, 64, 67], [68, 65, 65, 69]
        image_options = {"pixel_values": image_pixels, "image_grid_thw": image_grid}
        video_options = {"pixel_values_videos": video_pixels, "video_grid_thw": video_grid}
    else:
        image, video = [-301, -300, -300, -300, -302], [-303, -300, -300, -304]
        image_options = {"pixel_values": image_pixels, "grid_thws": image_grid}
        video_options = {"pixel_values": video_pixels, "grid_thws": video_grid}
    if variant == "community":
        mixed = image_options | video_options
    else:
        mixed = {"pixel_values": torch.cat((image_pixels, video_pixels)),
                 "grid_thws": torch.cat((image_grid, video_grid))}
    return {
        "text": (torch.tensor([[1, 4, 5, 6, 7, 8]]), {}),
        "image": (torch.tensor([[1, *image, 3]]), image_options),
        "image_other": (torch.tensor([[1, *image, 3]]), image_options | {"pixel_values": -image_pixels}),
        "video": (torch.tensor([[1, 3, *video, 5]]), video_options),
        "mixed": (torch.tensor([[1, *image, 3, *video, 6]]), mixed),
    }


def _community_names(name):
    prefixes = (
        ("model.language_model.", "llm.model."),
        ("lm_head.", "llm.lm_head."),
        ("model.vision_tower.layers.", "visual_tokenizer.vit.vision_model.encoder.layers."),
        ("model.vision_tower.", "visual_tokenizer.vit.vision_model."),
        ("model.multi_modal_projector.visual_tokenizer.linear.", "visual_tokenizer.head.0."),
        ("model.multi_modal_projector.visual_tokenizer.norm.", "visual_tokenizer.head.1."),
    )
    for prefix, target in prefixes:
        if name.startswith(prefix):
            return target + name.removeprefix(prefix)
    return name


def _oracle_tensors(unpacked, expected, variant):
    state = {}
    for name, value in expected.items():
        if name == "model.multi_modal_projector.visual_embeddings_table.weight":
            state[name] = unpacked["vte.weight"].T
            continue
        key = _community_names(name) if variant == "community" else name
        if key.startswith("visual_tokenizer."):
            key = key.replace(".mlp.up.", ".mlp.fc1.").replace(".mlp.down.", ".mlp.fc2.")
            if variant == "community":
                key = key.replace(".layer_norm1.", ".input_layernorm.").replace(
                    ".layer_norm2.", ".post_attn_layernorm."
                )
                for released, canonical in (
                    (".q_proj.", ".q."), (".k_proj.", ".k."), (".v_proj.", ".v."),
                    (".o_proj.", ".out."), (".out_proj.", ".out."),
                ):
                    key = key.replace(released, canonical)
                key = key.replace(".post_layernorm.", ".final_layernorm.")
        if key == "llm.model.embed_tokens.weight":
            key = "llm.model.token_embedding.weight"
        if variant == "community" and key.startswith("llm.model.layers."):
            for released, canonical in (
                (".q_proj.", ".q."), (".k_proj.", ".k."), (".v_proj.", ".v."),
                (".o_proj.", ".out."), (".out_proj.", ".out."),
                (".gate_proj.", ".gate."), (".up_proj.", ".up."), (".down_proj.", ".down."),
            ):
                key = key.replace(released, canonical)
        if key.endswith(".experts.down"):
            key = key.removesuffix("down") + "down_proj"
        prefix, experts, projection = key.rpartition(".experts.")
        if experts and projection in ("gate_up_proj", "down_proj"):
            parts = ("gate", "up") if projection == "gate_up_proj" else ("down",)
            state[name] = torch.stack([
                torch.cat([unpacked[f"{prefix}.experts.{i}.{part}.weight"] for part in parts], dim=0)
                for i in range(value.size(0))
            ])
            continue
        if key == "llm.lm_head.weight" and key not in unpacked:
            key = "llm.model.token_embedding.weight"
        state[name] = unpacked[key]
    return state


@torch.inference_mode()
def _trace(model, requests, device):
    result = {}
    direct = {}
    for label, (ids, options) in requests.items():
        ids = ids.to(device)
        values = {name: value.to(device) for name, value in options.items()}
        first = model(ids, use_cache=True, **values)
        token = first.logits[:, -1:].argmax(-1)
        second = model(token, cache=first.cache, use_cache=True)
        result[f"{label}.prefill"] = first.logits.cpu()
        result[f"{label}.cached"] = second.logits.cpu()
        direct[label] = [token.item(), second.logits[:, -1:].argmax(-1).item()]
    return result, direct


def _worker(source, packed, output, variant, fmt, device):
    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    torch.set_num_threads(1)
    requests = _requests(variant)
    options = {}
    if fmt == "calibrated":
        fmt = "gptq_v2"
        options = {"desc_act": True, "calibration_data": [
            {"input_ids": ids, **media} for ids, media in requests.values()
        ]}
    quantize_checkpoint(source, packed, group_size=_GROUP, checkpoint_format=fmt, **options)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    traces, direct = _trace(model, requests, device)
    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    for label, (ids, values) in requests.items():
        dispatcher.submit(label, ids[0].tolist(), max_new_tokens=2, processor_inputs=values or None)
    emitted = {label: [] for label in requests}
    for _ in range(16):
        for label, token, done in dispatcher.step():
            emitted[label].append(token)
            assert done == (len(emitted[label]) == 2)
    assert emitted == direct
    assert not torch.equal(traces["image.prefill"], traces["image_other.prefill"])
    dispatcher.submit("repeat", requests["text"][0][0].tolist(), max_new_tokens=2)
    dispatcher._admit()
    assert dispatcher._active["repeat"].position > 0
    assert [token for _ in range(6) for _, token, _ in dispatcher.step()] == direct["text"]
    SafeTensors.save(output, traces)


@pytest.mark.parametrize("variant", ["publisher", "community", "moe", "next"])
@pytest.mark.parametrize("fmt", ["gemm", "gptq_v2", "calibrated"])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
)])
def test_pack_reload_and_dispatch(tmp_path, variant, fmt, device):
    from eager_ssm_kernels import eager_torch_ssm_kernels

    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_standalone_beam import unpack_weights

    torch.manual_seed(987)
    reference = _source(variant)
    source = tmp_path / "source"
    source.mkdir()
    config = reference.config.to_dict()
    config["auto_map"] = {"AutoModel": "untrusted.Invalid"}
    (source / "config.json").write_text(json.dumps(config))
    tensors = {name: value.contiguous() for name, value in reference.state_dict().items()}
    if variant == "moe":
        # The released integrated reader also accepts an export with no final vision norm.
        tensors = {name: value for name, value in tensors.items() if ".vision_model.final_layernorm." not in name}
    SafeTensors.save(source / "model.safetensors", tensors)
    packed, output = tmp_path / "packed", tmp_path / "output.safetensors"
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_ovis_navit", str(source), str(packed),
         str(output), variant, fmt, device], cwd=_ROOT, check=True, timeout=120,
    )
    saved = dict(checkpoint_tensors(packed))
    matrices = [name for name in saved if name.endswith(".qweight")]
    assert len(matrices) == {"publisher": 14, "community": 14, "moe": 26, "next": 30}[variant]
    assert all(name.startswith("llm.model.layers.") for name in matrices)
    if fmt == "calibrated":
        group_map = saved["llm.model.layers.0.mlp.down.g_idx" if variant in ("publisher", "community")
                          else "llm.model.layers.0.mlp.experts.0.down.g_idx"]
        assert not group_map.equal(torch.arange(len(group_map), dtype=group_map.dtype) // _GROUP)
    unpacked = unpack_weights(saved, "gptq_v2" if fmt == "calibrated" else fmt, _GROUP, torch.float32)
    for name, value in reference.state_dict().items():
        if variant == "moe" and ".vision_model.final_layernorm." in name:
            unpacked[name] = value
    reference.load_state_dict(_oracle_tensors(unpacked, reference.state_dict(), variant), strict=True)
    reference.to(device)
    with eager_torch_ssm_kernels():
        expected, _ = _trace(reference, _requests(variant), device)
    with SafeTensors.load(output) as file:
        for name, value in expected.items():
            got = file.torch(name)
            torch.testing.assert_close(got, value, rtol=3e-4, atol=2e-5)
            assert torch.equal(got.argmax(-1), value.argmax(-1))


if __name__ == "__main__":
    _worker(*(Path(value) for value in sys.argv[1:4]), *sys.argv[4:])
