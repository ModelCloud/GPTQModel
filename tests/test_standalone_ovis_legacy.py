# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed legacy Ovis media expansion and fixed-grid AIMv2 checkpoint layouts."""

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
_VARIANTS = ("clip-llama", "clip-qwen2", "s2-gemma2", "adaptive-llama", "partition-gemma2", "publisher", "community")
_GROUP = 16
_AIM_KEYS = {
    "embeddings.patch_embedding.": "preprocessor.patchifier.proj.",
    "embeddings.rms_norm.": "preprocessor.patchifier.norm.",
    "embeddings.position_embedding.": "preprocessor.pos_embed.",
    "encoder.layers.": "trunk.blocks.",
    "rms_norm.": "trunk.post_trunk_norm.",
}
_AIM_COMPONENTS = {
    "rms_norm1": "norm_1", "rms_norm2": "norm_2", "attention": "attn",
    "ffn.gate_proj": "mlp.fc1", "ffn.down_proj": "mlp.fc2",
    "ffn.up_proj": "mlp.fc3", "attn.out_proj": "attn.proj",
    # Canonical port spellings.
    "ffn.gate": "mlp.fc1", "ffn.up": "mlp.fc3", "ffn.down": "mlp.fc2",
    "mlp.gate": "mlp.fc1", "mlp.up": "mlp.fc3", "mlp.down": "mlp.fc2",
    "input_layernorm": "norm_1", "post_attn_layernorm": "norm_2",
    "self_attn.out": "attn.proj",
}


_LEGACY_INVENTORY = json.loads((_ROOT / "tests/fixtures/ports/ovis/release_inventory.json").read_text())
_AIM_RELEASES = {
    # text width, intermediate width, vocabulary, layers, attention heads, key/value heads, tied
    # vision width, intermediate width, attention heads, physical tensor count, header hash
    "1B": ((896, 4864, 151936, 24, 14, 2, True), (1024, 2816, 8), 468,
           "49b0a679f12019846f28d35970704dbe7f14ac4e618671cb9d8d5ddc2d1f2d4e"),
    "2B": ((1536, 8960, 151936, 28, 12, 2, True), (1024, 2816, 8), 516,
           "d2d18f467061adfc2786d3979fc4f46e0c06a24d089a582aa438743e6afa901f"),
    "4B": ((2048, 11008, 151936, 36, 16, 2, True), (1536, 4096, 12), 612,
           "c41d53a50ef0c692b744892b87193e3523c95db34601e939911c4a1d89ec12bf"),
    "8B": ((3584, 18944, 152064, 28, 28, 4, False), (1536, 4096, 12), 516,
           "ef058fe06af47343d176c0d738929601f8e08be82f509a4cd3dbcb44b01d5343"),
    "16B": ((5120, 13824, 152064, 48, 40, 8, False), (1536, 4096, 12), 756,
            "6cdf16e3fbc33eaebcdd777a77d3082dfa3bd72ddfa8b3f4f39fa92123a4150e"),
    "34B": ((5120, 27648, 152064, 64, 40, 8, False), (2048, 5632, 16), 948,
            "23b0eca4455b7e9ad7906ad981cc8b86438aaf4ce625a85078d2903c9f238ed1"),
    "community": ((896, 4864, 151936, 24, 14, 2, True), (1024, 2816, 8), 515,
                  "5da236229dcaca31dae01ba6f2f8561cfd75bced33f13ac30ad8efca8124282a"),
}
_QUANT_META = {"bits": 4, "group_size": 128, "quant_method": "gptq", "checkpoint_format": "gptq_v2"}


@pytest.mark.parametrize("name", sorted(_LEGACY_INVENTORY))
def test_ovis1_pinned_archive_inventory(name):
    from gptqmodel.models.ports.ovis.configuration_ovis import OvisConfig
    from gptqmodel_torch.checkpoint import _source_shapes, checkpoint_tied_keys
    from gptqmodel_torch.ovis_legacy import StandaloneLegacyOvis
    from tests.module_tree.test_ovis_local_port import _released_key

    release = _LEGACY_INVENTORY[name]
    config = OvisConfig(**release["config"]).to_dict() | {"quantization_config": _QUANT_META}
    with torch.device("meta"):
        model = StandaloneLegacyOvis(config)
    shapes, projections = _source_shapes(model)
    tied = checkpoint_tied_keys(model)
    if tied and len(shapes) != release["tensors"]:
        del shapes[tied[1]]
    assert len(shapes) == release["tensors"]
    assert len(projections) == 7 * len(model.llm.model.layers)
    # The pinned archive uses released spellings; map the canonical runtime
    # names back before hashing.
    released = {_released_key(key): shape for key, shape in shapes.items()}
    assert hashlib.sha256("\n".join(sorted(released)).encode()).hexdigest() == release["keys_sha256"]
    if release["shapes_sha256"]:
        digest = hashlib.sha256(json.dumps(sorted(released.items()), separators=(",", ":")).encode()).hexdigest()
        assert digest == release["shapes_sha256"]


@pytest.mark.parametrize("name", _AIM_RELEASES)
def test_ovis2_pinned_archive_inventory(name):
    from gptqmodel_torch.checkpoint import _source_shapes, checkpoint_tied_keys
    from gptqmodel_torch.ovis_legacy import StandaloneLegacyOvis

    text_shape, vision_shape, count, expected = _AIM_RELEASES[name]
    text_fields = ("hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers", "num_attention_heads",
                   "num_key_value_heads", "tie_word_embeddings")
    text = {"model_type": "qwen2", **dict(zip(text_fields, text_shape, strict=True))}
    width, intermediate, heads = vision_shape
    vision = {"image_size": 448, "hidden_size": width, "intermediate_size": intermediate, "num_attention_heads": heads}
    visual = {"hidden_stride": 2, "vocab_size": 65536}
    if name == "community":
        config = {"model_type": "ovis2", "text_config": text, "vision_config": vision | visual}
    else:
        config = {"model_type": "ovis", "llm_config": text,
                  "visual_tokenizer_config": visual | {"model_type": "aimv2_visual_tokenizer",
                                                       "backbone_config": vision | {"model_type": "aimv2"}}}
    with torch.device("meta"):
        model = StandaloneLegacyOvis(config | {"quantization_config": _QUANT_META})
    shapes, projections = _source_shapes(model)
    if name == "community":
        del shapes[checkpoint_tied_keys(model)[1]]
    # Hash the released checkpoint spellings published by the writer.
    shapes = {model.checkpoint_export_key(key): shape for key, shape in shapes.items()}
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert (len(shapes), len(projections), digest) == (count, 7 * text_shape[3], expected)


def test_pinned_ovis15_distinct_text_tables(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gptqmodel.models.ports.ovis.configuration_ovis import OvisConfig
    from gptqmodel_torch.checkpoint import _weight_map_digest, checkpoint_tied_keys
    from gptqmodel_torch.ovis_legacy import _LEGACY_TABLES, StandaloneLegacyOvis

    source = _LEGACY_INVENTORY["Ovis1.5-Gemma2-9B"]["config"]
    config = OvisConfig(**source).to_dict() | {"quantization_config": _QUANT_META}
    weight_map = dict(zip(_LEGACY_TABLES, ("input.safetensors", "output.safetensors"), strict=True))
    index = SimpleNamespace(refs={
        key: SimpleNamespace(path=str(tmp_path / path), shape=(256000, 3584), dtype=torch.bfloat16)
        for key, path in weight_map.items()
    })
    with torch.device("meta"):
        unchanged = StandaloneLegacyOvis.from_dense_index(config, index)
    assert checkpoint_tied_keys(unchanged) == ("llm.model.token_embedding.weight", "llm.lm_head.weight")
    monkeypatch.setattr("gptqmodel_torch.ovis_legacy._GEMMA15_RELEASE_SHARD_MAP", _weight_map_digest(weight_map))
    with torch.device("meta"):
        corrected = StandaloneLegacyOvis.from_dense_index(config, index)
        reloaded = StandaloneLegacyOvis(corrected.packed_config)
    assert config["llm_config"].get("tie_word_embeddings", True)
    assert corrected.packed_config["llm_config"]["tie_word_embeddings"] is False
    for model in (corrected, reloaded):
        assert checkpoint_tied_keys(model) is None
        assert model.llm.model.token_embedding.weight is not model.llm.lm_head.weight


def _reference(variant):
    if variant not in ("publisher", "community"):
        from tests.test_ovis_local_port import tiny_model

        return tiny_model(variant)
    from gptqmodel.models.ports.native.ovis2.configuration_ovis2 import Ovis2Config
    from gptqmodel.models.ports.native.ovis2.modeling_ovis2 import Ovis2ForConditionalGeneration

    config = Ovis2Config(
        hidden_size=32, vocab_size=80, tie_word_embeddings=False, image_token_id=70,
        visual_indicator_token_ids=(71, 72, 73, 74, 75),
        text_config={"model_type": "qwen2", "hidden_size": 32, "intermediate_size": 64, "vocab_size": 80,
                     "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2},
        vision_config={"hidden_size": 16, "intermediate_size": 32, "image_size": 6, "patch_size": 2,
                       "num_hidden_layers": 2, "num_attention_heads": 2, "vocab_size": 32, "hidden_stride": 2},
    )
    config._attn_implementation = "eager"
    return Ovis2ForConditionalGeneration(config).eval()


def _publisher_slot(key):
    if key.startswith("model.language_model."):
        return "llm.model." + key.removeprefix("model.language_model.")
    if key.startswith("lm_head."):
        return "llm." + key
    if key == "model.visual_embeddings_table.weight":
        return "vte.weight"
    if key.startswith("model.vision_tower.head_"):
        body = key.removeprefix("model.vision_tower.head_")
        return "visual_tokenizer.head." + ("0." if body.startswith("linear") else "1.") + body.split(".")[-1]
    body = key.removeprefix("model.vision_tower.transformer.")
    for before, after in _AIM_KEYS.items():
        if body.startswith(before):
            body = after + body.removeprefix(before)
            break
    for before, after in _AIM_COMPONENTS.items():
        body = body.replace("." + before + ".", "." + after + ".")
    if body == "preprocessor.pos_embed.weight":
        body = "preprocessor.pos_embed"
    return "visual_tokenizer.backbone." + body


def _tensor_layout(tensors, *, to_publisher):
    result, qkv = {}, {}
    for key, original in tensors.items():
        name = _publisher_slot(key)
        for index, (container, part) in enumerate((
            ("attn", "q_proj"), ("attn", "k_proj"), ("attn", "v_proj"),
            ("self_attn", "q"), ("self_attn", "k"), ("self_attn", "v"),
        )):
            marker = f".{container}.{part}."
            if marker in name and name.startswith("visual_tokenizer.backbone."):
                fused = name.replace(marker, ".attn.qkv.")
                slot = index % 3
                if to_publisher:
                    qkv.setdefault(fused, {})[slot] = original
                else:
                    result[key] = original[fused].chunk(3)[slot]
                break
        else:
            if to_publisher:
                result[name] = original.unsqueeze(0) if name.endswith("pos_embed") else original
            else:
                result[key] = original[name].squeeze(0) if name.endswith("pos_embed") else original[name]
    for name, parts in qkv.items():
        result[name] = torch.cat([parts[i] for i in range(3)])
    return result


def _requests(variant, *, oracle=False):
    generator = torch.Generator().manual_seed(656)
    channels = 15 if variant.startswith(("s2", "adaptive")) else 3
    crops = torch.randn(2, channels, 6, 6, generator=generator)
    if variant.startswith("adaptive"):
        crops[1, -1, -1, -1] = torch.inf
    if variant in ("publisher", "community"):
        if variant == "publisher" and not oracle:
            one, two = [-301, -300, -302], [-301, -300, -302, 4, -303, -300, -305]
        else:
            one, two = [71, *([70] * 4), 72], [71, *([70] * 4), 72, 4, 73, *([70] * 4), 75]
    elif variant.startswith("partition"):
        one, two = [-301, -300, -302], [-301, -300, -302, 4, -303, -300, -305]
    else:
        one, two = [-200], [-200, 4, -200]

    def prepared(pixels):
        return pixels if variant == "community" or variant == "publisher" and oracle else [pixels]

    return {
        "text": (torch.tensor([[1, 4, 5, 6, 7, 8]]), None),
        "image": (torch.tensor([[1, *one, 5, 8]]), prepared(crops[:1])),
        "other": (torch.tensor([[1, *one, 5, 8]]), prepared(crops[1:])),
        "frames": (torch.tensor([[1, *two, 5, 8]]), prepared(crops)),
    }


@torch.inference_mode()
def _trace(model, requests, device):
    outputs, direct = {}, {}
    for label, (ids, pixels) in requests.items():
        if torch.is_tensor(pixels):
            pixels = pixels.to(device)
        elif pixels is not None:
            pixels = [value.to(device) for value in pixels]
        first = model(ids.to(device), pixel_values=pixels, use_cache=True)
        token = first.logits[:, -1:].argmax(-1)
        mask = torch.ones((ids.size(0), first.logits.size(1) + 1), dtype=torch.long, device=device)
        second = model(token, cache=first.cache, attention_mask=mask, use_cache=True)
        outputs[f"{label}.prefill"] = first.logits.cpu()
        outputs[f"{label}.cached"] = second.logits.cpu()
        direct[label] = [token.item(), second.logits[:, -1:].argmax(-1).item()]
    return outputs, direct


def _worker(source, packed, output, variant, fmt, device):
    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    torch.set_num_threads(1)
    quantize_checkpoint(source, packed, group_size=_GROUP, checkpoint_format=fmt)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    requests = _requests(variant)
    outputs, direct = _trace(model, requests, device)
    image_ids, image_pixels = requests["image"]
    if isinstance(image_pixels, list):
        ids = image_ids.to(device)
        crops = image_pixels[0]  # Exercise direct CPU crop input on either model device.
        for values in (crops, crops.unsqueeze(0)):
            result = model(ids, pixel_values=values).logits.cpu()
            torch.testing.assert_close(result, outputs["image.prefill"], atol=0, rtol=0)
        with pytest.raises(ValueError, match="image atoms and visual crops"):
            model(ids.repeat(2, 1), pixel_values=[None, crops.repeat(2, 1, 1, 1)])
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    for label, (ids, pixels) in requests.items():
        inputs = None if pixels is None else {"input_ids": ids, "pixel_values": pixels}
        dispatch.submit(label, ids[0].tolist(), max_new_tokens=2, processor_inputs=inputs)
    emitted = {label: [] for label in direct}
    for _ in range(20):
        for label, token, done in dispatch.step():
            emitted[label].append(token)
            assert done == (len(emitted[label]) == 2)
    assert emitted == direct
    assert not torch.equal(outputs["other.prefill"], outputs["image.prefill"])
    dispatch.submit("repeat", requests["text"][0][0].tolist(), max_new_tokens=2)
    dispatch._admit()
    assert dispatch._active["repeat"].position > 0
    assert [token for _ in range(8) for _, token, _ in dispatch.step()] == direct["text"]
    if isinstance(image_pixels, list):
        ids, mask = model.expand_crops(image_ids.to(device), None, image_pixels)
        embeddings = model.embed_media(ids, image_pixels)
        # Keep the completed suffix of an oversized media prompt, as the original generator does.
        model.max_length = 3
        short = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()))
        short.submit("short", image_ids[0].tolist(), max_new_tokens=1, processor_inputs={"pixel_values": image_pixels})
        short._admit()
        assert short._active["short"].tokens == ids[0, -3:].tolist()
        expected = model._text_forward(inputs_embeds=embeddings[:, -3:], attention_mask=mask[:, -3:])
        assert short.step() == [("short", expected.logits[:, -1].argmax(-1).item(), True)]
    SafeTensors.save(output, outputs)


@pytest.mark.parametrize("variant", _VARIANTS)
@pytest.mark.parametrize("fmt", ("gemm", "gptq_v2"))
@pytest.mark.parametrize("device", ("cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
)))
def test_packed_prompt_expansion_and_interleaved_generation(tmp_path, variant, fmt, device):
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_standalone_beam import unpack_weights

    torch.manual_seed(84)
    model = _reference(variant)
    config = model.config.to_dict()
    tensors = dict(model.state_dict())
    if variant == "publisher":
        options = config.pop("vision_config") | {"model_type": "aimv2_visual_tokenizer"}
        options["backbone_config"] = options.copy() | {"model_type": "aimv2"}
        config.update(model_type="ovis", architectures=["Ovis"], llm_config=config.pop("text_config"),
                      visual_tokenizer_config=options)
        tensors = _tensor_layout(tensors, to_publisher=True)
    config["auto_map"] = {"AutoModel": "untrusted.Invalid"}
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config))
    SafeTensors.save(source / "model.safetensors", {name: value.contiguous() for name, value in tensors.items()})
    packed, output = tmp_path / "packed", tmp_path / "traces.safetensors"
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_ovis_legacy", str(source), str(packed), str(output),
         variant, fmt, device], cwd=_ROOT, check=True, timeout=120,
    )
    saved = dict(checkpoint_tensors(packed))
    weights = [name for name in saved if name.endswith(".qweight")]
    assert len(weights) == 14
    assert all(key.startswith(("llm.model.layers.", "model.language_model.layers.")) for key in weights)
    dense = unpack_weights(saved, fmt, _GROUP, torch.float32)
    if variant == "publisher":
        dense = _tensor_layout(dict.fromkeys(model.state_dict(), dense), to_publisher=False)
    else:
        # The packed runtime keeps the released CLIP/SigLIP ``fc1``/``fc2``
        # vision MLP names; the vendored port registers canonical up/down.
        mapped = {}
        for key, value in dense.items():
            if "vision_model." in key:
                key = (
                    key.replace(".mlp.fc1.", ".mlp.up.")
                    .replace(".mlp.fc2.", ".mlp.down.")
                    .replace(".head.attention.", ".head.self_attn.")
                )
            elif key.startswith("model.vision_tower."):
                key = (
                    key.replace(".attention.q_proj.", ".self_attn.q.")
                    .replace(".attention.k_proj.", ".self_attn.k.")
                    .replace(".attention.v_proj.", ".self_attn.v.")
                    .replace(".attention.out_proj.", ".self_attn.out.")
                    .replace(".ffn.gate_proj.", ".mlp.gate.")
                    .replace(".ffn.up_proj.", ".mlp.up.")
                    .replace(".ffn.down_proj.", ".mlp.down.")
                    .replace(".rms_norm1.", ".input_layernorm.")
                    .replace(".rms_norm2.", ".post_attn_layernorm.")
                )
            mapped[key] = value
        dense = mapped
    if "llm.lm_head.weight" in model.state_dict() and "llm.lm_head.weight" not in dense:
        embedding = (
            "llm.model.token_embedding.weight"
            if "llm.model.token_embedding.weight" in dense
            else "llm.model.embed_tokens.weight"
        )
        dense["llm.lm_head.weight"] = dense[embedding]
    model.load_state_dict(dense, strict=True)
    if variant == "publisher":
        # Publisher visual_tokenizer uses the recorded last block state before this normalization.
        model.model.vision_tower.transformer.rms_norm = torch.nn.Identity()
    model.to(device)
    expected, _ = _trace(model, _requests(variant, oracle=True), device)
    with SafeTensors.load(output) as traces:
        for name, logits in expected.items():
            got = traces.torch(name)
            torch.testing.assert_close(got, logits, rtol=3e-4, atol=3e-5, msg=lambda error: f"{name}: {error}")
            assert torch.equal(got.argmax(-1), logits.argmax(-1))


if __name__ == "__main__":
    _worker(*(Path(value) for value in sys.argv[1:4]), *sys.argv[4:])
