# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Unlimited-OCR task, legacy conversion and public lifecycle qualification."""

import copy
import json

import pcre
import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.models.definitions.unlimited_ocr import UnlimitedOCRQModel
from gptqmodel.models.ports.native.unlimited_ocr.configuration_unlimited_ocr import UnlimitedOcrConfig
from gptqmodel.models.ports.native.unlimited_ocr.modeling_unlimited_ocr import UnlimitedOcrForConditionalGeneration
from gptqmodel.utils.loading import load_model_config
from tests.port_assets import PORTS, read_port_asset


UNUSED_PATCH_NAME = "model.vision_model.embeddings.patch_embedding.weight"


def asset(name):
    """Released Unlimited-OCR asset from tests/fixtures/ports or the pinned Hub revision."""
    return read_port_asset(PORTS / "unlimited_ocr" / "fixtures" / name)


def legacy_key(name):
    """Independent inverse of the inspected Baidu names (not HF conversion helpers)."""
    name = name.replace("model.vision_tower.sam_encoder.", "model.sam_model.")
    name = name.replace("model.vision_tower.vision_encoder.", "model.vision_model.")
    name = name.replace("model.language_model.", "model.")
    name = name.replace("model.view_separator", "model.view_seperator")
    name = name.replace("model.multi_modal_projector.", "model.projector.layers.")
    if name.startswith("model.sam_model."):
        name = pcre.sub(r"layers\.(\d+)\.layer_norm([12])\.", r"blocks.\1.norm\2.", name)
        name = pcre.sub(r"layers\.(\d+)\.(attn|mlp)\.", r"blocks.\1.\2.", name)
        for a, b in [("patch_embed.projection.", "patch_embed.proj."),
                     ("neck.conv1.", "neck.0."), ("neck.layer_norm1.", "neck.1."),
                     ("neck.conv2.", "neck.2."), ("neck.layer_norm2.", "neck.3."),
                     ("proj.conv1.", "net_2."), ("proj.conv2.", "net_3.")]:
            name = name.replace(a, b)
    return name.replace("model.vision_model.encoder.", "model.vision_model.transformer.")


def source_state(model):
    from gptqmodel_torch.defusing.modeling.update_module import update_module

    update_module(model, cleanup_original=False)
    output = legacy_state(model.state_dict())
    encoder = model.config.vision_config.encoder_config
    shape = (encoder.hidden_size, encoder.num_channels, encoder.patch_size, encoder.patch_size)
    output[UNUSED_PATCH_NAME] = torch.arange(torch.tensor(shape).prod()).float().reshape(shape) / 100
    return output


def legacy_state(state):
    output = {}
    for name, value in state.items():
        key = legacy_key(name)
        if key.startswith("model.vision_model.") and pcre.search(r"[qkv]_proj\.(weight|bias)$", key):
            if ".q_proj." not in key:
                continue
            output[key.replace(".q_proj.", ".qkv_proj.")] = torch.cat([
                state[name.replace(".q_proj.", f".{p}_proj.")] for p in "qkv"
            ]).clone()
        else:
            output[key] = value.detach().clone()
    return output


def source_fixture(path, *, legacy=False, layout="mixed", kv_heads=4, bias=False, released_vocab=False):
    from safetensors.torch import save_file

    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(147)
    config = tiny_config(kv_heads, bias, layout=layout)
    if released_vocab:
        config.text_config.vocab_size = 129280
        config.text_config.pad_token_id = None
        config.image_token_id = 128815
    model = UnlimitedOcrForConditionalGeneration(config).eval()
    with torch.no_grad():
        model.model.image_newline.normal_(std=0.05)
        model.model.view_separator.normal_(std=0.05)
    if legacy:
        state = source_state(model)
        save_file(state, path / "model.safetensors", metadata={"format": "pt"})
        payload = model.config.to_dict()
        payload["language_config"] = payload.pop("text_config")
        payload["model_type"] = "unlimited-ocr"
        (path / "config.json").write_text(json.dumps(payload))
    else:
        model.save(path)
    if released_vocab:
        (path / "generation_config.json").write_bytes(asset("generation_config.json"))
    for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        (path / name).write_bytes(asset(name))
    from gptqmodel.models.ports.native.unlimited_ocr.image_processing_unlimited_ocr import UnlimitedOcrImageProcessor

    UnlimitedOcrImageProcessor(
        size={"height": 32, "width": 32}, tile_size=32, min_patches=2, max_patches=4,
    ).save(path)
    return model


def hostile(path):
    marker = path / "EXECUTED"
    (path / "evil.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\nraise AssertionError('checkpoint Python')\n"
    )
    for name in ["config.json", "tokenizer_config.json", "preprocessor_config.json"]:
        payload = json.loads((path / name).read_bytes())
        payload["auto_map"] = {
            "AutoConfig": "evil.Config", "AutoModel": "evil.Model",
            "AutoModelForCausalLM": "evil.Model", "AutoTokenizer": ["evil.Tokenizer", None],
            "AutoProcessor": "evil.Processor", "AutoImageProcessor": "evil.ImageProcessor",
        }
        (path / name).write_text(json.dumps(payload))
    (path / "processor_config.json").write_text(json.dumps({
        "processor_class": "EvilProcessor", "auto_map": {"AutoProcessor": "evil.Processor"},
    }))
    return marker


def tiny_config(kv_heads=4, bias=False, dtype=torch.float32, layout="mixed"):
    config = UnlimitedOcrConfig(
        text_config={
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48,
            "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": kv_heads, "attention_bias": bias,
            "mlp_bias": bias, "n_routed_experts": 4, "n_shared_experts": 1,
            "num_experts_per_tok": 2, "moe_intermediate_size": 16,
            "sliding_window": 4, "pad_token_id": 2,
            "mlp_layer_types": {"mixed": ["dense", "sparse"], "dense": ["dense"] * 2,
                                "sparse": ["sparse"] * 2}[layout],
        },
        vision_config={
            "sam_config": {"hidden_size": 8, "output_channels": 4,
                           "num_hidden_layers": 1, "num_attention_heads": 2,
                           "image_size": 32, "patch_size": 4, "window_size": 2,
                           "global_attn_indexes": [0], "mlp_dim": 16,
                           "downsample_channels": [8, 8], "initializer_range": 0.02},
            "encoder_config": {"hidden_size": 8, "intermediate_size": 16,
                               "num_hidden_layers": 1, "num_attention_heads": 2,
                               "image_size": 8, "patch_size": 1},
        }, image_token_id=3, dtype=dtype,
    )
    config._attn_implementation = "eager"
    return config


@pytest.mark.parametrize("model_type", ["unlimited_ocr", "unlimited-ocr"])
@pytest.mark.parametrize("trust,bypass", [(False, None), (False, "0"), (True, "1")])
def test_definition_pins_native_generative_task(tmp_path, monkeypatch, model_type, trust, bypass):
    if bypass is None:
        monkeypatch.delenv("GPTQ_BYPASS_SAFETY_CHECKS", raising=False)
    else:
        monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", bypass)
    config = tiny_config()
    payload = config.to_dict()
    payload["model_type"] = model_type
    payload["language_config"] = payload.pop("text_config")
    payload["auto_map"] = {"AutoConfig": "evil.Config", "AutoModel": "evil.Model"}
    marker = tmp_path / "EXECUTED"
    (tmp_path / "evil.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\nraise AssertionError('checkpoint code')\n")
    (tmp_path / "config.json").write_text(json.dumps(payload))
    selected = load_model_config(tmp_path, trust_remote_code=trust)
    assert type(selected) is UnlimitedOcrConfig
    assert selected.text_config.hidden_size == 32
    with torch.device("meta"):
        model = UnlimitedOCRQModel.loader.build(selected, trust_remote_code=trust)
    assert type(model) is UnlimitedOcrForConditionalGeneration
    assert model.can_generate()
    assert UnlimitedOCRQModel.extract_layers_node() == ["model.language_model.layers"]
    assert UnlimitedOCRQModel.require_trust_remote_code is False
    assert not marker.exists()


def test_native_task_forward_image_and_cache():
    torch.manual_seed(731)
    model = UnlimitedOcrForConditionalGeneration(tiny_config()).eval()
    with torch.no_grad():
        model.model.image_newline.normal_(std=0.05)
        model.model.view_separator.normal_(std=0.05)
    pixels = torch.linspace(-1, 1, 3 * 32 * 32).reshape(1, 3, 32, 32)
    ids = torch.tensor([[4, *([3] * 7), 5]])
    with torch.no_grad():
        first = model(ids, pixel_values=pixels, use_cache=True)
        assert first.image_hidden_states[0].shape == (7, 32)
        continued = model(torch.tensor([[6, 7]]), cache=first.cache,
                          attention_mask=torch.ones(1, 11, dtype=torch.long), use_cache=True)
        full = model(torch.cat((ids, torch.tensor([[6, 7]])), dim=1), pixel_values=pixels, use_cache=False)
    torch.testing.assert_close(continued.logits, full.logits[:, -2:], atol=1e-6, rtol=1e-5)
    assert continued.cache.get_seq_length() == 11


def test_native_legacy_config_does_not_mutate_caller():
    original = tiny_config().to_dict()
    original["language_config"] = original.pop("text_config")
    snapshot = copy.deepcopy(original)
    config = UnlimitedOcrConfig.from_dict(original)
    assert config.text_config.hidden_size == 32
    assert original == snapshot


@pytest.mark.parametrize("suffix", ["", ".qweight", ".qzeros", ".scales", ".g_idx", ".bias"])
def test_main_gptq_checkpoint_names_map_to_native_modules(suffix):
    """GPTQ checkpoints quantized on main used model.layers.*; loading maps them onto native modules."""
    from gptqmodel_torch.defusing.modeling.update_module import update_module

    with torch.device("meta"):
        model = UnlimitedOcrForConditionalGeneration(tiny_config(layout="mixed"))
    update_module(model, cleanup_original=False)
    linears = [name for name, module in model.named_modules()
               if isinstance(module, torch.nn.Linear) and name.startswith("model.language_model.layers.")]
    assert any(".mlp.experts." in name for name in linears) and any(".shared_experts." in name for name in linears)
    for native in linears:
        legacy = legacy_key(native)
        assert legacy.startswith("model.layers.")
        assert UnlimitedOCRQModel.checkpoint_key_for_load(legacy + suffix) == native + suffix
        # Checkpoints written by this port keep native names; loading is idempotent.
        assert UnlimitedOCRQModel.checkpoint_key_for_load(native + suffix) == native + suffix
        assert UnlimitedOCRQModel.checkpoint_key_for_save(native + suffix) == native + suffix


@pytest.mark.parametrize("legacy", [
    "model.embed_tokens.weight",
    "model.token_embedding.weight",
    "model.language_model.embed_tokens.weight",
])
def test_legacy_text_embedding_maps_to_canonical(legacy):
    canonical = "model.language_model.token_embedding.weight"
    assert UnlimitedOCRQModel.checkpoint_key_for_load(legacy) == canonical
    assert UnlimitedOCRQModel.checkpoint_key_for_load(canonical) == canonical


@pytest.mark.parametrize("legacy", [
    "model.embed_tokens.weight",
    "model.token_embedding.weight",
    "model.language_model.embed_tokens.weight",
])
def test_legacy_text_embedding_loads_into_canonical_slot(tmp_path, legacy):
    from safetensors.torch import load_file, save_file

    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch.defusing.modeling.update_module import update_module

    source = source_fixture(tmp_path / "source", legacy=True)
    path = tmp_path / "source" / "model.safetensors"
    state = load_file(str(path))
    state[legacy] = state.pop("model.token_embedding.weight")
    save_file(state, str(path), metadata={"format": "pt"})
    loaded = GPTQModel.load(
        str(tmp_path / "source"), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float32), attn=EagerAttn(),
    )
    update_module(source, cleanup_original=False)
    update_module(loaded.model, cleanup_original=False)
    torch.testing.assert_close(
        loaded.model.state_dict()["model.language_model.token_embedding.weight"],
        source.state_dict()["model.language_model.token_embedding.weight"],
        rtol=0,
        atol=0,
    )


def test_out_of_model_patch_embedding_keeps_legacy_and_canonical_spellings():
    assert set(UnlimitedOCRQModel.out_of_model_tensors["tensors"]) == {
        "model.vision_model.embeddings.patch_embedding.weight",
        "model.vision_tower.vision_encoder.embeddings.patch_embedding.weight",
    }


def test_unlimited_ocr_ignores_unused_patch_embedding_in_load_report():
    from types import SimpleNamespace

    from gptqmodel.models.ports.runtime.checkpoint_io import _adjust_missing_and_unexpected_keys

    model = UnlimitedOcrForConditionalGeneration(tiny_config())
    loading_info = SimpleNamespace(
        missing_keys={"model.language_model.token_embedding.weight"},
        unexpected_keys={"model.vision_tower.vision_encoder.embeddings.patch_embedding.weight"},
    )
    _adjust_missing_and_unexpected_keys(model, loading_info)
    assert loading_info.unexpected_keys == set()
    assert loading_info.missing_keys == {"model.language_model.token_embedding.weight"}


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("trust,bypass", [(False, None), (True, "1")])
def test_actual_public_hostile_load_image_cache_and_two_saves(tmp_path, monkeypatch, legacy, trust, bypass):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig, RemoteCodeConfig
    from gptqmodel_torch.tokenization import Tokenicer

    original_load = Tokenicer.load
    normalizations = []

    def normalize_once(*args, **kwargs):
        normalizations.append(args[0])
        return original_load(*args, **kwargs)

    monkeypatch.setattr(Tokenicer, "load", staticmethod(normalize_once))

    if bypass is None:
        monkeypatch.delenv("GPTQ_BYPASS_SAFETY_CHECKS", raising=False)
    else:
        monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", bypass)
    source = source_fixture(tmp_path / "source", legacy=legacy)
    marker = hostile(tmp_path / "source")
    original_assets = {name: (tmp_path / "source" / name).read_bytes()
                       for name in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]}
    loaded = GPTQModel.load(
        str(tmp_path / "source"), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float32), remote=RemoteCodeConfig(model=trust, tokenizer=trust), attn=EagerAttn(),
    )
    from gptqmodel.models.ports.native.unlimited_ocr.processing_unlimited_ocr import UnlimitedOcrProcessor
    assert type(loaded.model) is UnlimitedOcrForConditionalGeneration
    assert type(loaded.processor) is UnlimitedOcrProcessor
    from gptqmodel_torch.defusing.modeling.update_module import update_module
    update_module(source, cleanup_original=False)
    update_module(loaded.model, cleanup_original=False)
    for name, value in source.state_dict().items():
        torch.testing.assert_close(loaded.model.state_dict()[name], value, rtol=0, atol=0)
    row = {"input_ids": torch.tensor([[4, *([3] * 7), 5]]),
           "pixel_values": torch.linspace(-1, 1, 3072).reshape(1, 3, 32, 32)}
    with torch.inference_mode():
        expected = source(**row, use_cache=False).logits
        torch.testing.assert_close(loaded.model(**row, use_cache=False).logits, expected, rtol=0, atol=0)
        tokens = loaded.model.generate(**row, max_new_tokens=2, do_sample=False)
        assert tokens.shape[1] == 11
    for cycle in range(2):
        target = tmp_path / f"save{cycle}"
        loaded.model.save(target)
        loaded.tokenizer.save(target)
        loaded.processor.save(target)
        loaded = GPTQModel.load(str(target), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH,
                                dtypes=DtypeConfig(compute=torch.float32), attn=EagerAttn())
        update_module(loaded.model, cleanup_original=False)
        with torch.inference_mode():
            torch.testing.assert_close(loaded.model(**row, use_cache=False).logits, expected, rtol=0, atol=0)
        assert not list(target.glob("*.bin"))
    assert not marker.exists()
    assert len(normalizations) == 3
    for name, expected_bytes in original_assets.items():
        assert (tmp_path / "source" / name).read_bytes() == expected_bytes


@pytest.mark.parametrize("implementation,kv_heads,dtype", [
    ("eager", 4, torch.float32), ("eager", 1, torch.bfloat16), ("sdpa", 4, torch.float16),
    ("sdpa", 2, torch.float32), ("sdpa", 1, torch.bfloat16),
])
def test_native_layout_cache_and_safetensors(tmp_path, implementation, kv_heads, dtype):
    config = tiny_config(kv_heads=kv_heads, bias=True, dtype=dtype)
    model = UnlimitedOCRQModel.loader.build(config, attn_implementation=implementation, dtype=dtype).eval()
    ids = torch.tensor([[4, 5, 6, 7, 8, 9]])
    with torch.inference_mode():
        first = model(ids, use_cache=True)
        assert first.cache.get_seq_length() == 6
        continuation = model(torch.tensor([[10, 11]]), cache=first.cache, use_cache=True)
        full = model(torch.cat([ids, torch.tensor([[10, 11]])], dim=1), use_cache=False)
        torch.testing.assert_close(continuation.logits, full.logits[:, -2:], atol=0.004, rtol=0.04)
        expected = model.generate(ids, max_new_tokens=4, num_beams=3, do_sample=False)
    model.save(tmp_path)
    restored = UnlimitedOCRQModel.loader.load(tmp_path, dtype=dtype, attn_implementation=implementation)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    with torch.inference_mode():
        torch.testing.assert_close(restored.generate(ids, max_new_tokens=4, num_beams=3, do_sample=False), expected)


def test_gqa_eager_explicit_rejection_and_sdpa_retry(tmp_path):
    model = UnlimitedOcrForConditionalGeneration(tiny_config(kv_heads=2)).eval()
    model.save(tmp_path)
    with pytest.raises(ValueError, match="repeat grouped KV heads.*sdpa"):
        UnlimitedOCRQModel.loader.load(tmp_path, attn_implementation="eager")
    loaded = UnlimitedOCRQModel.loader.load(tmp_path, attn_implementation="sdpa")
    with torch.inference_mode():
        assert torch.isfinite(loaded(torch.tensor([[4, 5, 6]])).logits).all()


def independent_decoder(model, ids, positions):
    """Source float64 equations; no native norm/RoPE/attention/router helpers."""
    from gptqmodel_torch.defusing.modeling.update_module import update_module
    update_module(model, cleanup_original=False)
    state = {key: value.detach().double() for key, value in model.state_dict().items()}
    config = model.config.text_config
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
    width = config.hidden_size // heads

    def linear(x, path):
        return x @ state[path + ".weight"].T + state.get(path + ".bias", 0)

    def norm(x, path):
        return x * (x.square().mean(-1, keepdim=True) + config.rms_norm_eps).rsqrt() * state[path + ".weight"]

    freq = config.rope_parameters["rope_theta"] ** (-torch.arange(0, width, 2, dtype=torch.float64) / width)
    angles = torch.cat([positions[..., None] * freq] * 2, dim=-1).unsqueeze(1)

    def rotate(x):
        a, b = x.chunk(2, dim=-1)
        return x * angles.cos() + torch.cat([-b, a], dim=-1) * angles.sin()

    def mlp(x, root):
        gate = linear(x, root + ".gate")
        return linear((gate * gate.sigmoid()) * linear(x, root + ".up"), root + ".down")

    x = state["model.language_model.token_embedding.weight"][ids]
    for index in range(config.num_hidden_layers):
        root = f"model.language_model.layers.{index}"
        y = norm(x, root + ".input_layernorm")
        q = rotate(linear(y, root + ".self_attn.q").view(*ids.shape, heads, width).transpose(1, 2))
        k = rotate(linear(y, root + ".self_attn.k").view(*ids.shape, kv_heads, width).transpose(1, 2))
        v = linear(y, root + ".self_attn.v").view(*ids.shape, kv_heads, width).transpose(1, 2)
        k = k.repeat_interleave(heads // kv_heads, dim=1)
        v = v.repeat_interleave(heads // kv_heads, dim=1)
        scores = q @ k.transpose(-1, -2) / width ** 0.5
        mask = torch.arange(ids.shape[1])[None, :] <= torch.arange(ids.shape[1])[:, None]
        weights = scores.masked_fill(~mask, -torch.inf).softmax(dim=-1)
        x = x + linear((weights @ v).transpose(1, 2).reshape(*ids.shape, -1), root + ".self_attn.out")
        y = norm(x, root + ".post_attn_layernorm")
        if config.mlp_layer_types[index] == "dense":
            value = mlp(y, root + ".mlp")
        else:
            scores = linear(y, root + ".mlp.router").softmax(dim=-1)
            if config.topk_method == "group_limited_greedy":
                grouped = scores.view(*ids.shape, config.n_group, -1).amax(dim=-1)
                groups = grouped.topk(config.topk_group, dim=-1).indices
                selected = torch.zeros_like(grouped).scatter(-1, groups, 1).repeat_interleave(config.num_experts // config.n_group, -1)
                scores = scores.masked_fill(selected == 0, 0)
            weights, indices = scores.topk(config.num_experts_per_tok, dim=-1, sorted=False)
            weights = weights * config.routed_scaling_factor
            value = mlp(y, root + ".mlp.shared_experts")
            for expert in range(config.num_experts):
                probability = (weights * (indices == expert)).sum(-1, keepdim=True)
                value = value + probability * mlp(y, root + f".mlp.experts.{expert}")
        x = x + value
    return linear(norm(x, "model.language_model.norm"), "lm_head")


@pytest.mark.parametrize("kv_heads,implementation", [(4, "eager"), (1, "eager"), (2, "sdpa"), (4, "sdpa")])
@pytest.mark.parametrize("bias,method", [(False, "greedy"), (True, "group_limited_greedy")])
@pytest.mark.parametrize("layout", ["dense", "sparse", "mixed"])
def test_independent_source_decoder_oracle(kv_heads, implementation, bias, layout, method):
    torch.manual_seed(137)
    config = tiny_config(kv_heads, bias, layout=layout)
    config.text_config.topk_method = method
    config.text_config.n_group = 2
    config.text_config.topk_group = 1
    config.text_config.routed_scaling_factor = 1.7
    model = UnlimitedOCRQModel.loader.build(config, attn_implementation=implementation).eval()
    ids = torch.tensor([[4, 9, 7, 11, 6, 8], [12, 14, 18, 10, 4, 5]])
    positions = torch.arange(32762, 32768).expand(2, -1)
    expected = independent_decoder(model, ids, positions)
    with torch.inference_mode():
        actual = model(ids, position_ids=positions, use_cache=False).logits
    torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("layout", ["dense", "mixed", "sparse"])
@pytest.mark.parametrize("offload", [False, True])
def test_public_image_awq_scale_search_pack_infer_two_reloads(tmp_path, monkeypatch, layout, offload):
    from PIL import Image

    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel.looper import awq_processor
    from gptqmodel.looper.loop_processor import CalibrationConfig
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig
    from gptqmodel_torch.defusing.modeling.update_module import update_module

    source = source_fixture(tmp_path / "source", legacy=True, layout=layout, released_vocab=True)
    qcfg = AWQConfig(placement=PlacementConfig(device="cpu"), group_size=16, fallback=None, offload=OffloadConfig(enabled=offload))
    loaded = GPTQModel.load(str(tmp_path / "source"), quantization=qcfg, backend=BACKEND.TORCH,
                            dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn())
    update_module(source, cleanup_original=False)
    expected_count = {"dense": 14, "mixed": 26, "sparse": 38}[layout]
    projections = ("q", "k", "v", "out", "gate", "up", "down")
    # Scale search folds into the decoder norms and compensates the router;
    # the vision tower, projector, embeddings and final norm stay exact.
    folded = ("input_layernorm.weight", "post_attn_layernorm.weight", "mlp.router.weight")
    dense = {key: value.to(torch.float16).clone() for key, value in source.state_dict().items()
             if not (key.startswith("model.language_model.layers.")
                     and (any(f".{p}." in key for p in projections) or key.endswith(folded)))}
    layer_index = {id(layer): index for index, layer in enumerate(loaded.model.model.language_model.layers)}
    applied = {index: {} for index in layer_index.values()}
    original_apply_scale = awq_processor.apply_scale

    def record_apply_scale(module, scales_list, *args, **kwargs):
        applied[layer_index[id(module)]].update(
            (source_name, tuple(names)) for source_name, names, _scales, _loss in scales_list)
        return original_apply_scale(module, scales_list, *args, **kwargs)

    monkeypatch.setattr(awq_processor, "apply_scale", record_apply_scale)
    image = Image.fromarray(torch.arange(32 * 32 * 3).remainder(256).byte().reshape(32, 32, 3).numpy())
    rows = [loaded.prepare_dataset([{"image": image, "text": "<image>\nFree OCR."}])[0]]
    assert (rows[0]["input_ids"] == 128815).sum() == 7
    assert rows[0]["input_ids"].max() < 129280
    rows[0]["pixel_values"] = rows[0]["pixel_values"].half()
    captured = []
    handle = source.model.language_model.layers[0].register_forward_pre_hook(
        lambda module, args, kwargs: captured.append(kwargs.get("hidden_states", args[0] if args else None).detach().clone()),
        with_kwargs=True,
    )
    with torch.inference_mode():
        source.half()(**rows[0], use_cache=False)
    handle.remove()
    observed = []
    handle = loaded.model.model.language_model.layers[0].register_forward_pre_hook(
        lambda module, args, kwargs: observed.append(kwargs.get("hidden_states", args[0] if args else None).detach().clone()),
        with_kwargs=True,
    )
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1, sort="desc"), backend=BACKEND.TORCH)
    handle.remove()
    assert observed
    torch.testing.assert_close(observed[0], captured[0], rtol=0, atol=0)
    assert sum(isinstance(module, AwqTorchLinear) for module in loaded.model.modules()) == expected_count
    for index, layer_types in enumerate(source.config.text_config.mlp_layer_types):
        groups = applied[index]
        assert groups["input_layernorm"] == ("self_attn.q", "self_attn.k", "self_attn.v")
        assert groups["self_attn.v"] == ("self_attn.out",)
        mlp = "mlp.shared_experts" if layer_types == "sparse" else "mlp"
        assert {f"{mlp}.gate", f"{mlp}.up"} <= set(groups["post_attn_layernorm"])
        assert groups[f"{mlp}.up"] == (f"{mlp}.down",)
    for key, value in dense.items():
        torch.testing.assert_close(loaded.model.state_dict()[key], value, rtol=0, atol=0)
    packed = {key: value.detach().clone() for key, value in loaded.model.state_dict().items()}
    with torch.inference_mode():
        expected = loaded.model(**rows[0], use_cache=False).logits
        assert torch.isfinite(expected).all()
    for cycle in range(2):
        target = tmp_path / f"packed{cycle}"
        loaded.save(str(target))
        from safetensors import safe_open
        extra = {}
        for shard in target.glob("*.safetensors"):
            with safe_open(shard, framework="pt", device="cpu") as tensors:
                if UNUSED_PATCH_NAME in tensors.keys():
                    extra[UNUSED_PATCH_NAME] = tensors.get_tensor(UNUSED_PATCH_NAME)
        torch.testing.assert_close(extra[UNUSED_PATCH_NAME], source_state(source)[UNUSED_PATCH_NAME], rtol=0, atol=0)
        if cycle == 0 and layout == "dense":
            from safetensors.torch import save_file

            # Simulate a checkpoint written by main, where decoder tensors
            # are packed under model.layers and the excluded vision QKV
            # projection is one dense tensor. Cover both checkpoint layouts.
            target = tmp_path / "legacy-packed"
            import shutil

            shutil.copytree(tmp_path / "packed0", target, ignore=shutil.ignore_patterns("*.safetensors", "*.index.json"))
            state = {**legacy_state(packed), **extra}
            config_path = target / "config.json"
            config = json.loads(config_path.read_bytes())
            config["language_config"] = config.pop("text_config")
            config["model_type"] = "unlimited-ocr"
            config_path.write_text(json.dumps(config))
            if offload:
                dense_file = "model-00001-of-00002.safetensors"
                decoder_file = "model-00002-of-00002.safetensors"
                weight_map = {name: decoder_file if name.startswith("model.layers.") else dense_file for name in state}
                for shard_file in (dense_file, decoder_file):
                    save_file({name: value.contiguous() for name, value in state.items() if weight_map[name] == shard_file},
                              target / shard_file, metadata={"format": "pt"})
                (target / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
            else:
                save_file({name: value.contiguous() for name, value in state.items()},
                          target / "model.safetensors", metadata={"format": "pt"})
        loaded = GPTQModel.load(str(target), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH,
                                dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn())
        assert set(loaded.model.state_dict()) == set(packed)
        for key, value in packed.items():
            torch.testing.assert_close(loaded.model.state_dict()[key], value, rtol=0, atol=0)
        with torch.inference_mode():
            torch.testing.assert_close(loaded.model(**rows[0], use_cache=False).logits, expected, rtol=0, atol=0)
        assert not list(target.glob("*.bin"))


def test_released_tokenizer_and_processor_ids_pixels_two_reload_cycles(tmp_path):
    from PIL import Image

    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig

    source_fixture(tmp_path / "source", released_vocab=True)
    loaded = GPTQModel.load(str(tmp_path / "source"), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH,
                            dtypes=DtypeConfig(compute=torch.float32))
    expected_ids = [
        ("Free OCR.", [21431, 126041, 16]),
        ("Hello café 你好!", [19923, 57664, 223, 30594, 3]),
        ("  x\t y\n中文", [223, 1527, 200, 383, 201, 21134]),
        ("<image>\nFree OCR.", [128815, 201, 21431, 126041, 16]),
    ]
    image = Image.new("RGB", (32, 32), (17, 79, 193))
    pixels = (torch.tensor([17, 79, 193], dtype=torch.float32) / 255 - 0.5) / 0.5
    for cycle in range(3):
        for text, expected in expected_ids:
            actual = loaded.tokenizer.encode(text, add_special_tokens=False)
            assert actual == expected
            assert loaded.tokenizer.decode(actual, skip_special_tokens=False) == text
        assert loaded.tokenizer.eos_token_id == 1
        assert loaded.tokenizer.pad_token_id == 2
        generation = loaded.model.generation_config
        assert generation.bos_token_id == 0 and generation.eos_token_id == 1
        assert generation.no_repeat_ngram_size == 35
        assert generation.no_repeat_ngram_window_size == 128
        assert generation.max_new_tokens == 32768 and generation.use_cache
        row = loaded.prepare_dataset([{"image": image}])[0]
        torch.testing.assert_close(row["pixel_values"][0], pixels[:, None, None].expand(3, 32, 32))
        assert (row["input_ids"] == 128815).sum() == 7
        with torch.inference_mode():
            generated = loaded.generate(**row, max_new_tokens=2, use_cache=True, do_sample=False)
            assert generated.shape[-1] == row["input_ids"].shape[-1] + 2
        if cycle < 2:
            target = tmp_path / f"save{cycle}"
            loaded.model.save(target)
            loaded.tokenizer.save(target)
            loaded.processor.save(target)
            loaded = GPTQModel.load(str(target), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float32))


def test_public_corrupt_source_repair_and_retry(tmp_path):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig

    source = source_fixture(tmp_path, legacy=True)
    path = tmp_path / "model.safetensors"
    original = path.read_bytes()
    path.write_bytes(b"incomplete")
    with pytest.raises(Exception, match="[Hh]eader|safetensor|buffer"):
        GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float32))
    path.write_bytes(original)
    loaded = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float32),
                            attn=EagerAttn())
    from gptqmodel_torch.defusing.modeling.update_module import update_module
    update_module(source, cleanup_original=False)
    update_module(loaded.model, cleanup_original=False)
    for key, expected in source.state_dict().items():
        torch.testing.assert_close(loaded.model.state_dict()[key], expected, rtol=0, atol=0)


def test_native_eager_gqa_defect_and_owned_rejection():
    config = tiny_config(kv_heads=2)
    model = UnlimitedOcrForConditionalGeneration(config).eval()
    with pytest.raises(RuntimeError, match="size of tensor"):
        model(torch.tensor([[4, 5, 6]]), use_cache=False)
    with pytest.raises(ValueError, match="sdpa"):
        UnlimitedOCRQModel.loader.build(config, attn_implementation="eager")


@pytest.mark.parametrize("size,expected_images,dtype", [
    ((32, 32), 7, torch.float32), ((64, 32), 17, torch.float16), ((32, 64), 19, torch.bfloat16),
])
def test_native_global_local_image_cache_greedy_beam_and_media_retry(tmp_path, size, expected_images, dtype):
    from PIL import Image

    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig, SDPAttn

    source_fixture(tmp_path, released_vocab=True)
    loaded = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH,
                            dtypes=DtypeConfig(compute=dtype), attn=SDPAttn())
    image = Image.fromarray(torch.arange(size[0] * size[1] * 3).remainder(256).byte().reshape(size[1], size[0], 3).numpy())
    for prompt in ["No image marker.", "<image><image>"]:
        with pytest.raises(ValueError, match="exactly one"):
            loaded.prepare_dataset([{"image": image, "text": prompt}])
    row = loaded.prepare_dataset([{"image": image}])[0]
    row = loaded.move_input_capture_example(row, torch.device("cpu"))
    assert (row["input_ids"] == 128815).sum() == expected_images
    with torch.inference_mode():
        prefill = loaded.model(**row, use_cache=True)
        assert prefill.image_hidden_states[0].shape == (expected_images, 32)
        assert torch.isfinite(prefill.logits).all()
        continuation = loaded.model(torch.tensor([[6, 9]]), cache=prefill.cache, use_cache=True).logits
        full_row = dict(row)
        full_row["input_ids"] = torch.cat([row["input_ids"], torch.tensor([[6, 9]])], dim=1)
        full_row["attention_mask"] = torch.ones_like(full_row["input_ids"])
        full = loaded.model(**full_row, use_cache=False).logits
        tolerance = {torch.float32: 3e-6, torch.float16: 0.001, torch.bfloat16: 0.008}[dtype]
        torch.testing.assert_close(continuation, full[:, -2:], atol=tolerance, rtol=2e-5)
        for beams in [1, 3]:
            native = loaded.generate(**row, max_new_tokens=3, do_sample=False, use_cache=True, num_beams=beams,
                                     return_dict_in_generate=True, output_scores=True)
            replay = loaded.generate(**row, max_new_tokens=3, do_sample=False, use_cache=False, num_beams=beams,
                                     return_dict_in_generate=True, output_scores=True)
            torch.testing.assert_close(native.sequences, replay.sequences)
            for actual, expected in zip(native.scores, replay.scores):
                torch.testing.assert_close(actual, expected, atol=tolerance, rtol=1e-5)
