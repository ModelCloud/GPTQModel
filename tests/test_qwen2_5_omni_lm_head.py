# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for the nested thinker output head (issue #1841)."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch import nn
from transformers import PreTrainedTokenizerFast, Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration

from gptqmodel import (
    BACKEND,
    CalibrationConfig,
    DtypeConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
    QuantizeConfig,
)
from gptqmodel.models.definitions.qwen2_5_omni import Qwen2_5_OmniGPTQ
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import FORMAT, RTNConfig
from gptqmodel.utils.model import (
    get_layers_with_prefixes,
    thinker_multimodal_model,
    thinker_text_model,
    thinker_text_prefix,
)
from gptqmodel.weight_loader.translate import CheckpointTranslator


def _tiny_omni():
    config = Qwen2_5OmniConfig(
        enable_audio_output=False,
        thinker_config={
            "vision_start_token_id": 120, "vision_end_token_id": 121,
            "audio_start_token_id": 122, "audio_end_token_id": 123,
            "image_token_index": 124, "audio_token_index": 125, "video_token_index": 126,
            "user_token_id": 127,
            "text_config": {
                "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1,
                "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 128,
                "tie_word_embeddings": False, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
                "rope_parameters": {"rope_type": "default", "mrope_section": [2, 3, 3]},
            },
            "vision_config": {
                "depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
                "out_hidden_size": 64, "fullatt_block_indexes": [0],
            },
            "audio_config": {
                "d_model": 16, "encoder_layers": 1, "encoder_attention_heads": 2,
                "encoder_ffn_dim": 32, "num_mel_bins": 8, "output_dim": 64,
            },
        },
    )
    torch.manual_seed(1841)
    return Qwen2_5OmniForConditionalGeneration(config).eval()


@pytest.fixture
def tiny_omni_checkpoint(tmp_path, monkeypatch):
    # This regression exercises pretokenized text calibration, independently of
    # the multimodal processor and its external audio/video dependencies.
    monkeypatch.setattr(Qwen2_5_OmniGPTQ, "require_load_processor", False)
    monkeypatch.setattr(Qwen2_5_OmniGPTQ, "require_pkgs", [])
    monkeypatch.setattr(
        Qwen2_5_OmniGPTQ, "prepare_dataset", lambda self, calibration_dataset, **kwargs: calibration_dataset,
    )
    native = tmp_path / "native"
    _tiny_omni().save_pretrained(native)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({f"tok{i}": i for i in range(128)}, unk_token="tok3")),
        pad_token="tok0", bos_token="tok1", eos_token="tok2", unk_token="tok3",
    )
    tokenizer.save_pretrained(native)
    torch.save({"Chelsie": {}}, native / "spk_dict.pt")
    return native


def test_omni_lm_head_resolves_to_thinker():
    model = _tiny_omni()
    assert model.get_submodule(Qwen2_5_OmniGPTQ.lm_head) is model.thinker.lm_head


def test_omni_module_tree_covers_both_thinker_layouts():
    assert Qwen2_5_OmniGPTQ.extract_layers_node() == [
        "thinker.model.layers",
        "thinker.model.language_model.layers",
    ]


def test_omni_layers_resolve_once():
    # transformers <5.22 puts the decoder on `thinker.model`; 5.22+ nests it
    # under `thinker.model.language_model`. Only one layout exists per release
    # and the missing variant must be skipped without duplicating layers.
    model = _tiny_omni()
    layers, layer_names = get_layers_with_prefixes(model, Qwen2_5_OmniGPTQ.extract_layers_node())
    assert layers is not None
    assert len(layers) == len({id(layer) for layer in layers}) == 1
    assert layer_names[0] in ("thinker.model.layers.0", "thinker.model.language_model.layers.0")
    assert thinker_text_model(model).layers[0] is layers[0]


def test_thinker_text_prefix_resolves_to_the_decoder():
    # The prefix is relative to the passed module, so it must stay correct when
    # the caller hands in the bare thinker instead of the outer wrapper.
    model = _tiny_omni()
    for node in (model, model.thinker):
        prefix = thinker_text_prefix(node)
        assert prefix
        assert node.get_submodule(prefix) is thinker_text_model(node)


def test_omni_pre_lm_head_norm_candidates_cover_both_layouts():
    """The class declaration must resolve before `after_model_load` runs."""

    model = _tiny_omni()
    instance = object.__new__(Qwen2_5_OmniGPTQ)
    nn.Module.__init__(instance)
    instance.model = model
    instance.quantize_config = SimpleNamespace(placement=PlacementConfig(device=torch.device("cpu")))

    resolved = instance._resolved_pre_lm_head_norm_candidates()

    assert resolved
    assert resolved[0][1] == "thinker.model.language_model.norm"
    assert resolved[0][0] is thinker_text_model(model).norm


def test_omni_conversion_map_resolves_thinker_runtime_paths():
    # The top-level `qwen2_5_omni` model type has no HF conversion map; the
    # renames live under `qwen2_5_omni_thinker`. Without an explicit map the
    # lazy disk loader cannot find the towers or `embed_tokens` and leaves them
    # on META.
    renamings = CheckpointTranslator._normalize_runtime_to_checkpoint_renamings(
        Qwen2_5_OmniGPTQ.resolve_checkpoint_map()
    )

    def resolve(key):
        for renaming in renamings:
            renamed, matched = renaming.rename_source_key(key)
            if matched is not None:
                return renamed
        return key

    assert (
        resolve("thinker.model.visual.blocks.0.norm1.weight")
        == "thinker.visual.blocks.0.norm1.weight"
    )
    assert (
        resolve("thinker.model.audio_tower.proj.weight")
        == "thinker.audio_tower.proj.weight"
    )
    assert (
        resolve("thinker.model.language_model.embed_tokens.weight")
        == "thinker.model.embed_tokens.weight"
    )
    assert (
        resolve("thinker.model.language_model.layers.0.mlp.down_proj.weight")
        == "thinker.model.layers.0.mlp.down_proj.weight"
    )
    assert resolve("thinker.lm_head.weight") == "thinker.lm_head.weight"


@pytest.mark.parametrize("method", ["gptq", "rtn"])
@pytest.mark.parametrize("head_bits", [4, 8])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_omni_lm_head_quantize_save_reload(tiny_omni_checkpoint, tmp_path, method, head_bits, device):
    config_cls = QuantizeConfig if method == "gptq" else RTNConfig
    # GPTQ defaults the output head to 8-bit; other cases use an explicit override.
    dynamic = None if method == "gptq" and head_bits == 8 else {
        r"thinker\.lm_head$": {"bits": head_bits, "group_size": 32, "desc_act": False},
    }
    qcfg = config_cls(
        bits=4, group_size=32, desc_act=False, lm_head=True, placement=PlacementConfig(device=device),
        format=FORMAT.GPTQ, dynamic=dynamic,
    )
    model = GPTQModel.load(
        str(tiny_omni_checkpoint), quantization=qcfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16),
    )
    inputs = {"input_ids": torch.arange(4, 36).unsqueeze(0), "attention_mask": torch.ones(1, 32, dtype=torch.long)}
    model.quantize(CalibrationConfig(dataset=[inputs]), backend=BACKEND.TORCH)
    head = model.model.thinker.lm_head
    assert isinstance(head, TorchLinear)
    assert head.bits == head_bits
    assert isinstance(thinker_text_model(model.model).layers[0].self_attn.q, TorchLinear)
    assert not any(isinstance(module, TorchLinear) for module in thinker_multimodal_model(model.model).visual.modules())
    output = tmp_path / "quantized"
    model.save(str(output))
    # The default offload_to_disk=True keeps the in-memory model as a lazy
    # checkpoint-backed shell, so reload the saved checkpoint for Torch
    # inference instead of trying to materialize the shell in place.
    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
    reloaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16))
    assert isinstance(reloaded.model.thinker.lm_head, TorchLinear)
    assert reloaded.model.thinker.lm_head.bits == head_bits
    assert isinstance(thinker_text_model(reloaded.model).layers[0].self_attn.q, TorchLinear)
    assert not any(
        isinstance(module, TorchLinear)
        for module in thinker_multimodal_model(reloaded.model).visual.modules()
    )
    with torch.inference_mode():
        logits = reloaded(**inputs).logits
    assert torch.isfinite(logits).all()
    runtime_state = {name: tensor.clone() for name, tensor in reloaded.model.state_dict().items()}

    reloaded_again = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16))
    for name, tensor in reloaded_again.model.state_dict().items():
        torch.testing.assert_close(tensor, runtime_state[name], rtol=0, atol=0, msg=lambda msg: f"{name}: {msg}")
    with torch.inference_mode():
        torch.testing.assert_close(reloaded_again(**inputs).logits, logits, rtol=0, atol=0)


@pytest.mark.parametrize("method", ["gptq", "rtn"])
def test_omni_lm_head_rejects_shared_weights(tiny_omni_checkpoint, method):
    config_cls = QuantizeConfig if method == "gptq" else RTNConfig
    qcfg = config_cls(bits=4, group_size=32, lm_head=True, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(str(tiny_omni_checkpoint), quantization=qcfg, backend=BACKEND.TORCH)
    embedding = thinker_text_model(model.model).token_embedding
    assert not embedding.weight.is_meta
    model.model.thinker.lm_head.weight = embedding.weight
    assert model.model.thinker.lm_head.weight is embedding.weight
    assert (
        model.model.thinker.lm_head.weight.untyped_storage().data_ptr()
        == embedding.weight.untyped_storage().data_ptr()
    )
    inputs = {"input_ids": torch.arange(4, 36).unsqueeze(0), "attention_mask": torch.ones(1, 32, dtype=torch.long)}

    with pytest.raises(NotImplementedError, match="tied weights"):
        model.quantize(CalibrationConfig(dataset=[inputs]), backend=BACKEND.TORCH)

    assert model.model.thinker.lm_head.weight is embedding.weight
    assert not any(isinstance(module, TorchLinear) for module in model.model.modules())


@pytest.mark.parametrize("method", ["gptq", "rtn"])
def test_omni_saved_checkpoint_uses_source_hf_layout(tiny_omni_checkpoint, tmp_path, method):
    """The towers and embeddings must be saved in the source HF key layout.

    Transformers 5.22 keeps ``thinker.audio_tower``/``thinker.visual`` under
    ``thinker.model.*`` and ``embed_tokens`` under
    ``thinker.model.language_model.*`` in memory. Writing those runtime names
    produced a checkpoint the loader could not map back, so the towers and
    embeddings reloaded as ``torch.empty`` garbage (issue #4758).
    """

    config_cls = QuantizeConfig if method == "gptq" else RTNConfig
    qcfg = config_cls(
        bits=4, group_size=32, desc_act=False, lm_head=False, placement=PlacementConfig(device="cpu"), format=FORMAT.GPTQ,
    )
    model = GPTQModel.load(
        str(tiny_omni_checkpoint), quantization=qcfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16),
    )
    inputs = {"input_ids": torch.arange(4, 36).unsqueeze(0), "attention_mask": torch.ones(1, 32, dtype=torch.long)}
    model.quantize(CalibrationConfig(dataset=[inputs]), backend=BACKEND.TORCH)
    output = tmp_path / "quantized"
    model.save(str(output))

    saved = load_file(str(output / "model.safetensors"))
    assert "thinker.audio_tower.conv1.weight" in saved
    assert "thinker.model.audio_tower.conv1.weight" not in saved
    assert "thinker.visual.patch_embed.proj.weight" in saved
    assert "thinker.model.visual.patch_embed.proj.weight" not in saved
    assert "thinker.model.embed_tokens.weight" in saved
    assert "thinker.model.language_model.embed_tokens.weight" not in saved
    assert "thinker.model.token_embedding.weight" not in saved
    # The decoder lives under `thinker.model.layers` in a source checkpoint.
    assert "thinker.model.layers.0.input_layernorm.weight" in saved
    assert "thinker.model.language_model.layers.0.input_layernorm.weight" not in saved
    assert "thinker.model.layers.0.self_attn.q_proj.qweight" in saved
    assert "thinker.model.layers.0.mlp.gate_proj.qweight" in saved
    assert "thinker.audio_tower.layers.0.self_attn.q_proj.weight" in saved
    assert "thinker.audio_tower.layers.0.fc1.weight" in saved
    assert "thinker.visual.blocks.0.attn.q.weight" in saved
    assert "thinker.visual.blocks.0.mlp.gate_proj.weight" in saved
    assert "thinker.visual.blocks.0.norm1.weight" in saved
    assert not any(
        key.startswith(("thinker.model.audio_tower.", "thinker.model.visual.", "thinker.model.language_model."))
        for key in saved
    )

    dtype = saved["thinker.audio_tower.conv1.weight"].dtype
    reloaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=dtype))
    multimodal = thinker_multimodal_model(reloaded.model)
    text_model = thinker_text_model(reloaded.model)
    for name, tensor in (
        ("thinker.audio_tower.conv1.weight", multimodal.audio_tower.conv1.weight),
        ("thinker.visual.patch_embed.proj.weight", multimodal.visual.patch_embed.proj.weight),
        ("thinker.model.embed_tokens.weight", text_model.token_embedding.weight),
        ("thinker.audio_tower.layers.0.self_attn.q_proj.weight", multimodal.audio_tower.layers[0].self_attn.q.weight),
    ):
        torch.testing.assert_close(tensor, saved[name], rtol=0, atol=0, msg=lambda msg, name=name: f"{name}: {msg}")


def test_omni_checkpoint_key_for_save_composes_thinker_and_token2wav_layouts():
    save_key = Qwen2_5_OmniGPTQ.checkpoint_key_for_save
    assert save_key("thinker.model.audio_tower.conv1.weight") == "thinker.audio_tower.conv1.weight"
    assert save_key("thinker.model.visual.patch_embed.proj.weight") == "thinker.visual.patch_embed.proj.weight"
    assert (
        save_key("thinker.model.language_model.layers.0.input_layernorm.weight")
        == "thinker.model.layers.0.input_layernorm.weight"
    )
    assert save_key("thinker.model.language_model.token_embedding.weight") == "thinker.model.embed_tokens.weight"
    assert (
        save_key("thinker.model.language_model.layers.0.self_attn.q.weight")
        == "thinker.model.layers.0.self_attn.q_proj.weight"
    )
    assert (
        save_key("thinker.model.language_model.layers.0.mlp.gate.weight")
        == "thinker.model.layers.0.mlp.gate_proj.weight"
    )
    assert (
        save_key("thinker.model.visual.blocks.0.self_attn.k.weight")
        == "thinker.visual.blocks.0.attn.k.weight"
    )
    assert (
        save_key("thinker.model.visual.blocks.0.input_layernorm.weight")
        == "thinker.visual.blocks.0.norm1.weight"
    )
    assert (
        save_key("thinker.model.audio_tower.layers.0.self_attn.q.weight")
        == "thinker.audio_tower.layers.0.self_attn.q_proj.weight"
    )
    assert (
        save_key("thinker.model.audio_tower.layers.0.final_layernorm.weight")
        == "thinker.audio_tower.layers.0.final_layer_norm.weight"
    )
    assert (
        save_key("token2wav.code2wav_dit_model.transformer_blocks.0.self_attn.k.weight")
        == "token2wav.code2wav_dit_model.transformer_blocks.0.attn.to_k.weight"
    )
    assert (
        save_key("token2wav.code2wav_dit_model.transformer_blocks.0.self_attn.v.weight")
        == "token2wav.code2wav_dit_model.transformer_blocks.0.attn.to_v.weight"
    )
    assert (
        save_key("token2wav.code2wav_dit_model.transformer_blocks.0.mlp.ff.0.weight")
        == "token2wav.code2wav_dit_model.transformer_blocks.0.ff.ff.0.weight"
    )


@pytest.mark.parametrize("method", ["gptq", "rtn"])
def test_omni_save_copies_speaker_dictionary(tiny_omni_checkpoint, tmp_path, method):
    """A saved checkpoint must carry `spk_dict.pt` and restore its speaker map.

    Quantized loads build the model with `from_config`, which bypasses the
    port's `from_pretrained` speaker hook. Without the copied dictionary the
    reloaded `speaker_map` is empty and `generate()` raises before it reads
    `generation_mode`, so text-only generation fails too (issue #6173).
    """

    config_cls = QuantizeConfig if method == "gptq" else RTNConfig
    qcfg = config_cls(
        bits=4, group_size=32, desc_act=False, lm_head=False, placement=PlacementConfig(device="cpu"), format=FORMAT.GPTQ,
    )
    model = GPTQModel.load(
        str(tiny_omni_checkpoint), quantization=qcfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16),
    )
    inputs = {"input_ids": torch.arange(4, 36).unsqueeze(0), "attention_mask": torch.ones(1, 32, dtype=torch.long)}
    model.quantize(CalibrationConfig(dataset=[inputs]), backend=BACKEND.TORCH)
    output = tmp_path / "quantized"
    model.save(str(output))

    source_dict = tiny_omni_checkpoint / "spk_dict.pt"
    saved_dict = output / "spk_dict.pt"
    assert saved_dict.read_bytes() == source_dict.read_bytes()

    reloaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))
    assert set(reloaded.model.speaker_map) == {"Chelsie"}
    # The tiny fixture disables audio output; `generate()` still reads one
    # talker attribute while building the audio kwargs it will not use for a
    # text-only request. Supply that attribute so the call reaches the thinker
    # and proves the speaker gate now passes.
    reloaded.model.talker = SimpleNamespace(codec_pad_token=0)
    reloaded.model.has_talker = False
    with torch.inference_mode():
        generated = reloaded.generate(**inputs, max_new_tokens=1, generation_mode="text")
    assert generated.shape[0] == 1


def test_omni_load_fails_loudly_on_unmapped_checkpoint_keys(tiny_omni_checkpoint, tmp_path):
    """A genuinely unmapped checkpoint key must not load silently.

    The runtime key converter is idempotent on keys that already name runtime
    parameters (see the sibling test below), but a key that maps to no
    parameter leaves the tower on ``torch.empty`` storage. The loader must name
    the missing parameter instead of returning a model that runs on random
    values (issue #4758).
    """

    qcfg = RTNConfig(bits=4, group_size=32, desc_act=False, lm_head=False, placement=PlacementConfig(device="cpu"), format=FORMAT.GPTQ)
    model = GPTQModel.load(
        str(tiny_omni_checkpoint), quantization=qcfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16),
    )
    inputs = {"input_ids": torch.arange(4, 36).unsqueeze(0), "attention_mask": torch.ones(1, 32, dtype=torch.long)}
    model.quantize(CalibrationConfig(dataset=[inputs]), backend=BACKEND.TORCH)
    output = tmp_path / "quantized"
    model.save(str(output))

    checkpoint = output / "model.safetensors"
    state = load_file(str(checkpoint))
    state["thinker.unknown_tower.conv1.weight"] = state.pop("thinker.audio_tower.conv1.weight")
    save_file(state, str(checkpoint))

    with pytest.raises(RuntimeError, match=r"non-quantized parameter\(s\).*thinker\.model\.audio_tower\.conv1\.weight"):
        GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))


def test_omni_load_accepts_runtime_layout_checkpoint_keys(tiny_omni_checkpoint, tmp_path):
    """Runtime-layout keys already name the live parameters and load directly.

    The loader keeps a checkpoint key that names a runtime parameter instead of
    renaming it through the HF source map (#5131). An older checkpoint written
    in the runtime layout therefore loads into the matching tensor instead of
    leaving it on ``torch.empty`` storage.
    """

    qcfg = RTNConfig(bits=4, group_size=32, desc_act=False, lm_head=False, placement=PlacementConfig(device="cpu"), format=FORMAT.GPTQ)
    model = GPTQModel.load(
        str(tiny_omni_checkpoint), quantization=qcfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16),
    )
    inputs = {"input_ids": torch.arange(4, 36).unsqueeze(0), "attention_mask": torch.ones(1, 32, dtype=torch.long)}
    model.quantize(CalibrationConfig(dataset=[inputs]), backend=BACKEND.TORCH)
    output = tmp_path / "quantized"
    model.save(str(output))

    checkpoint = output / "model.safetensors"
    state = load_file(str(checkpoint))
    expected = state.pop("thinker.audio_tower.conv1.weight")
    state["thinker.model.audio_tower.conv1.weight"] = expected
    save_file(state, str(checkpoint))

    reloaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))
    loaded = thinker_multimodal_model(reloaded.model).audio_tower.conv1.weight
    torch.testing.assert_close(loaded, expected, rtol=0, atol=0)


@pytest.mark.parametrize("with_info", [False, True])
def test_native_speaker_asset_uses_checkpoint_auth(tiny_omni_checkpoint, monkeypatch, with_info):
    from gptqmodel.models.ports.native.qwen2_5_omni import modeling_qwen2_5_omni as omni

    cached_file = omni.cached_file
    requests = []

    def resolve(src, filename, **options):
        requests.append((src, filename, options.get("token")))
        return cached_file(src, filename, **options)

    monkeypatch.setattr(omni, "cached_file", resolve)
    result = omni.Qwen2_5OmniForConditionalGeneration.load(
        src=tiny_omni_checkpoint, auth="fixture-auth", local_files_only=True, output_loading_info=with_info,
    )
    if with_info:
        model, info = result
        assert isinstance(info, dict)
    else:
        model = result
    assert requests == [(tiny_omni_checkpoint, "spk_dict.pt", "fixture-auth")]
    assert model.speaker_map == {"Chelsie": {}}
