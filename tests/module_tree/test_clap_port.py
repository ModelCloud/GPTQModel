# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.clap import ClapQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.clap.configuration import ClapConfig
from gptqmodel.models.ports.clap.modeling import ClapAudioModel, ClapAudioModelWithProjection, ClapModel
from gptqmodel.models.ports.clap.processing import ClapFeatureExtractor
from gptqmodel.models.ports.native.auto import NativeProcessor
from gptqmodel.weight_loader import safe_open


_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_clap_plan():
    # laion/clap-htsat-unfused at 8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a
    config = ClapConfig.load(Path(__file__).parents[1] / "fixtures/ports/clap")
    with torch.device("meta"):
        model = ClapModel(config)
    shapes = {name: list(v.shape) for name, v in model.state_dict().items()}
    assert len(shapes) == 445
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert digest == "fece22b2b202548d6131dc1fd6d4d0f2de0e9cc3901aa1ba37fc566157ed0f84"
    plan = ModulePlan.from_tree(ClapQModel.module_tree)
    for layer in model.encoder.stages[3].layers:
        owners = {name.rpartition(".")[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _TARGETS
        assert ClapQModel.awq_fold_declarations(None, layer) == []


def test_clap_rejects_unsupported_inputs():
    with pytest.raises(ValueError, match="non-overlapping"):
        ClapConfig(audio_config={"patch_stride": [2, 2]})
    extractor = ClapFeatureExtractor()
    with pytest.raises(ValueError, match="48000"):
        extractor(torch.zeros(8000), sampling_rate=8000)
    with pytest.raises(ValueError, match="ten seconds"):
        extractor(torch.zeros(480001))


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_cls", [ClapModel, ClapAudioModel, ClapAudioModelWithProjection])
def test_clap_reload(tmp_path, recipe, fused, model_cls):
    standalone = model_cls is not ClapModel
    root = tmp_path
    tmp_path = root / "nested" / "clap"
    config = ClapConfig(
        audio_config={"enable_fusion": fused, "projection_dim": 16, "patch_embeds_hidden_size": 8, "num_attention_heads": [1, 2, 4, 8], "depths": [1, 1, 1, 1]},
        text_config={"vocab_size": 8, "num_hidden_layers": 1, "hidden_size": 32, "intermediate_size": 64,
                     "num_attention_heads": 4},
        projection_dim=16,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(234)
        dense = model_cls(config.audio_config if standalone else config).eval().bfloat16()
    state = dense.state_dict()
    legacy = "audio_model.audio_encoder.layers.3.blocks.0.attention.self.query.weight"
    if model_cls is ClapAudioModel:
        legacy = legacy.removeprefix("audio_model.")
    state[legacy] = state.pop("encoder.stages.3.layers.0.self_attn.q.weight")
    dense.save(tmp_path, state_dict=state)
    if not standalone:
        (tmp_path / "vocab.json").write_text(json.dumps({"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5}))
        (tmp_path / "merges.txt").write_text("#version: 0.2\n")
        (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "RobertaTokenizer"}))
    ClapFeatureExtractor(truncation="fusion" if fused else "rand_trunc").save(tmp_path)
    if standalone:
        path = tmp_path / "preprocessor_config.json"
        metadata = json.loads(path.read_text())
        metadata["processor_class"] = "ClapProcessor"
        path.write_text(json.dumps(metadata))
        assert isinstance(NativeProcessor.load(tmp_path, local_files_only=True), ClapFeatureExtractor)
    opts = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "hub": HubConfig(offline=True),
                "dtypes": DtypeConfig(compute=torch.bfloat16)}
    q = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(root, quantization=q, **{**opts, "hub": HubConfig(subfolder="nested/clap", offline=True)})
    rows = [dict(working.processor(audio=torch.sin(torch.arange(24000) * rate))) for rate in (0.1, 0.2)]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    working.save(dst)
    targets = {"encoder.stages.3.layers.0." + n for n in _TARGETS}
    with safe_open(dst / "model.safetensors", framework="pt") as packed:
        assert {k.removesuffix(".qweight") for k in packed.keys() if k.endswith(".qweight")} == targets
        for k, v in dense.state_dict().items():
            if k.rpartition(".")[0] not in targets:
                torch.testing.assert_close(packed.get_tensor(k), v, atol=0, rtol=0)
    loaded = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **opts)
    if standalone:
        assert loaded.tokenizer is None
        inputs = loaded.processor(audio=torch.sin(torch.arange(24000) * 0.1))
        inputs["input_features"] = inputs.input_features.bfloat16()
        with torch.inference_mode():
            result = loaded.model(**inputs)
            assert result.last_hidden_state.shape == (1, 64, 2, 32)
            pooled = result.last_hidden_state.mean((2, 3))
            if model_cls is ClapAudioModelWithProjection:
                assert result.audio_embeds.shape == (1, 16)
                torch.testing.assert_close(result.audio_embeds, dense.audio_projection(pooled), atol=0, rtol=0)
                torch.testing.assert_close(result.audio_embeds, working.model(**inputs).audio_embeds, atol=0, rtol=0)
            else:
                torch.testing.assert_close(result.pooler_output, pooled)
            torch.testing.assert_close(result.last_hidden_state, working.model(**inputs).last_hidden_state, atol=0, rtol=0)
        return
    inputs = loaded.processor(audio=torch.sin(torch.arange(24000) * 0.1), text=["a", "b"])
    torch.testing.assert_close(rows[0]["input_features"], inputs.input_features, atol=0, rtol=0)
    inputs["input_features"] = inputs.input_features.bfloat16()
    with torch.inference_mode():
        result = loaded.model(**inputs)
        assert result.logits_per_audio.shape == (1, 2)
        assert result.logits_per_text.shape == (2, 1)
        torch.testing.assert_close(result.logits_per_audio, working.model(**inputs).logits_per_audio, atol=0, rtol=0)


@pytest.mark.parametrize(("fused", "patch"), [(False, 4), (True, 4), (True, 8)])
def test_clap_reference(fused, patch):
    from transformers import ClapConfig as ReferenceConfig
    from transformers import ClapModel as Reference

    from gptqmodel.models.ports.clap.checkpoint import checkpoint_key

    audio = {"patch_embeds_hidden_size": 8, "num_attention_heads": [1, 2, 4, 8], "depths": [2, 1, 1, 1],
             "window_size": 32 // patch, "patch_size": patch, "patch_stride": [patch, patch],
             "projection_hidden_size": 64, "hidden_size": 64, "enable_fusion": fused, "projection_dim": 16}
    text = {"vocab_size": 16, "num_hidden_layers": 1, "hidden_size": 32, "intermediate_size": 64,
            "num_attention_heads": 4, "projection_hidden_size": 32, "projection_dim": 16,
            "type_vocab_size": 1, "layer_norm_eps": 1e-12}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(546)
        ref = Reference(ReferenceConfig(audio_config=audio.copy(), text_config=text.copy(),
                                        projection_dim=16, attn_implementation="eager")).eval()
        model = ClapModel(ClapConfig(audio_config=audio, text_config=text, projection_dim=16,
                                     attn_implementation="eager")).eval()
        inputs = {"input_ids": torch.tensor([[0, 3, 2, 1], [0, 4, 6, 2]]),
                  "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
                  "input_features": torch.randn(2, 4 if fused else 1, 1001, 64),
                  "is_longer": torch.tensor([[True], [False]])}
    mapped = {checkpoint_key(k): v for k, v in ref.state_dict().items()}
    # The native text encoder reconstructs these indices when loading the embeddings.
    assert mapped.pop("text_model.embeddings.position_ids").equal(torch.arange(514)[None])
    assert not mapped.pop("text_model.embeddings.token_type_ids").any()
    model.load_state_dict(mapped, strict=True)
    standalone = ClapAudioModel(model.config.audio_config).eval()
    standalone.load_state_dict({key: mapped[key] for key in standalone.state_dict()}, strict=True)
    with torch.inference_mode():
        audio_inputs = {key: inputs[key] for key in ("input_features", "is_longer")}
        reference_features = ref.audio_model(**audio_inputs)
        features = standalone(**audio_inputs)
        for field in ("last_hidden_state", "pooler_output"):
            torch.testing.assert_close(features[field], reference_features[field], atol=1e-5, rtol=1e-5)
        projected = ClapAudioModelWithProjection(model.config.audio_config).eval()
        projected.load_state_dict({key: mapped[key] for key in projected.state_dict()}, strict=True)
        embeddings, feature_map = projected(**audio_inputs, return_dict=False)
        torch.testing.assert_close(embeddings, ref.audio_projection(reference_features.pooler_output), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(feature_map, reference_features.last_hidden_state, atol=1e-5, rtol=1e-5)
        expected = ref(**inputs)
        actual = model(**inputs)
    for name in ("audio_embeds", "text_embeds", "logits_per_audio", "logits_per_text"):
        torch.testing.assert_close(actual[name], expected[name], atol=1e-5, rtol=1e-5)


def test_clap_fused_waveforms():
    import numpy as np
    from transformers import ClapFeatureExtractor as Reference

    signals = [np.zeros(48000), np.sin(np.arange(600000) * 0.019)]
    state = np.random.get_state()
    try:
        np.random.seed(7)
        reference = Reference(truncation="fusion", frequency_min=50)(signals, sampling_rate=48000, return_tensors="pt")
        np.random.seed(7)
        actual = ClapFeatureExtractor(truncation="fusion")(signals, sampling_rate=48000)
    finally:
        np.random.set_state(state)
    assert actual.is_longer.tolist() == [[False], [True]]
    torch.testing.assert_close(actual.input_features, reference.input_features)


def test_clap_defaults_to_eager_and_rejects_sdpa():
    audio = {"patch_embeds_hidden_size": 8, "num_attention_heads": [1, 2, 4, 8], "depths": [2, 1, 1, 1],
             "projection_hidden_size": 64, "hidden_size": 64, "enable_fusion": False, "projection_dim": 16}
    text = {"vocab_size": 16, "num_hidden_layers": 1, "hidden_size": 32, "intermediate_size": 64,
            "num_attention_heads": 4, "projection_hidden_size": 32, "projection_dim": 16,
            "type_vocab_size": 1, "layer_norm_eps": 1e-12}
    model = ClapModel(ClapConfig(audio_config=audio, text_config=text, projection_dim=16))
    assert model.config.resolved_attn == "eager"
    assert model.encoder.config.resolved_attn == "eager"
    assert model.text_model.config.resolved_attn == "eager"
    with pytest.raises(ValueError, match="does not support"):
        ClapModel(ClapConfig(audio_config=audio, text_config=text, projection_dim=16,
                             attn_implementation="sdpa"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_clap_attention_matches_reference(dtype):
    from transformers import ClapConfig as ReferenceConfig
    from transformers import ClapModel as Reference

    from gptqmodel.models.ports.clap.checkpoint import checkpoint_key

    audio = {"patch_embeds_hidden_size": 8, "num_attention_heads": [1, 2, 4, 8], "depths": [2, 1, 1, 1],
             "projection_hidden_size": 64, "hidden_size": 64, "enable_fusion": False, "projection_dim": 16}
    text = {"vocab_size": 16, "num_hidden_layers": 1, "hidden_size": 32, "intermediate_size": 64,
            "num_attention_heads": 4, "projection_hidden_size": 32, "projection_dim": 16,
            "type_vocab_size": 1, "layer_norm_eps": 1e-12}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(546)
        reference = Reference(ReferenceConfig(audio_config=audio.copy(), text_config=text.copy(),
                                              projection_dim=16)).eval()
        model = ClapModel(ClapConfig(audio_config=audio, text_config=text, projection_dim=16)).eval()
        inputs = {"input_ids": torch.tensor([[0, 3, 2, 1], [0, 4, 6, 2]]),
                  "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
                  "input_features": torch.randn(2, 1, 1001, 64) * 4}
    mapped = {checkpoint_key(k): v for k, v in reference.state_dict().items()}
    mapped.pop("text_model.embeddings.position_ids")
    mapped.pop("text_model.embeddings.token_type_ids")
    model.load_state_dict(mapped, strict=True)
    reference = reference.to(dtype)
    model = model.to(dtype)
    inputs = {k: v.to(dtype) if v.is_floating_point() else v for k, v in inputs.items()}
    expected = reference(**inputs)
    actual = model(**inputs)
    atol = 1e-5 if dtype == torch.float32 else 0.0
    for name in ("audio_embeds", "text_embeds", "logits_per_audio", "logits_per_text"):
        torch.testing.assert_close(actual[name], expected[name], atol=atol, rtol=0)


@pytest.mark.parametrize("padding", ["pad", "repeat", "repeatpad"])
def test_clap_waveform_padding(padding):
    audio = torch.linspace(-0.5, 0.5, 145000)
    if padding == "repeat":
        expected = audio.repeat(4)[:480000]
    else:
        copies = audio.repeat(3) if padding == "repeatpad" else audio
        expected = torch.nn.functional.pad(copies, (0, 480000 - copies.numel()))
    reference = ClapFeatureExtractor()(expected).input_features
    torch.testing.assert_close(ClapFeatureExtractor(padding=padding)(audio).input_features, reference)
    torch.testing.assert_close(ClapFeatureExtractor()(audio, padding=padding).input_features, reference)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("projected", [False, True])
def test_clap_text_encoder_without_tokenizer(tmp_path, recipe, projected):
    from gptqmodel.models.ports.clap.configuration import ClapTextConfig
    from gptqmodel.models.ports.clap.modeling import ClapTextModel, ClapTextModelWithProjection

    config = ClapTextConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, max_position_embeddings=16,
        num_attention_heads=4, num_hidden_layers=2, attn_implementation="eager",
    )
    source = tmp_path / "text"
    config.projection_dim = 16
    cls = ClapTextModelWithProjection if projected else ClapTextModel
    prefix = "text_model." if projected else ""
    feature = "text_embeds" if projected else "pooler_output"
    dense = cls(config).eval().bfloat16()
    state = dense.state_dict()
    state[prefix + "embeddings.word_embeddings.weight"] = state.pop(prefix + "embeddings.token_embedding.weight")
    state[prefix + "encoder.layer.0.attention.self.query.weight"] = state.pop(prefix + "encoder.layer.0.attention.self.q.weight")
    dense.save(source, state_dict=state)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16),
               "hub": HubConfig(offline=True)}
    cpu = PlacementConfig(device="cpu")
    args = {
        "input_ids": torch.tensor([[0, 7, 2, 1], [0, 4, 5, 2]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
    }
    loaded = GPTQModel.load(source, placement=cpu, **options)
    with torch.inference_mode():
        expected = dense(**args, position_ids=torch.tensor([[2, 3, 4, 1], [2, 3, 4, 5]]))
        actual = loaded.model(**args)
        for key in ("last_hidden_state", feature):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    working = GPTQModel.load(source, quantization=quant, **options)
    rows = [{key: value[i:i + 1] for key, value in args.items()} for i in range(2)]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    packed = GPTQModel.load(target, placement=cpu, **options)
    assert packed.tokenizer is None
    with safe_open(target / "model.safetensors", framework="pt") as tensors:
        assert len([key for key in tensors.keys() if key.endswith(".qweight")]) == 12
        for key, value in state.items():
            if key.startswith((prefix + "pooler.", "text_projection.")):
                torch.testing.assert_close(tensors.get_tensor(key), value, atol=0, rtol=0)
    with torch.inference_mode():
        result = packed.model(**args)
        expected = working.model(**args)
        assert result.last_hidden_state.shape == (2, 4, 32)
        assert result[feature].shape == (2, 16 if projected else 32)
        for key in ("last_hidden_state", feature):
            torch.testing.assert_close(result[key], expected[key], atol=0, rtol=0)
