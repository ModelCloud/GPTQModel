# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pcre
import pytest
import torch
from tokenicer.compat.tokenization.legacy_seamless import SeamlessM4TTokenizer

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
    SaveConfig,
    ShardConfig,
)
from gptqmodel.models.definitions.seamless_m4t_v2 import SeamlessM4Tv2QModel, SeamlessM4Tv2TextQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.seamless_m4t.checkpoint import text_key
from gptqmodel.models.ports.seamless_m4t.processing import SeamlessM4TFeatureExtractor
from gptqmodel.models.ports.seamless_m4t_v2.checkpoint import checkpoint_key
from gptqmodel.models.ports.seamless_m4t_v2.configuration import (
    SeamlessM4Tv2Config,
    SeamlessM4Tv2GenerationConfig,
    SeamlessM4Tv2TextConfig,
)
from gptqmodel.models.ports.seamless_m4t_v2.modeling import SeamlessM4Tv2ForSpeechToText, SeamlessM4Tv2ForTextToText
from tests.module_tree.test_seamless_m4t_port import settings, waveforms
from tests.test_tokenization_legacy_batch15 import _write_seamless_checkpoint


def test_released_geometry_and_decoder_plan():
    with torch.device("meta"):
        model = SeamlessM4Tv2ForSpeechToText(SeamlessM4Tv2Config())
    # The two published shard headers supply 802 speech tensors, 626 text decoder
    # tensors, and the shared embedding. The tied head adds no checkpoint tensor.
    shapes = {key: list(value.shape) for key, value in model.state_dict().items() if key != "lm_head.weight"}
    assert len(shapes) == 1429
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == (
        "688c4a6e164c6e1655fb3835236e3b519afac903c012a597e9ac22573f595340"
    )
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    layer = model.get_decoder().layers[0]
    plan = ModulePlan.from_tree(SeamlessM4Tv2QModel.module_tree)
    owners = {key.rpartition(".")[0] for key in layer.state_dict()}
    specs = [plan.find(owner) for owner in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 10
    assert SeamlessM4Tv2QModel.awq_fold_declarations(None, layer) == []

    # The rest of the release belongs to text encoding (386), text-to-units
    # (210), and the vocoder (207). Unknown checkpoint branches stay visible.
    ignored = pcre.compile("|".join(model._keys_to_ignore_on_load_unexpected))
    for branch in ("text_encoder", "t2u_model", "vocoder"):
        assert ignored.match(f"{branch}.layers.0.weight")
        assert not ignored.match(f"{branch}_extra.layers.0.weight")
    assert not ignored.match("speech_encoder.encoder.layers.0.self_attn.distance_embedding.weight")


@torch.no_grad()
def test_chunked_padding_logits_and_generation_match_reference():
    hf = pytest.importorskip("transformers")
    options = settings(speech_encoder_chunk_size=6, speech_encoder_left_chunk_num=1)
    torch.manual_seed(249)
    reference = hf.SeamlessM4Tv2ForSpeechToText(hf.SeamlessM4Tv2Config(**options)).eval()
    native = SeamlessM4Tv2ForSpeechToText(SeamlessM4Tv2Config(**options)).eval()
    native.load_state_dict({checkpoint_key(key): tensor for key, tensor in reference.state_dict().items()}, strict=True)
    for model in (reference, native):
        model.generation_config.text_decoder_lang_to_code_id = {"fra": 10}
    features = torch.randn(2, 17, 32)
    mask = torch.tensor([[1] * 17, [1] * 11 + [0] * 6])
    batch = {"input_features": features, "attention_mask": mask}
    forward = {"decoder_input_ids": torch.tensor([[3, 10, 4], [3, 10, 7]]), "output_attentions": True}
    if hf.__version__ == "5.26.0":
        stock = reference(**batch, **forward)
        assert stock.encoder_attentions[0][0, 0, 0, 6:].count_nonzero() == 11
    params = {"max_new_tokens": 4, "num_beams": 2, "tgt_lang": "fra"}
    short = {key: value[:1, :5] for key, value in batch.items()}
    assert torch.equal(native.generate(**short, **params), reference.generate(**short, **params))

    def to_eager_bias(module, args, kwargs):
        # Transformers 5.26 eager adds bool masks as 0/1. Normalize to additive
        # bias so the eager oracle enforces the same visibility as stock SDPA.
        keep = kwargs["attention_mask"]
        if keep is not None and keep.dtype == torch.bool:
            dtype = kwargs["hidden_states"].dtype
            kwargs["attention_mask"] = torch.zeros_like(keep, dtype=dtype).masked_fill(~keep, torch.finfo(dtype).min)
        return args, kwargs

    for layer in reference.speech_encoder.encoder.layers:
        layer.self_attn.register_forward_pre_hook(to_eager_bias, with_kwargs=True)
    actual = native(**batch, **forward)
    expected = reference(**batch, **forward)
    for key in ("logits", "encoder_last_hidden_state", "encoder_attentions", "cross_attentions"):
        torch.testing.assert_close(actual[key], expected[key], atol=2e-6, rtol=1e-5)
    sdpa_options = dict(options, attn_implementation="sdpa")
    sdpa = hf.SeamlessM4Tv2ForSpeechToText(hf.SeamlessM4Tv2Config(**sdpa_options)).eval()
    sdpa.load_state_dict(reference.state_dict(), strict=True)
    sdpa.generation_config.text_decoder_lang_to_code_id = {"fra": 10}
    torch.testing.assert_close(sdpa(**batch, decoder_input_ids=forward["decoder_input_ids"]).logits, actual.logits)

    assert actual.encoder_attentions[0][:, 0, [0, 6, 12]].count_nonzero(-1).tolist() == [[6, 12, 11], [6, 11, 5]]
    encoded = native.get_encoder()(**batch)
    assert encoded.attention_mask.tolist() == [[True] * 5, [True] * 3 + [False] * 2]
    generated = native.generate(**batch, **params)
    assert generated[:, 1].tolist() == [10, 10]
    assert torch.equal(generated, native.generate(**batch, **params, use_cache=False))
    assert torch.equal(generated, reference.generate(**batch, **params))
    assert torch.equal(generated, sdpa.generate(**batch, **params))


@pytest.fixture
def checkpoint(tmp_path):
    path = _write_seamless_checkpoint(tmp_path / "dense", model_type="seamless_m4t_v2")
    SeamlessM4TFeatureExtractor(feature_size=16, num_mel_bins=16).save(path)
    with torch.random.fork_rng():
        torch.manual_seed(913)
        model = SeamlessM4Tv2ForSpeechToText(SeamlessM4Tv2Config(**settings(speech_encoder_chunk_size=6))).eval()
    model.generation_config = SeamlessM4Tv2GenerationConfig(
        bos_token_id=2, eos_token_id=3, pad_token_id=0, decoder_start_token_id=3,
        text_decoder_lang_to_code_id={"fra": 5},
    )
    weights = model.state_dict()
    for native, released in (
        ("model.decoder.token_embedding.weight", "shared.weight"),
        ("model.encoder.encoder.layers.0.self_attn.relative_key_embedding.weight",
         "speech_encoder.encoder.layers.0.self_attn.distance_embedding.weight"),
        ("model.encoder.encoder.layers.0.conv.depth_layernorm.weight",
         "speech_encoder.encoder.layers.0.conv_module.depthwise_layer_norm.weight"),
    ):
        weights[released] = weights.pop(native)
    weights.pop("lm_head.weight")
    for branch in ("text_encoder", "t2u_model", "vocoder"):
        weights[f"{branch}.weight"] = torch.ones(32, 32)
    model.save(path, state_dict=weights, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    assert (path / "model.safetensors.index.json").is_file()
    sidecar = path / "generation_config.json"
    payload = json.loads(sidecar.read_text())
    sidecar.write_text(json.dumps(dict(payload, char_to_id={"a": 1}, id_to_text={"1": "a"})))
    return path, model


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_sharded_checkpoint_packs_and_keeps_translation_languages(checkpoint, tmp_path, method):
    source, dense = checkpoint
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    quant.fallback = None
    model = GPTQModel.load(source, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert isinstance(model.processor.tokenizer, SeamlessM4TTokenizer)
    if method is GPTQConfig:
        key, *_ = model.checkpoint_source.resolve_tensor_source("model.decoder.token_embedding", "weight")
        assert key == "shared.weight"
    assert model.model.generation_config.text_decoder_lang_to_code_id == {"fra": 5}
    assert not hasattr(model.model.generation_config, "id_to_text")
    waveform = waveforms()[0]
    batch = model.processor(waveform, sampling_rate=16000)
    decoder = model.processor.tokenizer(text_target="hello world", tgt_lang="fra", return_tensors="pt")
    row = {**batch, "decoder_input_ids": decoder.input_ids, "decoder_attention_mask": decoder.attention_mask}
    model.quantize(CalibrationConfig(dataset=[row], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    model.save(output)
    packed = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    encoder = packed.model.get_encoder()
    assert not any(hasattr(layer, "qweight") for layer in encoder.modules())
    for layer in packed.model.get_decoder().layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 10
    for key, value in encoder.state_dict().items():
        torch.testing.assert_close(value, dense.get_encoder().state_dict()[key].to(value))
    assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    native_batch = packed.processor(waveform, sampling_rate=16000)
    torch.testing.assert_close(dict(native_batch), dict(batch))
    translated = packed.generate(**native_batch, tgt_lang="fra", max_new_tokens=4)
    assert translated[0, 1].item() == 5
    sidecar = json.loads((output / "generation_config.json").read_text())
    assert sidecar["text_decoder_lang_to_code_id"] == {"fra": 5}
    assert sidecar.keys().isdisjoint({"char_to_id", "id_to_text"})


def test_text_release_inventory_and_plan():
    with torch.device("meta"):
        model = SeamlessM4Tv2ForTextToText(SeamlessM4Tv2TextConfig())
    shapes = {key: list(value.shape) for key, value in model.state_dict().items()}
    # 1,013 released text tensors plus the decoder and output embedding aliases.
    assert len(shapes) == 1015
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == (
        "f6ff0c8e2cd747d6b3d267c6b1e2e0c68bf13799b4fd4c152a4f85432611c693"
    )
    plan = ModulePlan.from_tree(SeamlessM4Tv2TextQModel.module_tree)
    for layer in model.get_decoder().layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        specs = [plan.find(owner) for owner in owners]
        assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
        assert sum(spec.quantize for spec in specs) == 10
        assert SeamlessM4Tv2TextQModel.awq_fold_declarations(None, layer) == []


_TEXT = settings(encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=64)


@torch.inference_mode()
def test_text_translation_matches_reference():
    hf = pytest.importorskip("transformers", minversion="5.26.0")
    reference = hf.SeamlessM4Tv2ForTextToText(hf.SeamlessM4Tv2Config(**_TEXT)).eval()
    native = SeamlessM4Tv2ForTextToText(SeamlessM4Tv2TextConfig(**_TEXT)).eval()
    native.load_state_dict({text_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    inputs = {"input_ids": torch.tensor([[7, 9, 11, 3], [7, 8, 3, 0]]),
              "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])}
    decoder = torch.tensor([[3, 5, 6], [3, 5, 9]])
    expected = reference(**inputs, decoder_input_ids=decoder)
    actual = native(**inputs, decoder_input_ids=decoder)
    torch.testing.assert_close(actual.encoder_last_hidden_state, expected.encoder_last_hidden_state)
    torch.testing.assert_close(actual.logits, expected.logits)
    for model in (native, reference):
        model.generation_config.text_decoder_lang_to_code_id = {"fra": 5}
    options = {"tgt_lang": "fra", "max_new_tokens": 4, "num_beams": 2}
    assert torch.equal(native.generate(**inputs, **options), reference.generate(**inputs, **options))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_text_packed_translation(tmp_path, method):
    source = _write_seamless_checkpoint(tmp_path / "text", model_type="seamless_m4t_v2")
    model = SeamlessM4Tv2ForTextToText(SeamlessM4Tv2TextConfig(**_TEXT)).eval()
    model.generation_config.text_decoder_lang_to_code_id = {"fra": 5}
    state = model.state_dict()
    state["shared.weight"] = state.pop("model.encoder.token_embedding.weight")
    state.pop("model.decoder.token_embedding.weight")
    state.pop("lm_head.weight")
    model.save(source, state_dict=state)
    cpu = PlacementConfig(device="cpu")
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH}
    live = GPTQModel.load(source, quantization=quant, **options)
    row = {"input_ids": torch.tensor([[7, 8, 3]]), "decoder_input_ids": torch.tensor([[3, 5, 9]])}
    live.quantize(CalibrationConfig(dataset=[row], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    live.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert type(packed) is SeamlessM4Tv2TextQModel
    assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    assert not any(hasattr(m, "qweight") for m in packed.model.get_encoder().modules())
    assert sum(hasattr(m, "qweight") for m in packed.model.get_decoder().modules()) == 20
    with torch.inference_mode():
        torch.testing.assert_close(packed(**row).logits, live(**row).logits, atol=0, rtol=0)
        assert packed.generate(input_ids=row["input_ids"], tgt_lang="fra", max_new_tokens=3)[0, 1] == 5
