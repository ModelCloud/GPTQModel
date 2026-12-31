# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch
from tokenizers import Tokenizer, models

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.canary import CanaryQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.canary.checkpoint import checkpoint_key
from gptqmodel.models.ports.canary.configuration import CanaryConfig
from gptqmodel.models.ports.canary.modeling import CanaryForConditionalGeneration
from gptqmodel.models.ports.canary.processing import CanaryProcessor
from gptqmodel.models.ports.native.auto import NativeForSpeechSeq2Seq, NativeModel
from gptqmodel.models.ports.native.parakeet.feature_extraction_parakeet import ParakeetFeatureExtractor
from gptqmodel.models.ports.runtime import TokenizersBackend


def tiny_config(head_dim=8):
    return {
        "vocab_size": 32,
        "encoder_config": {
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_mel_bins": 16, "subsampling_conv_channels": 8, "scale_input": False, "layerdrop": 0.0,
        },
        "decoder_config": {
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": head_dim, "max_position_embeddings": 32, "vocab_size": 32,
        },
    }


def waveforms():
    return [torch.linspace(0, 103, 3934).sin(), torch.linspace(0, 108, 6157).cos()]


def test_release_inventory_and_decoder_plan():
    # Pinned nvidia/canary-1b-v2 revision d4557063 contains both tied owners.
    with torch.device("meta"):
        model = CanaryForConditionalGeneration(CanaryConfig())
    shapes = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert len(shapes) == 1507
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "c71b0dd487628b79ba87627bd11083694d3ab3ea34a8032c413c630fc69f7d4a"
    plan = ModulePlan.from_tree(CanaryQModel.module_tree)
    layer = model.get_decoder().layers[0]
    owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
    expected = {
        f"{attn}.{projection}" for attn in ("self_attn", "cross_attn")
        for projection in ("q", "k", "v", "out")
    } | {"mlp.up", "mlp.down"}
    assert {name for name in owners if plan.find(name).quantize} == expected
    assert owners - expected == {"input_layernorm", "cross_attn_layer_norm", "pre_mlp_layernorm"}
    assert all("!" in plan.find(name).flags for name in owners - expected)
    assert plan.find("self_attn.q.unused") is None
    assert CanaryQModel.awq_fold_declarations(None, layer) == []


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@torch.no_grad()
def test_reference_parity_and_cross_attention_cache(implementation):
    transformers = pytest.importorskip("transformers")
    reference_config = transformers.CanaryConfig(**tiny_config(head_dim=12), attn_implementation=implementation)
    reference = transformers.CanaryForConditionalGeneration(reference_config).eval()
    config = CanaryConfig(**tiny_config(head_dim=12), attn_implementation=implementation)
    model = CanaryForConditionalGeneration(config).eval()
    translated = {checkpoint_key(key): value for key, value in reference.state_dict().items()}
    assert len(translated) == len(reference.state_dict())
    model.load_state_dict(translated, strict=True)
    assert model.get_decoder().layers[0].self_attn.q.weight.shape == (48, 32)
    assert model.get_decoder().layers[0].cross_attn.k.weight.shape == (24, 32)

    audio = [wave.numpy() for wave in waveforms()]
    features = ParakeetFeatureExtractor(feature_size=16)(audio, sampling_rate=16000, return_tensors="pt")
    oracle_features = transformers.ParakeetFeatureExtractor(feature_size=16)(
        audio, sampling_rate=16000, return_tensors="pt",
    )
    torch.testing.assert_close(dict(features), dict(oracle_features), atol=0, rtol=0)
    ids = torch.tensor([[7, 4, 11, 9], [7, 4, 12, 10]])
    positions = torch.tensor([[1, 2, 3, 4], [3, 4, 5, 6]])
    report = {"output_attentions": implementation == "eager", "output_hidden_states": True}
    actual = model(**features, decoder_input_ids=ids, decoder_position_ids=positions, use_cache=False, **report)
    expected = reference(**oracle_features, decoder_input_ids=ids, decoder_position_ids=positions,
                         use_cache=False, **report)
    for slot in ("logits", "encoder_last_hidden_state", "decoder_hidden_states",
                 "decoder_attentions", "cross_attentions"):
        torch.testing.assert_close(actual[slot] if slot in actual else None, expected[slot] if slot in expected else None)

    encoded = model.get_encoder()(**features, **report)
    assert encoded.attention_mask.sum(-1).tolist() == [3, 5]
    replay = model(encoder_outputs=encoded.to_tuple(), decoder_input_ids=ids, decoder_position_ids=positions,
                   logits_to_keep=1, use_cache=False)
    torch.testing.assert_close(replay.logits, expected.logits[:, -1:])
    torch.testing.assert_close(replay.encoder_hidden_states, encoded.hidden_states)
    torch.testing.assert_close(replay.encoder_attentions, encoded.attentions)
    labeled = model(encoder_outputs=encoded, decoder_input_ids=ids, decoder_position_ids=positions,
                    labels=ids, logits_to_keep=1, use_cache=False)
    torch.testing.assert_close(labeled.logits, expected.logits)
    torch.testing.assert_close(labeled.loss, torch.nn.functional.cross_entropy(expected.logits.transpose(1, 2), ids))
    first = model(encoder_outputs=encoded, decoder_input_ids=ids[:, :-1], decoder_position_ids=positions[:, :-1])
    cross_keys = first.cache.cross_attention_cache.layers[0].keys
    step = model(encoder_outputs=encoded, decoder_input_ids=ids[:, -1:], decoder_position_ids=positions[:, -1:],
                 cache=first.cache)
    torch.testing.assert_close(step.logits, actual.logits[:, -1:])
    assert step.cache.cross_attention_cache.layers[0].keys is cross_keys
    assert step.cache.get_seq_length() == ids.shape[1]

    generation = {"decoder_input_ids": ids, "max_new_tokens": 4, "suppress_tokens": [3]}
    live = model.generate(**features, **generation)
    assert torch.equal(live, model.generate(**features, use_cache=False, **generation))
    assert torch.equal(live, reference.generate(**oracle_features, **generation))


def build_checkpoint(path, *, hop=160, marker="a", french_id=9):
    vocab = {
        "<unk>": 0, "x": 1, "<pad>": 2, "<eos>": 3, "<bos>": 4, "a": 5, "b": 6,
        "<start>": 7, "<en>": 8, "<fr>": french_id,
    }
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    backend.add_special_tokens(["<unk>", "<pad>", "<eos>", "<bos>", "<start>", "<en>", "<fr>"])
    tokenizer = TokenizersBackend(
        tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>", bos_token="<bos>",
    )
    template = (
        "<start>{{ messages[0]['content'][1]['target_language'] | replace('fr', '<fr>') | replace('en', '<en>') }}"
        + marker
    )
    CanaryProcessor(ParakeetFeatureExtractor(feature_size=16, hop_length=hop), tokenizer, template).save(path)
    with torch.random.fork_rng():
        torch.manual_seed(216)
        model = CanaryForConditionalGeneration(CanaryConfig(**tiny_config())).eval()
    norm = model.get_decoder().layers[0].cross_attn_layer_norm
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.3, 1.7, 32))
    weights = dict(model.state_dict())
    for native, published in (
        ("model.encoder.layers.0.self_attn.q.weight", "model.encoder.layers.0.self_attn.q_proj.weight"),
        ("model.decoder.layers.0.cross_attn_layer_norm.weight", "model.decoder.layers.0.post_attn_layernorm.weight"),
        ("model.decoder.layers.0.mlp.up.weight", "model.decoder.layers.0.mlp.fc1.weight"),
        ("lm_head.bias", "proj_out.bias"),
    ):
        weights[published] = weights.pop(native)
    model.save(path, state_dict=weights)
    return model


def test_nested_embedded_feature_tokenizer_and_template(tmp_path):
    root = tmp_path / "root"
    nested = root / "nested"
    build_checkpoint(root, hop=160, marker="b")
    expected_model = build_checkpoint(nested, hop=200, french_id=10)
    assert not (nested / "preprocessor_config.json").exists()
    direct = CanaryQModel.loader.load_processor(nested, local_files_only=True)
    selected = CanaryQModel.loader.load_processor(root, subfolder="nested", local_files_only=True)
    wrong = CanaryQModel.loader.load_processor(root, local_files_only=True)
    audio = waveforms()[0]
    correct = direct.apply_transcription_request(audio, target_language="French")
    result = selected.apply_transcription_request(audio, target_language="fr")
    torch.testing.assert_close(dict(result), dict(correct), atol=0, rtol=0)
    assert wrong.apply_transcription_request(audio, target_language="fr").decoder_input_ids.tolist() == [[7, 9, 6]]
    assert result.decoder_input_ids.tolist() == [[7, 10, 5]]
    assert result.input_features.shape != wrong(audio).input_features.shape
    with pytest.raises(ValueError, match="at least one"):
        selected.apply_transcription_request([])
    with pytest.raises(ValueError, match="one Canary language"):
        selected.apply_transcription_request(waveforms(), source_language=["en"])
    with pytest.raises(ValueError, match="does not support language"):
        selected.apply_transcription_request(audio, target_language="xx")

    loaded = GPTQModel.load(root, hub=HubConfig(subfolder="nested"), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    assert loaded.model.get_input_embeddings().weight is loaded.model.get_output_embeddings().weight
    torch.testing.assert_close(loaded.model.lm_head.bias, expected_model.lm_head.bias, atol=0, rtol=0)
    torch.testing.assert_close(loaded.model.get_decoder().position_embedding.position_table,
                               expected_model.get_decoder().position_embedding.position_table, atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(loaded.model(**result).logits, expected_model(**correct).logits)


@torch.no_grad()
def test_dense_native_factory_can_load_released_names(tmp_path):
    expected = build_checkpoint(tmp_path)
    task = NativeForSpeechSeq2Seq.load(tmp_path, dtype=torch.float32).eval()
    bare = NativeModel.load(tmp_path, dtype=torch.float32).eval()
    features = ParakeetFeatureExtractor(feature_size=16)(
        [wave.numpy() for wave in waveforms()], sampling_rate=16000, return_tensors="pt",
    )
    args = {"decoder_input_ids": torch.tensor([[7, 4, 11], [7, 4, 12]]), "use_cache": False}
    torch.testing.assert_close(task(**features, **args).logits, expected(**features, **args).logits)
    torch.testing.assert_close(bare(**features, **args).last_hidden_state,
                               expected.model(**features, **args).last_hidden_state)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_quantized_decoder_round_trip(tmp_path, method):
    source = tmp_path / "source"
    dense = build_checkpoint(source)
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    wrapped = GPTQModel.load(source, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    rows = []
    for waveform, target in zip(waveforms(), ("en", "fr"), strict=True):
        prompt, = wrapped.processor.apply_transcription_request(waveform, target_language=target, tokenize=False)
        rows.append(wrapped.processor(waveform, text=prompt + "ab<eos>", output_labels=True))
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapped.save(output)
    packed = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    for layer in packed.model.get_decoder().layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 10
    assert not any(hasattr(module, "qweight") for module in packed.model.get_encoder().modules())
    assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    orig_norm = dense.get_decoder().layers[0].cross_attn_layer_norm.weight
    packed_norm = packed.model.get_decoder().layers[0].cross_attn_layer_norm.weight
    torch.testing.assert_close(packed_norm, orig_norm.to(packed_norm), atol=0, rtol=0)
    batch = packed.processor.apply_transcription_request(waveforms(), target_language=["en", "fr"])
    with torch.inference_mode():
        assert torch.isfinite(packed.model(**batch).logits).all()
        generation = {"max_new_tokens": 3, "suppress_tokens": [3]}
        cached = packed.generate(**batch, **generation)
        assert cached.shape == (2, 6)
        assert torch.equal(cached, packed.generate(**batch, use_cache=False, **generation))


@pytest.mark.parametrize("prefix", ["", "model."])
@pytest.mark.parametrize("suffix", ["weight", "bias"])
def test_decoder_cross_attn_norm_checkpoint_aliases(prefix, suffix):
    layer = f"{prefix}decoder.layers.0."
    target = f"{layer}cross_attn_layer_norm.{suffix}"
    for alias in ("post_attention_layernorm", "post_attn_layernorm", "cross_attn_layer_norm"):
        assert checkpoint_key(f"{layer}{alias}.{suffix}") == target
