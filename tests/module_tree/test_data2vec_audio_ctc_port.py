# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.data2vec_audio import (
    Data2VecAudioClassificationQModel,
    Data2VecAudioCTCQModel,
    Data2VecAudioEncoderQModel,
    Data2VecAudioFrameQModel,
    Data2VecAudioXVectorQModel,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.data2vec_audio.configuration import Data2VecAudioConfig
from gptqmodel.models.ports.data2vec_audio.modeling import (
    Data2VecAudioForAudioFrameClassification,
    Data2VecAudioForCTC,
    Data2VecAudioForSequenceClassification,
    Data2VecAudioForXVector,
)
from gptqmodel.models.ports.wav2vec2.checkpoint import checkpoint_key
from gptqmodel.models.ports.wav2vec2.processing import Wav2Vec2FeatureExtractor


@pytest.mark.parametrize(("width", "layers", "count", "digest", "definition", "model_class"), [
    (768, 12, 232, "e3bbc7476baa745318fb62a91c7ee14711e98aecf238d6a4f49887a5a737d2e6", Data2VecAudioCTCQModel, Data2VecAudioForCTC),
    (1024, 24, 424, "1ee8a69e32a507e974c8ad44ca5f754b5f15e6be78fadf67c0e7f2165ddc2bf1", Data2VecAudioCTCQModel, Data2VecAudioForCTC),
    (768, 12, 234, "58dd453413675de57e91b658d086cc81151b7f10d09d2f75261928463fd6334d",
     Data2VecAudioClassificationQModel, Data2VecAudioForSequenceClassification),
    # Pretrained base with a six-speaker XVector head.
    (768, 12, 247, "77223f2a85b7545b9bb83839968deacc38ed5cab313f9f1f0e9ec9478028bcec",
     Data2VecAudioXVectorQModel, Data2VecAudioForXVector),
])
def test_released_checkpoint_inventory(width, layers, count, digest, definition, model_class):
    config = Data2VecAudioConfig(
        hidden_size=width, intermediate_size=4 * width, num_attention_heads=width // 64,
        num_hidden_layers=layers, num_labels=6 if model_class is Data2VecAudioForXVector else 10,
        do_stable_layer_norm=width == 1024,
    )
    with torch.device("meta"):
        model = model_class(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest

    plan = ModulePlan.from_tree(definition.module_tree)
    layer = model.data2vec_audio.encoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    specs = [plan.find(name) for name in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 6
    assert definition.awq_fold_declarations(None, layer) == []


def settings(**options):
    return {
        "architectures": ["Data2VecAudioForCTC"], "vocab_size": 8, "hidden_size": 32, "intermediate_size": 48,
        "num_hidden_layers": 2, "num_attention_heads": 4, "conv_dim": (8, 8), "conv_kernel": (5, 3),
        "conv_stride": (2, 2), "num_conv_pos_embeddings": 3, "num_conv_pos_embedding_groups": 4,
        "conv_pos_kernel_size": 7, "layerdrop": 0.0, "attn_implementation": "eager", **options,
    }


def waveforms():
    return [torch.linspace(0, 12, 161).sin(), torch.linspace(0, 7, 101).cos()]


@pytest.mark.parametrize("kernel", (6, 7))
@torch.no_grad()
def test_position_stack_and_ctc_match_reference(kernel):
    transformers = pytest.importorskip("transformers")
    options = settings(conv_pos_kernel_size=kernel, do_stable_layer_norm=True, layer_norm_eps=0.0003)
    reference = transformers.Data2VecAudioForCTC(transformers.Data2VecAudioConfig(**options)).eval()
    model = Data2VecAudioForCTC(Data2VecAudioConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)

    rows = [signal.numpy() for signal in waveforms()]
    inputs = Wav2Vec2FeatureExtractor(return_attention_mask=True)(rows, sampling_rate=16000)
    oracle_inputs = transformers.Wav2Vec2FeatureExtractor(return_attention_mask=True)(
        rows, sampling_rate=16000, padding=True, return_tensors="pt",
    )
    torch.testing.assert_close(dict(inputs), dict(oracle_inputs), check_dtype=False)
    data = torch.linspace(-2, 3, 320).reshape(1, 10, 32)
    positions = model.data2vec_audio.encoder.position_embedding(data)
    oracle_positions = reference.data2vec_audio.encoder.pos_conv_embed(data)
    assert positions.shape == data.shape
    torch.testing.assert_close(positions, oracle_positions)

    labels = torch.tensor([[4, 5, 6], [4, -100, -100]])
    actual = model(**inputs, labels=labels, output_attentions=True, output_hidden_states=True)
    expected = reference(**oracle_inputs, labels=labels, output_attentions=True, output_hidden_states=True)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.attentions, expected.attentions)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.loss, expected.loss)
    lengths = reference._get_feat_extract_output_lengths(oracle_inputs.attention_mask.sum(-1))
    tokens = expected.logits.argmax(-1)
    tokens = tokens.masked_fill(torch.arange(tokens.size(1)) >= lengths[:, None], 0)
    assert torch.equal(model.generate(**inputs), tokens)


@pytest.fixture
def checkpoint(tmp_path):
    vocabulary = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "A": 4, "B": 5, "|": 6, "C": 7}
    (tmp_path / "vocab.json").write_text(json.dumps(vocabulary))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Wav2Vec2CTCTokenizer", "return_attention_mask": False}))
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(181)
        model = Data2VecAudioForCTC(Data2VecAudioConfig(**settings())).eval()
    weights = {
        name.replace(".encoder.position_embedding.", ".encoder.pos_conv_embed."): value
        for name, value in model.state_dict().items()
    }
    model.save(tmp_path, state_dict=weights)
    return model


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_ctc_round_trip(tmp_path, checkpoint, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quant.fallback = None
    model = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert type(model) is Data2VecAudioCTCQModel
    assert model.processor.tokenizer.encode("A B") == [4, 6, 5]
    batch = model.processor(waveforms(), sampling_rate=16000)
    masked_batch = model.processor(waveforms(), sampling_rate=16000, return_attention_mask=True)
    assert "attention_mask" not in batch
    assert masked_batch.attention_mask.sum(-1).tolist() == [161, 101]
    assert masked_batch.input_values[1, -1] == 0
    assert batch.input_values[1, -1] != 0
    rows = [model.processor(signal, sampling_rate=16000) for signal in waveforms()]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output_path = tmp_path / "packed"
    model.save(output_path)
    packed = GPTQModel.load(output_path, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    encoder = packed.model.data2vec_audio.encoder
    assert all(sum(hasattr(module, "qweight") for module in block.modules()) == 6 for block in encoder.layers)
    dense = checkpoint.data2vec_audio.encoder.position_embedding.state_dict()
    for name, parameter in encoder.position_embedding.state_dict().items():
        torch.testing.assert_close(parameter, dense[name].to(parameter))
    batch = packed.processor(waveforms(), sampling_rate=16000)
    output = packed.generate(**batch, return_dict_in_generate=True)
    assert output.sequences.shape == (2, 39)
    assert torch.isfinite(output.logits).all()
    assert len(packed.processor.batch_decode(output.sequences)) == 2


@pytest.fixture
def encoder_checkpoint(tmp_path, checkpoint):
    # A local architecture override keeps the original task-prefixed encoder weights.
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config["architectures"] = ["Data2VecAudioModel"]
    config_path.write_text(json.dumps(config))
    (tmp_path / "vocab.json").unlink()
    (tmp_path / "tokenizer_config.json").unlink()
    return checkpoint.data2vec_audio


@pytest.mark.parametrize("bare", [False, True])
@torch.no_grad()
def test_standalone_encoder_dense(tmp_path, encoder_checkpoint, bare):
    if bare:
        weights = {name.replace("encoder.position_embedding.", "encoder.pos_conv_embed."): weight
                   for name, weight in encoder_checkpoint.state_dict().items()}
        encoder_checkpoint.save(tmp_path, state_dict=weights)
    model = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    assert type(model) is Data2VecAudioEncoderQModel
    torch.testing.assert_close(model.model.state_dict(), encoder_checkpoint.state_dict(), atol=0, rtol=0)
    batch = model.processor(waveforms(), sampling_rate=16000)
    actual = model(**batch)
    expected = encoder_checkpoint(**batch)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.extract_features, expected.extract_features)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@torch.no_grad()
def test_standalone_encoder_round_trip(tmp_path, encoder_checkpoint, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    options = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH}
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert type(model) is Data2VecAudioEncoderQModel
    assert not hasattr(model.model, "lm_head")
    rows = [model.processor(signal, sampling_rate=16000) for signal in waveforms()]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    batch = model.processor(waveforms(), sampling_rate=16000)
    assert batch.attention_mask.sum(-1).tolist() == [161, 101]
    expected = model(**batch)
    output_path = tmp_path / "encoder"
    model.save(output_path)
    packed = GPTQModel.load(output_path, placement=PlacementConfig(device="cpu"), **options)
    assert type(packed) is Data2VecAudioEncoderQModel
    assert all(sum(hasattr(module, "qweight") for module in block.modules()) == 6 for block in packed.model.encoder.layers)
    output = packed(**packed.processor(waveforms(), sampling_rate=16000))
    assert output.last_hidden_state.shape == (2, 39, 32)
    torch.testing.assert_close(output.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
    dense = encoder_checkpoint.to(torch.bfloat16)
    features = dense.feature_projection.layernorm(dense.feature_encoder(batch.input_values.bfloat16()))
    torch.testing.assert_close(output.extract_features, features)
    torch.testing.assert_close(packed.model.encoder.position_embedding.state_dict(), dense.encoder.position_embedding.state_dict())


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@torch.no_grad()
@pytest.mark.parametrize(("task", "wrapper", "shape"), [
    (Data2VecAudioForSequenceClassification, Data2VecAudioClassificationQModel, (2, 3)),
    (Data2VecAudioForAudioFrameClassification, Data2VecAudioFrameQModel, (2, 39, 3)),
    (Data2VecAudioForXVector, Data2VecAudioXVectorQModel, (2, 8)),
])
def test_classifier_round_trip(tmp_path, method, task, wrapper, shape):
    config = Data2VecAudioConfig(**settings(
        architectures=[task.__name__], classifier_proj_size=16,
        tdnn_dim=(12, 16), tdnn_kernel=(3, 3), tdnn_dilation=(1, 2), xvector_output_dim=8,
        num_labels=3, use_weighted_layer_sum=True,
    ))
    classifier = task(config).eval()
    classifier.layer_weights.copy_(torch.tensor([1., 2., 3.]))
    classifier.save(tmp_path)
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(tmp_path)
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"),
                   offload=OffloadConfig(enabled=False), fallback=None)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH}
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert type(model) is wrapper
    rows = [model.processor(signal, sampling_rate=16000) for signal in waveforms()]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    batch = model.processor(waveforms(), sampling_rate=16000)
    output = model(**batch)
    logits = output.logits
    assert logits.shape == shape and torch.isfinite(logits).all()
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=PlacementConfig(device="cpu"), **options)
    assert type(packed) is wrapper
    for layer in packed.model.data2vec_audio.encoder.layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 6
    for name, value in classifier.state_dict().items():
        if not name.startswith("data2vec_audio."):
            torch.testing.assert_close(packed.model.state_dict()[name], value.bfloat16(), atol=0, rtol=0)
    restored = packed(**packed.processor(waveforms(), sampling_rate=16000))
    torch.testing.assert_close(restored.logits, logits, atol=0, rtol=0)
    if task is Data2VecAudioForXVector:
        assert output.embeddings.shape == shape
        torch.testing.assert_close(restored.embeddings, output.embeddings, atol=0, rtol=0)


@torch.no_grad()
def test_weighted_frame_scores_preserve_padded_steps():
    transformers = pytest.importorskip("transformers")
    options = settings(architectures=["Data2VecAudioForAudioFrameClassification"], num_labels=3,
                       use_weighted_layer_sum=True)
    reference = transformers.Data2VecAudioForAudioFrameClassification(transformers.Data2VecAudioConfig(**options)).eval()
    reference.layer_weights.copy_(torch.tensor([2., 1., 3.]))
    model = Data2VecAudioForAudioFrameClassification(Data2VecAudioConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()})
    batch = Wav2Vec2FeatureExtractor(return_attention_mask=True)(waveforms(), sampling_rate=16000)
    torch.testing.assert_close(model(**batch).logits, reference(**batch).logits, atol=1e-5, rtol=1e-4)
