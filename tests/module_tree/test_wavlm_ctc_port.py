# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, GPTQConfig, GPTQModel
from gptqmodel.models.definitions.wavlm import WavLMCTCQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.wav2vec2.processing import Wav2Vec2FeatureExtractor
from gptqmodel.models.ports.wavlm.checkpoint import checkpoint_key
from gptqmodel.models.ports.wavlm.configuration import WavLMConfig
from gptqmodel.models.ports.wavlm.modeling import WavLMForCTC


def test_released_base_ctc_checkpoint_inventory():
    config = WavLMConfig(vocab_size=31, pad_token_id=28)
    with torch.device("meta"):
        model = WavLMForCTC(config)
    # The inventory predates the relative bias rename.
    shapes = {name.replace("relative_attn_bias", "relative_attention_bias"): list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == 250
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "e828d5a7b740d1043e9999687ead7ecf660be87adbc702b80dd50b9d3fcd0800"
    )
    plan = ModulePlan.from_tree(WavLMCTCQModel.module_tree)
    layer = model.wavlm.encoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    specs = [plan.find(name) for name in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 6
    assert WavLMCTCQModel.awq_fold_declarations(None, layer) == []


def settings(**options):
    return {
        "architectures": ["WavLMForCTC"], "vocab_size": 8, "hidden_size": 32, "intermediate_size": 48,
        "num_hidden_layers": 2, "num_attention_heads": 4, "conv_dim": (8, 8), "conv_kernel": (5, 3),
        "conv_stride": (2, 2), "num_conv_pos_embeddings": 8, "num_conv_pos_embedding_groups": 4,
        "num_buckets": 16, "max_bucket_distance": 24, "layerdrop": 0.0, "attn_implementation": "eager", **options,
    }


def waveforms():
    return [torch.linspace(0, 12, 161).sin(), torch.linspace(0, 7, 101).cos()]


@pytest.mark.parametrize("stable", (False, True))
@torch.no_grad()
def test_gated_acoustic_attention_matches_reference(stable):
    transformers = pytest.importorskip("transformers")
    options = settings(do_stable_layer_norm=stable, feat_extract_norm="layer" if stable else "group")
    with torch.random.fork_rng():
        torch.manual_seed(207)
        reference = transformers.WavLMForCTC(transformers.WavLMConfig(**options)).eval()
        first = reference.wavlm.encoder.layers[0].attention
        first.rel_attn_embed.weight.normal_()
        for index, layer in enumerate(reference.wavlm.encoder.layers, 1):
            layer.attention.gru_rel_pos_const.mul_(index + 0.5)
            layer.attention.gru_rel_pos_linear.weight.normal_(std=0.5)
    model = WavLMForCTC(WavLMConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)

    rows = [signal.numpy() for signal in waveforms()]
    inputs = Wav2Vec2FeatureExtractor(return_attention_mask=True)(rows, sampling_rate=16000)
    oracle_inputs = transformers.Wav2Vec2FeatureExtractor(return_attention_mask=True)(
        rows, sampling_rate=16000, padding=True, return_tensors="pt",
    )
    torch.testing.assert_close(dict(inputs), dict(oracle_inputs), check_dtype=False)
    labels = torch.tensor([[4, 5, 6], [4, -100, -100]])
    actual = model(**inputs, labels=labels, output_attentions=True, output_hidden_states=True)
    expected = reference(**oracle_inputs, labels=labels, output_attentions=True, output_hidden_states=True)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.attentions, expected.attentions)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.loss, expected.loss)
    lengths = reference._get_feat_extract_output_lengths(oracle_inputs.attention_mask.sum(-1))
    frame_ids = expected.logits.argmax(-1)
    frame_ids = frame_ids.masked_fill(torch.arange(frame_ids.size(1)) >= lengths[:, None], 0)
    assert torch.equal(model.generate(**inputs), frame_ids)


@pytest.fixture
def checkpoint(tmp_path):
    vocabulary = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "A": 4, "B": 5, "|": 6, "C": 7}
    (tmp_path / "vocab.json").write_text(json.dumps(vocabulary))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Wav2Vec2CTCTokenizer"}))
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(181)
        model = WavLMForCTC(WavLMConfig(**settings())).eval()
        for index, layer in enumerate(model.wavlm.encoder.layers, 1):
            layer.self_attn.relative_position_gate.scale.data.mul_(index + 0.5)
    weights = model.state_dict()
    relative = weights.pop("wavlm.encoder.position_embedding.relative_attn_bias.weight")
    weights["wavlm.encoder.layers.0.attention.rel_attn_embed.weight"] = relative
    for index in range(model.config.layers_hidden):
        prefix = f"wavlm.encoder.layers.{index}."
        gate = prefix + "self_attn.relative_position_gate."
        external = prefix + "attention.gru_rel_pos_"
        weights[external + "const"] = weights.pop(gate + "scale")
        for slot in ("weight", "bias"):
            weights[external + "linear." + slot] = weights.pop(gate + "projection." + slot)
    model.save(tmp_path, state_dict=weights)
    return model


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_ctc_round_trip(tmp_path, checkpoint, method):
    quant = method(bits=4, group_size=16, device="cpu", offload_to_disk=method is GPTQConfig)
    if method is AWQConfig:
        quant.fallback = None
    model = GPTQModel.load(tmp_path, quant=quant, dtype=torch.bfloat16, backend=BACKEND.TORCH)
    assert type(model) is WavLMCTCQModel
    assert model.processor.tokenizer.encode("A B") == [4, 6, 5]
    rows = [model.processor(signal, sampling_rate=16000) for signal in waveforms()]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output_path = tmp_path / "packed"
    model.save(output_path)
    packed = GPTQModel.load(output_path, dtype=torch.bfloat16, device="cpu", backend=BACKEND.TORCH)
    encoder = packed.model.wavlm.encoder
    assert all(sum(hasattr(module, "qweight") for module in block.modules()) == 6 for block in encoder.layers)
    dense = checkpoint.wavlm.encoder.state_dict()
    for name, parameter in encoder.state_dict().items():
        if "relative_position_gate." in name or "relative_attn_bias." in name:
            torch.testing.assert_close(parameter, dense[name].to(parameter))
    batch = packed.processor(waveforms(), sampling_rate=16000)
    output = packed.generate(**batch, return_dict_in_generate=True)
    assert output.sequences.shape == (2, 39)
    assert torch.isfinite(output.logits).all()
    assert len(packed.processor.batch_decode(output.sequences)) == 2
