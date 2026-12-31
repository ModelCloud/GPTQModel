# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch
from tokenicer.compat.tokenization.legacy_lasr import LasrTokenizer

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
from gptqmodel.models.definitions.lasr import LasrCTCQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.lasr.checkpoint import checkpoint_key
from gptqmodel.models.ports.lasr.configuration import LasrCTCConfig
from gptqmodel.models.ports.lasr.modeling import LasrForCTC
from gptqmodel.models.ports.lasr.processing import LasrFeatureExtractor


def options():
    return {
        "vocab_size": 8,
        "encoder_config": {
            "num_hidden_layers": 2, "hidden_size": 32, "num_attention_heads": 4, "intermediate_size": 64,
            "subsampling_conv_channels": 16, "subsampling_conv_kernel_size": 3, "conv_kernel_size": 4,
            "num_mel_bins": 8, "layerdrop": 0.0, "attention_bias": True, "convolution_bias": True,
        },
    }


def waveforms():
    return [torch.linspace(0, 220, 10175).sin().numpy(), torch.linspace(0, 170, 7011).cos().numpy()]


def test_released_checkpoint_inventory():
    with torch.device("meta"):
        model = LasrForCTC(LasrCTCConfig())
    shapes = {key: list(tensor.shape) for key, tensor in model.state_dict().items()}
    assert len(shapes) == 368
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == "65f9982ed0a7893bef5a1eaa9e87e1db6a85453f4ba207dff5a3f1d3953b3556"
    plan = ModulePlan.from_tree(LasrCTCQModel.module_tree)
    block = model.encoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in block.state_dict()}
    specs = [plan.find(owner) for owner in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 8
    assert not plan.find("conv.batchnorm").quantize
    assert LasrCTCQModel.awq_fold_declarations(None, block) == []


@pytest.mark.parametrize(("attention_backend", "training"), [("eager", False), ("sdpa", False), ("eager", True)])
@torch.no_grad()
def test_dense_feature_and_model_parity(attention_backend, training):
    ref = pytest.importorskip("transformers")
    settings = options()
    settings["encoder_config"]["dropout_positions"] = 0.25
    ref_config = ref.LasrCTCConfig(**settings)
    ref_config._attn_implementation = attention_backend
    reference = ref.LasrForCTC(ref_config).train(training)
    config = LasrCTCConfig(**settings)
    config._attn_implementation = attention_backend
    model = LasrForCTC(config).train(training)
    translated = {checkpoint_key(key): tensor for key, tensor in reference.state_dict().items()}
    assert len(translated) == len(reference.state_dict())
    model.load_state_dict(translated, strict=True)
    torch.testing.assert_close(model.encoder.layers[0].self_attn.k.weight, reference.encoder.layers[0].self_attn.k_proj.weight)
    torch.testing.assert_close(model.encoder.layers[0].self_attn.v.weight, reference.encoder.layers[0].self_attn.v_proj.weight)

    features = {"feature_size": 8}
    kwargs = {"sampling_rate": 16000, "padding": True, "return_tensors": "pt", "return_attention_mask": True}
    batch = LasrFeatureExtractor(**features)(waveforms(), **kwargs)
    ref_batch = ref.LasrFeatureExtractor(**features)(waveforms(), **kwargs)
    torch.testing.assert_close(dict(batch), dict(ref_batch), atol=0, rtol=0)

    labels = torch.tensor([[4, 5], [5, -100]])
    report = {"output_attentions": attention_backend == "eager", "output_hidden_states": True}
    layer_masks = []

    def record_mask(_module, _args, kwargs):
        layer_masks.append(kwargs["attention_mask"])

    hook = model.encoder.layers[0].register_forward_pre_hook(record_mask, with_kwargs=True)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(84)
            actual = model(**batch, labels=labels, **report)
            torch.random.default_generator.manual_seed(84)
            expected = reference(**ref_batch, labels=labels, **report)
    finally:
        hook.remove()
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.attentions, expected.attentions)
    (layer_mask,) = layer_masks
    assert layer_mask.shape == (actual.logits.size(0), 1, 1, actual.logits.size(1))
    assert layer_mask.untyped_storage().nbytes() == layer_mask.numel() * layer_mask.element_size()
    if not training:
        assert torch.equal(model.generate(**batch), reference.generate(**ref_batch))
        assert model.generate(**batch)[1, -1] == config.pad_token_id


def make_checkpoint(path, hop_length=160, first_piece="A"):
    path.mkdir(parents=True, exist_ok=True)
    LasrFeatureExtractor(feature_size=8, hop_length=hop_length).save(path)
    vocab = [("<epsilon>", 0.0), ("</s>", 0.0), ("<s>", 0.0), ("<unk>", 0.0),
             ("▁", -1.0), (first_piece, -1.0), ("B", -1.0), ("C", -1.0)]
    LasrTokenizer(vocab=vocab, pad_token="<epsilon>", extra_ids=0).save(path)
    with torch.random.fork_rng():
        torch.manual_seed(510)
        model = LasrForCTC(LasrCTCConfig(**options())).eval()
    model.save(path)
    return model


def test_nested_processor_assets(tmp_path):
    root = tmp_path / "root"
    selected = root / "selected"
    make_checkpoint(root, hop_length=160, first_piece="X")
    make_checkpoint(selected, hop_length=215)

    direct = LasrCTCQModel.loader.load_processor(selected, local_files_only=True)
    nested = LasrCTCQModel.loader.load_processor(root, subfolder="selected", local_files_only=True)
    wrong = LasrCTCQModel.loader.load_processor(root, local_files_only=True)
    waveform = waveforms()[0]
    direct_features = direct(audio=waveform).input_features
    torch.testing.assert_close(nested(audio=waveform).input_features, direct_features, atol=0, rtol=0)
    assert wrong(audio=waveform).input_features.shape != direct_features.shape
    assert nested.tokenizer.encode("A B") == direct.tokenizer.encode("A B")
    assert wrong.tokenizer.encode("A B") != direct.tokenizer.encode("A B")


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_quantized_ctc_save_and_reload(tmp_path, method):
    checkpoint = tmp_path / "source"
    baseline = make_checkpoint(checkpoint)
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    wrapper = GPTQModel.load(checkpoint, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert isinstance(wrapper, LasrCTCQModel)
    rows = [wrapper.processor(audio=waveform, sampling_rate=16000) for waveform in waveforms()]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapper.save(output)
    packed = GPTQModel.load(output, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    for block, expected in zip(packed.model.encoder.layers, baseline.encoder.layers, strict=True):
        assert sum(hasattr(module, "qweight") for module in block.modules()) == 8
        actual_statistics = block.conv.batchnorm.running_var
        torch.testing.assert_close(actual_statistics, expected.conv.batchnorm.running_var.to(actual_statistics), atol=0, rtol=0)
    torch.testing.assert_close(packed.model.lm_head.weight, baseline.lm_head.weight.bfloat16(), atol=0, rtol=0)
    inputs = packed.processor(audio=waveforms(), sampling_rate=16000)
    predictions = packed.generate(**inputs, return_dict_in_generate=True)
    assert torch.isfinite(predictions.logits).all()
    assert predictions.sequences[1, -1] == 0
    assert len(packed.processor.batch_decode(predictions.sequences)) == 2
