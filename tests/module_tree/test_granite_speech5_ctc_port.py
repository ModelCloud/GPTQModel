# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.granite_speech5 import GraniteSpeech5CTCQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.granite_speech5.checkpoint import normalize_checkpoint
from gptqmodel.models.ports.granite_speech5.configuration import GraniteSpeech5CTCConfig
from gptqmodel.models.ports.granite_speech5.modeling import GraniteSpeech5ForCTC
from gptqmodel.models.ports.granite_speech5.processing import GraniteSpeech5FeatureExtractor, GraniteSpeech5Processor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.weight_loader import safe_open


RELEASE = Path(__file__).resolve().parents[1] / "fixtures/ports/granite_speech5/turboctc_config.json"


def settings(tied=True):
    return {
        "architectures": ["GraniteSpeech5ForCTC"],
        "vocab_size": 16,
        "tie_word_embeddings": tied,
        "encoder_config": {
            "vocab_size": 16,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_mel_bins": 8,
            "max_position_embeddings": 16,
            "context_size": 8,
            "subsample_layers": [0, 2],
            "conv_kernel_size": 3,
        },
    }


def test_turboctc_released_inventory_and_module_plan():
    config = GraniteSpeech5CTCConfig(**json.loads(RELEASE.read_text()))
    with torch.device("meta"):
        model = GraniteSpeech5ForCTC(config)
    entries = {name: list(tensor.shape) for name, tensor in model.state_dict().items()
               if name not in model._tied_weights_keys}
    assert len(entries) == 550
    assert hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest() == (
        "a87c521999e798dd74920d152b8431290267f54af5940d3997285f8d0a899e40"
    )
    assert model._tied_weights_keys["lm_head.weight"] == "encoder.layers.8.self_conditioning.ctc_head.weight"

    plan = ModulePlan.from_tree(GraniteSpeech5CTCQModel.module_tree)
    n_projections = 0
    for layer in model.encoder.layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        specs = [plan.find(name) for name in paths]
        assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
        n_projections += sum(spec.quantize for spec in specs)
        assert GraniteSpeech5CTCQModel.awq_fold_declarations(None, layer) == []
    assert n_projections == 128


@pytest.mark.parametrize("tied", [True, False])
def test_masked_conformer_subsampling_and_self_conditioning_match_reference(tied):
    from transformers import GraniteSpeech5CTCConfig as ReferenceConfig
    from transformers import GraniteSpeech5ForCTC as ReferenceModel

    expected_config = ReferenceConfig(**settings(tied))
    expected_config._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(162)
        reference = ReferenceModel(expected_config).eval()
    config = GraniteSpeech5CTCConfig(**settings(tied), attn_implementation="eager")
    native = GraniteSpeech5ForCTC(config).eval()
    native.load_state_dict(normalize_checkpoint(reference.state_dict(), config.encoder_config), strict=True)
    assert (native.lm_head.weight is native.encoder.layers[2].self_conditioning.ctc_head.weight) == tied

    features = torch.linspace(-1, 1, 2 * 49 * 32).reshape(2, 49, 32).cos()
    mask = torch.arange(49) < torch.tensor([[49], [31]])
    labels = torch.tensor([[2, 3, 6, -100], [3, 6, -100, -100]])
    with torch.no_grad():
        expected = reference(features, attention_mask=mask, labels=labels, output_hidden_states=True)
        actual = native(features, attention_mask=mask, labels=labels, output_hidden_states=True)
        native_ids = native.generate(features, attention_mask=mask)
        expected_ids = reference.generate(features, attention_mask=mask)
    assert [state.shape[1] for state in actual.hidden_states] == [49, 24, 24, 12, 12]
    assert actual.logits.shape == (2, 12, 16)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    assert torch.equal(native_ids, expected_ids)
    assert not native_ids[1, 7:].any()


def test_logmel_and_delta_padding_match_reference():
    pytest.importorskip("torchaudio")
    from transformers import GraniteSpeech5FeatureExtractor as ReferenceExtractor

    options = {"num_mel_bins": 8}
    native = GraniteSpeech5FeatureExtractor(**options)
    expected = ReferenceExtractor(**options)
    audio = [torch.linspace(0, 8, 9_911).sin(), torch.linspace(0, 13, 7_003).cos()]
    args = {"sampling_rate": 16000, "padding": "longest", "pad_to_multiple_of": 160, "return_tensors": "pt"}
    result = native(audio, **args)
    reference = expected(audio, **args)
    torch.testing.assert_close(dict(result), dict(reference), atol=1e-6, rtol=1e-6)


def write_tokenizer(root):
    vocab = {"<unk>": 0, "hello": 1, "world": 2, **{f"token{i}": i for i in range(3, 16)}}
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "ParakeetTokenizer", "pad_token": "<unk>", "unk_token": "<unk>",
    }))


@pytest.fixture
def nested(tmp_path):
    root = tmp_path / "snapshot"
    subfolder = "published/variant"
    target = root / subfolder
    target.mkdir(parents=True)
    from transformers import GraniteSpeech5CTCConfig as ReferenceConfig
    from transformers import GraniteSpeech5ForCTC as ReferenceModel

    with torch.random.fork_rng():
        torch.manual_seed(71)
        model = ReferenceModel(ReferenceConfig(**settings())).eval()
    batchnorm = model.encoder.layers[0].conv.norm
    batchnorm.num_batches_tracked.fill_(2**24 + 1)
    batchnorm.running_var.fill_(1 + 2**-12)
    model.save_pretrained(target, safe_serialization=True)
    write_tokenizer(target)
    (target / "processor_config.json").write_text(json.dumps({
        "processor_class": "GraniteSpeech5Processor",
        "feature_extractor": GraniteSpeech5FeatureExtractor(num_mel_bins=8).to_dict(),
    }))
    return root, subfolder


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_nested_processor_checkpoint_and_packed_ctc(tmp_path, nested, method):
    path, folder = nested
    params = {'backend': BACKEND.TORCH, 'dtypes': DtypeConfig(compute=torch.bfloat16), 'attn': EagerAttn()}
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    wrapper = GPTQModel.load(path, hub=HubConfig(subfolder=folder), quantization=quant, **params)
    if wrapper.checkpoint_source is not None:
        assert wrapper.checkpoint_source.resolve_tensor_source(
            "encoder.layers.2.self_conditioning.ctc_head", "weight",
        )[0] == "encoder.out.weight"
        assert wrapper.checkpoint_source.resolve_tensor_source(
            "encoder.layers.2.self_conditioning.feedback", "weight",
        )[0] == "encoder.out_mid.weight"
    else:
        batchnorm = wrapper.model.encoder.layers[0].conv.batchnorm
        assert batchnorm.num_batches_tracked.dtype == torch.int64
        assert batchnorm.num_batches_tracked.item() == 2**24 + 1
        assert batchnorm.running_var.dtype == torch.float32
        assert (batchnorm.running_var == 1 + 2**-12).all()
    processor = GraniteSpeech5Processor.load(path, subfolder=folder, local_files_only=True)
    audio = [torch.linspace(0, 13, 9_911).sin(), torch.linspace(0, 9, 7_003).cos()]
    torch.testing.assert_close(dict(wrapper.processor(audio, sampling_rate=16000)),
                               dict(processor(audio, sampling_rate=16000)))
    assert wrapper.processor.tokenizer("hello world").input_ids == [1, 2]
    assert wrapper.processor.batch_decode([[0, 1, 1, 0, 1, 2, 0]], skip_special_tokens=True) == [
        "hello hello world",
    ]
    rows = [dict(processor(clip, sampling_rate=16000, padding="max_length", max_length=12_000)) for clip in audio]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed_path = tmp_path / "packed"
    wrapper.save(packed_path)
    packed = GPTQModel.load(packed_path, placement=PlacementConfig(device="cpu"), **params)
    modules = [module for module in packed.model.modules() if isinstance(module, BaseQuantLinear)]
    assert len(modules) == 32
    batchnorm = packed.model.encoder.layers[0].conv.batchnorm
    assert batchnorm.num_batches_tracked.dtype == torch.int64
    assert batchnorm.num_batches_tracked.item() == 2**24 + 1
    assert batchnorm.running_var.dtype == torch.float32
    assert (batchnorm.running_var == 1 + 2**-12).all()
    feedback = packed.model.encoder.layers[2].self_conditioning
    assert packed.model.lm_head.weight is feedback.ctc_head.weight
    assert packed.model.lm_head.bias is feedback.ctc_head.bias
    with safe_open(path / folder / "model.safetensors", framework="pt", device="cpu") as handle:
        torch.testing.assert_close(feedback.feedback.weight,
                                   handle.get_tensor("encoder.out_mid.weight").to(feedback.feedback.weight))
    output = packed.generate(**packed.processor(audio, sampling_rate=16000), return_dict_in_generate=True)
    assert output.sequences.shape == (2, 7)
    assert not output.sequences[1, 5:].any()
    assert torch.isfinite(output.logits).all()
