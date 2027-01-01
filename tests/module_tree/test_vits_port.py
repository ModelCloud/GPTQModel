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
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.vits import VitsQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeForTextToWaveform, NativeTokenizer
from gptqmodel.models.ports.vits.checkpoint import checkpoint_key
from gptqmodel.models.ports.vits.configuration import VitsConfig
from gptqmodel.models.ports.vits.modeling import VitsModel
from gptqmodel.weight_loader import safe_open


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "vits" / "mms_tts_eng.json"
_TINY = {
    "vocab_size": 12,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "ffn_dim": 64,
    "flow_size": 16,
    "window_size": 2,
    "spectrogram_bins": 16,
    "prior_encoder_num_wavenet_layers": 2,
    "posterior_encoder_num_wavenet_layers": 2,
    "prior_encoder_num_flows": 2,
    "depth_separable_num_layers": 2,
    "duration_predictor_num_flows": 2,
    "upsample_initial_channel": 16,
    "upsample_rates": [4, 2],
    "upsample_kernel_sizes": [8, 4],
    "resblock_kernel_sizes": [3, 5],
    "resblock_dilation_sizes": [[1, 2], [1, 2]],
    "architectures": ["VitsModel"],
    "attn_implementation": "eager",
}


def test_release_inventory_and_plain_awq_encoder_plan():
    config = VitsConfig.from_dict(json.loads(_RELEASE.read_text()))
    with torch.device("meta"):
        model = VitsModel(config)
    shapes = {name: list(value.shape) for name, value in model.state_dict().items()}
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert len(shapes) == 762
    assert digest == "c24bf148a39ff630dc33f79029847a2e6fbcde2fde8b01cb4361b028bbe4f52f"
    plan = ModulePlan.from_tree(VitsQModel.module_tree)
    for layer in model.text_encoder.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == {
            "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
        }
        assert all(plan.find(name).quantize or "!" in plan.find(name).flags for name in owners)
        assert VitsQModel.awq_fold_declarations(None, layer) == []


@torch.inference_mode()
def test_seeded_synthesis_and_attention_against_reference():
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng():
        torch.manual_seed(34)
        reference = transformers.VitsModel(transformers.VitsConfig(**_TINY)).eval()
        model = VitsModel(VitsConfig(**_TINY)).eval()
    model.load_state_dict({checkpoint_key(key): tensor for key, tensor in reference.state_dict().items()}, strict=True)
    ids = torch.tensor([[0, 1, 0, 2, 0, 3, 0], [0, 5, 0, 4, 0, 0, 0]])
    visible = torch.tensor([[1] * 7, [1] * 5 + [0, 0]])
    args = {"input_ids": ids, "attention_mask": visible, "output_hidden_states": True, "output_attentions": True}
    with torch.random.fork_rng():
        torch.manual_seed(16)
        actual = model(**args, speaking_rate=1.35)
        torch.manual_seed(16)
        expected = reference(**args, speaking_rate=1.35)
    for field in ("waveform", "sequence_lengths", "spectrogram", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[field], expected[field], rtol=3e-5, atol=3e-5)
    with pytest.raises(ValueError, match="nonempty"):
        model(ids[:, :0])
    with pytest.raises(ValueError, match="speaking_rate"):
        model(ids, speaking_rate=0)
    with pytest.raises(ValueError, match="single-speaker"):
        VitsConfig(**_TINY, num_speakers=2)


@pytest.fixture
def nested_checkpoint(tmp_path):
    subfolder = "nested/tts"
    source = tmp_path / subfolder
    source.mkdir(parents=True)
    chars = {"k": 0, "a": 1, "b": 2, "c": 3, "d": 4, " ": 5, "<unk>": 6}
    (source / "vocab.json").write_text(json.dumps(chars), encoding="utf-8")
    (source / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "VitsTokenizer", "pad_token": "k", "unk_token": "<unk>", "add_blank": True,
        "normalize": True, "phonemize": False, "is_uroman": False, "language": "eng",
    }), encoding="utf-8")
    with torch.random.fork_rng():
        torch.manual_seed(231)
        model = VitsModel(VitsConfig(**_TINY)).eval()
    weights = model.state_dict()
    originals = (
        "text_encoder.embed_tokens.weight",
        "text_encoder.encoder.layers.0.attention.emb_rel_v",
        "flow.flows.0.wavenet.in_layers.0.weight_g",
        "posterior_encoder.wavenet.res_skip_layers.0.weight_v",
    )
    for name in originals:
        weights[name] = weights.pop(checkpoint_key(name))
    model.save(source, state_dict=weights)
    return subfolder, model


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_small_packed_waveform_reloads_with_tokenicer(tmp_path, nested_checkpoint, method):
    subfolder, dense = nested_checkpoint
    tokenizer = NativeTokenizer.load(tmp_path, subfolder=subfolder, local_files_only=True)
    native = NativeForTextToWaveform.load(tmp_path, subfolder=subfolder, local_files_only=True, dtype=torch.float32)
    assert isinstance(native, VitsModel)
    assert type(tokenizer).__module__ == "tokenicer.compat.tokenization.legacy_vits"
    tokens = tokenizer("a b", return_tensors="pt")
    torch.testing.assert_close(native.state_dict(), dense.state_dict(), rtol=0, atol=0)
    options = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH, 'attn': EagerAttn()}
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=method is GPTQConfig))
    model = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder=subfolder, offline=True), **options)
    rows = [model.tokenizer(text, return_tensors="pt") for text in ("a b c d", "b a d c", "a c d b")]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    model.save(saved)
    with safe_open(saved / "model.safetensors", framework="pt") as checkpoint:
        assert len([key for key in checkpoint.keys() if key.endswith(".qweight")]) == 8
        wake = "posterior_encoder.wavenet.res_skip_layers.0.parametrizations.weight.original1"
        torch.testing.assert_close(checkpoint.get_tensor(wake), dense.state_dict()[wake].to(torch.bfloat16))
    loaded = GPTQModel.load(saved, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert type(loaded.tokenizer.tokenizer) is type(tokenizer)
    assert torch.equal(loaded.tokenizer("a b", return_tensors="pt")["input_ids"], tokens["input_ids"])
    with torch.inference_mode(), torch.random.fork_rng():
        torch.manual_seed(23)
        before = model(**tokens)
        torch.manual_seed(23)
        after = loaded(**tokens)
    assert torch.isfinite(after.waveform).all()
    for field in ("waveform", "sequence_lengths", "spectrogram"):
        torch.testing.assert_close(after[field], before[field], rtol=0, atol=0)


def test_relative_positions_are_initialized_by_encoder(monkeypatch):
    from gptqmodel.models.ports.vits.modeling import VitsRelativePositions

    construct = VitsRelativePositions.__init__

    def poison(self, window, head_width):
        construct(self, window, head_width)
        with torch.no_grad():
            self.keys.fill_(torch.nan)
            self.values.fill_(torch.nan)

    monkeypatch.setattr(VitsRelativePositions, "__init__", poison)
    model = VitsModel(VitsConfig(**_TINY))
    for layer in model.text_encoder.encoder.layers:
        relative = layer.self_attn.relative
        for table in (relative.keys, relative.values):
            assert torch.isfinite(table).all()
            assert table.std() > 0
