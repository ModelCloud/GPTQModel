# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MOSS released checkpoint keys, waveform masks and packed transcription decoding."""

import hashlib
import json
from copy import deepcopy

import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker


def _published_key(name):
    from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
    from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf

    name = default_checkpoint_leaf(default_checkpoint_attn_key(name))
    if name.startswith("model.audio_tower."):
        name = (name.replace(".o_proj.", ".out_proj.").replace(".final_layernorm.", ".final_layer_norm.")
                .replace(".up_proj.", ".fc1.").replace(".down_proj.", ".fc2."))
    aliases = (
        ("model.audio_tower.", "model.whisper_encoder."),
        ("model.multi_modal_projector.linear_1.", "model.vq_adaptor.layers.0."),
        ("model.multi_modal_projector.linear_2.", "model.vq_adaptor.layers.2."),
        ("model.multi_modal_projector.norm.", "model.vq_adaptor.layers.3."),
    )
    for original, published in aliases:
        if name.startswith(original):
            return published + name.removeprefix(original)
    return name


@pytest.fixture(scope="module")
def packed_moss(tmp_path_factory):
    from safetensors.torch import save_file

    from gptqmodel.models.ports.moss_transcribe_diarize import (
        MossTranscribeDiarizeConfig,
        MossTranscribeDiarizeForConditionalGeneration,
    )

    config = MossTranscribeDiarizeConfig(
        audio_token_id=90,
        audio_config={
            "d_model": 16, "encoder_ffn_dim": 32, "encoder_attention_heads": 4, "encoder_layers": 2,
            "max_source_positions": 7, "num_mel_bins": 8,
        },
        text_config={
            "vocab_size": 96, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(717)
        oracle = MossTranscribeDiarizeForConditionalGeneration.build(config, attn_implementation="sdpa").eval()
    root = tmp_path_factory.mktemp("moss-transcribe-diarize")
    source = root / "source"
    source.mkdir()
    payload = dict(config.to_dict(), auto_map={"AutoModelForCausalLM": "fail.Model"})
    (source / "config.json").write_text(json.dumps(payload))
    (source / "fail.py").write_text("raise AssertionError('checkpoint Python executed')\n")
    weights = {_published_key(name): tensor for name, tensor in oracle.state_dict().items() if name != "lm_head.weight"}
    save_file(weights, source / "model.safetensors")
    paths = {}
    for mode in ("convert", "convert_gptq_v2"):
        paths[mode] = root / mode
        _worker(mode, source, "cpu", paths[mode])
    return oracle, paths


@pytest.mark.parametrize("format_", ["convert", "convert_gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@torch.inference_mode()
def test_packed_moss_ceil_groups_and_interleaved_decode(packed_moss, format_, device):
    from gptqmodel_torch import load_checkpoint

    native, paths = packed_moss
    model = load_checkpoint(paths[format_], device=device)
    oracle = deepcopy(native).to(device)
    for name, module in model.named_modules():
        if hasattr(module, "qweight"):
            assert name.startswith("model.language_model.layers.")
            probe = torch.eye(module.in_features, device=device, dtype=model.dtype)
            oracle.get_submodule(name).weight.copy_(module(probe).T)
    assert model.lm_head.weight is model.get_input_embeddings().weight
    ids = torch.tensor([[5, 90, 7, 90, 90, 8, 9]], device=device)
    signal = torch.randn(2, 8, 14, generator=torch.Generator().manual_seed(628)).to(device)
    frame_mask = torch.arange(14, device=device)[None] < torch.tensor([[1], [14]], device=device)
    padding_mask = torch.arange(2200, device=device)[None] < torch.tensor([[127], [2200]], device=device)
    requests = [
        {"input_features": signal, "input_features_mask": frame_mask, "padding_mask": padding_mask},
        {"input_features": -signal, "input_features_mask": frame_mask, "padding_mask": padding_mask},
    ]
    expected = []
    for media in requests:
        projected = oracle.get_audio_features(**media).pooler_output
        assert projected.shape == (3, 32)
        torch.testing.assert_close(model.get_audio_features(**media), projected, atol=2e-6, rtol=3e-5)
        full = oracle(ids, **media, use_cache=True)
        prefix = model(ids[:, :-2], **media, use_cache=True)
        suffix = model(ids[:, -2:], cache=prefix.cache, use_cache=True)
        torch.testing.assert_close(model(ids, **media).logits, full.logits, atol=2e-6, rtol=3e-5)
        torch.testing.assert_close(suffix.logits, full.logits[:, -2:], atol=2e-6, rtol=3e-5)
        tokens = []
        for _ in range(3):
            token = full.logits[0, -1].argmax().item()
            tokens.append(token)
            full = oracle(ids.new_tensor([[token]]), cache=full.cache, use_cache=True)
        expected.append(tokens)

    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    generated = [[], []]
    encodes = []
    hook = model.model.audio_tower.register_forward_hook(lambda *_: encodes.append(True))
    try:
        for step in range(12):
            if step in (0, 1):
                dispatcher.submit(step, ids[0], processor_inputs=requests[step], max_new_tokens=3)
            for request, token, _ in dispatcher.step():
                generated[request].append(token)
    finally:
        hook.remove()
    assert generated == expected and encodes == [True, True]
    assert not dispatcher._prefix


def test_moss_waveform_chunk_and_padding_masks(tmp_path):
    from gptqmodel.models.ports.moss_transcribe_diarize.processing import MossTranscribeDiarizeFeatureExtractor
    from gptqmodel_torch.moss_transcribe_diarize import MossTranscribeDiarizeWaveformProcessor

    metadata = {
        "feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 80, "chunk_length": 30,
        "sampling_rate": 16000, "hop_length": 160, "n_fft": 400, "n_samples": 480000, "nb_max_frames": 3000,
    }
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(metadata))
    prepare = MossTranscribeDiarizeWaveformProcessor.load(src=tmp_path)
    reference = MossTranscribeDiarizeFeatureExtractor(**metadata)
    waveforms = [0.17 * (torch.arange(n) * (frequency * 2 * torch.pi / 16000)).sin()
                 for n, frequency in ((1601, 410), (480137, 631))]
    actual = prepare(waveforms, sampling_rate=16000)
    expected = reference(waveforms, sampling_rate=16000, return_tensors="pt")
    assert actual["input_features_mask"].sum(1).tolist() == [11, 3000, 1]
    assert actual["padding_mask"].sum(1).tolist() == [1601, 480137]
    for key in ("input_features_mask", "padding_mask"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    torch.testing.assert_close(actual["input_features"], expected["input_features"], rtol=2e-5, atol=2e-5)


def test_moss_transcribe_diarize_released_header():
    from gptqmodel_torch.checkpoint import _source_shapes, checkpoint_tied_keys
    from gptqmodel_torch.llama import decoder_class

    config = {
        "model_type": "moss_transcribe_diarize", "architectures": ["MossTranscribeDiarizeForConditionalGeneration"],
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    assert checkpoint_tied_keys(model) == ("model.language_model.token_embedding.weight", "lm_head.weight")
    assert len(projections) == 28 * 7
    published = {_published_key(name): shape for name, shape in shapes.items() if name != "lm_head.weight"}
    assert len(published) == 683
    digest = hashlib.sha256(json.dumps(published, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "fba1c3fcb88285744d45da772fda3e565ed18f8a1044c2fe91190eaf15dd18e8"
