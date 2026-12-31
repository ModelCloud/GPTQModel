# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OmniASR standalone waveform preprocessing, packed parity and release inventory."""

import hashlib
import json
from copy import deepcopy

import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module")
def packed_omniasr(tmp_path_factory):
    from safetensors.torch import save_file

    from gptqmodel.models.ports.omniasr import OmniASRConfig, OmniASRForConditionalGeneration

    config = OmniASRConfig(
        audio_token_id=90,
        audio_config={
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_conv_pos_embeddings": 4, "num_conv_pos_embedding_groups": 4, "conv_dim": [8, 12],
            "conv_kernel": [5, 3], "conv_stride": [2, 2],
        },
        text_config={
            "model_type": "llama", "vocab_size": 96, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(772)
        oracle = OmniASRForConditionalGeneration.build(config, attn_implementation="sdpa").eval()
    root = tmp_path_factory.mktemp("standalone-omniasr")
    source = root / "source"
    source.mkdir()
    payload = dict(config.to_dict(), auto_map={"AutoModelForCausalLM": "fail.Model"})
    (source / "config.json").write_text(json.dumps(payload))
    (source / "fail.py").write_text("raise AssertionError('checkpoint Python executed')\n")
    save_file(oracle.state_dict(), source / "model.safetensors")
    processor = {
        "conv_kernel": [5, 3], "conv_stride": [2, 2],
        "feature_extractor": {"feature_extractor_type": "OmniASRFeatureExtractor"},
    }
    (source / "processor_config.json").write_text(json.dumps(processor))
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
def test_omniasr_waveform_packed_dispatch(packed_omniasr, format_, device):
    from gptqmodel.models.ports.omniasr.processing import OmniASRFeatureExtractor
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.omniasr import OmniAsrWaveformProcessor

    native, paths = packed_omniasr
    model = load_checkpoint(paths[format_], device=device)
    oracle = deepcopy(native).to(device)
    for name, layer in model.named_modules():
        if hasattr(layer, "qweight"):
            assert name.startswith("model.language_model.layers.")
            weights = layer(torch.eye(layer.in_features, device=device, dtype=model.dtype)).T
            oracle.get_submodule(name).weight.copy_(weights)
    assert model.lm_head.weight is not model.get_input_embeddings().weight

    prepare = OmniAsrWaveformProcessor.load(src=paths[format_])
    reference_prepare = OmniASRFeatureExtractor()
    g = torch.Generator().manual_seed(383)
    waveforms = [torch.randn(n, generator=g) for n in (19, 31)]
    values = [prepare([direction * waveform.to(device) for waveform in waveforms], sampling_rate=16000)
              for direction in (1, -1)]
    reference_values = reference_prepare(waveforms, sampling_rate=16000)
    torch.testing.assert_close(values[0]["input_values"].cpu(), reference_values["input_values"], atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(values[0]["padding_mask"].cpu(), reference_values["padding_mask"], atol=0, rtol=0)
    assert prepare.audio_token_counts(values[0]["padding_mask"]).tolist() == [3, 6]

    ids = torch.tensor([[7, 90, 90, 90, 8, *([90] * 6), 9, 10]], device=device)
    expected = []
    for media in values:
        features = oracle.get_audio_features(**media).pooler_output
        assert features.shape == (9, 32)
        torch.testing.assert_close(model.get_audio_features(**media), features, atol=2e-6, rtol=3e-5)
        whole = oracle(ids, **media, use_cache=True)
        prefix = model(ids[:, :-2], **media, use_cache=True)
        suffix = model(ids[:, -2:], cache=prefix.cache, use_cache=True)
        torch.testing.assert_close(model(ids, **media).logits, whole.logits, atol=2e-6, rtol=3e-5)
        torch.testing.assert_close(suffix.logits, whole.logits[:, -2:], atol=2e-6, rtol=3e-5)
        tokens = []
        for _ in range(3):
            token = whole.logits[0, -1].argmax().item()
            tokens.append(token)
            whole = oracle(ids.new_tensor([[token]]), cache=whole.cache, use_cache=True)
        expected.append(tokens)

    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    observed = [[], []]
    encodes = []
    hook = model.model.audio_tower.register_forward_hook(lambda *_: encodes.append(True))
    try:
        for step in range(12):
            if step in (0, 1):
                dispatcher.submit(step, ids[0], processor_inputs=values[step], max_new_tokens=3)
            for request, token, _ in dispatcher.step():
                observed[request].append(token)
    finally:
        hook.remove()
    assert observed == expected and encodes == [True, True]
    assert not dispatcher._prefix
    with pytest.raises(ValueError, match="padding_mask"):
        model(ids, input_values=values[0]["input_values"], padding_mask=values[0]["padding_mask"][:, 1:])


def test_omniasr_llm_released_header():
    from gptqmodel_torch.checkpoint import _source_shapes, checkpoint_tied_keys
    from gptqmodel_torch.llama import decoder_class

    config = {
        "model_type": "omniasr", "architectures": ["OmniASRForConditionalGeneration"],
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    assert checkpoint_tied_keys(model) is None
    shapes, projections = _source_shapes(model)
    assert len(projections) == 12 * 7 and len(shapes) == 533
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "3ecbc9fc28b12525599f9004b918e5829db03d5fb950259f1b0129d156f2104f"
