# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Voxtral dense audio features, packed text and request-local prefill."""

import hashlib
import json
from copy import deepcopy

import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker


def _published_key(name):
    aliases = (
        ("model.language_model.", "language_model.model."),
        ("lm_head.", "language_model.lm_head."),
        ("model.audio_tower.", "audio_tower."),
        ("model.multi_modal_projector.", "multi_modal_projector."),
    )
    for canonical, published in aliases:
        if name.startswith(canonical):
            return published + name.removeprefix(canonical)
    raise AssertionError(f"Unexpected Voxtral tensor {name}")


@pytest.fixture(scope="module")
def packed_voxtral(tmp_path_factory):
    from safetensors.torch import save_file

    from gptqmodel.models.ports.native.voxtral.configuration_voxtral import VoxtralConfig
    from gptqmodel.models.ports.native.voxtral.modeling_voxtral import VoxtralForConditionalGeneration

    config = VoxtralConfig(
        audio_token_id=24,
        audio_config={
            "model_type": "voxtral_encoder", "hidden_size": 16, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_mel_bins": 8, "max_source_positions": 8,
        },
        text_config={
            "model_type": "llama", "vocab_size": 96, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4267)
        oracle = VoxtralForConditionalGeneration.build(config, attn_implementation="sdpa").half().eval()
    root = tmp_path_factory.mktemp("voxtral")
    source = root / "source"
    source.mkdir()
    cfg = dict(config.to_dict(), auto_map={"AutoModelForCausalLM": "fail.Model"})
    (source / "config.json").write_text(json.dumps(cfg))
    (source / "fail.py").write_text("raise AssertionError('checkpoint Python executed')\n")
    save_file({_published_key(name): value for name, value in oracle.state_dict().items()}, source / "model.safetensors")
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
def test_voxtral_packed_audio_and_interleaved_decode(packed_voxtral, format_, device):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.gptq import GPTQLinear
    from gptqmodel_torch.llama import _AWQLinear

    native, paths = packed_voxtral
    model = load_checkpoint(paths[format_], device=device)
    oracle = deepcopy(native).to(device)
    for name, module in model.named_modules():
        if isinstance(module, (_AWQLinear, GPTQLinear)):
            assert name.startswith("model.language_model.layers.")
            probe = torch.eye(module.in_features, device=device, dtype=model.dtype)
            oracle.get_submodule(name).weight.copy_(module(probe).T)
    assert model.lm_head.weight is not model.get_input_embeddings().weight

    ids = torch.tensor([[5, 24, 24, 9, 14]], device=device)
    signal = torch.randn((1, 8, 16), generator=torch.Generator().manual_seed(77)).to(device, model.dtype)
    features = [signal, -signal]
    expected = []
    for audio in features:
        projected = oracle.get_audio_features(audio).pooler_output
        torch.testing.assert_close(model.get_audio_features(audio), projected, atol=1e-3, rtol=3e-3)
        actual = model(ids, input_features=audio, use_cache=True)
        reference = oracle(ids, input_features=audio, use_cache=False).logits
        torch.testing.assert_close(actual.logits, reference, atol=1e-3, rtol=3e-3)
        step = oracle(ids, input_features=audio, use_cache=True)
        tokens = []
        for _ in range(3):
            token = step.logits[0, -1].argmax().item()
            tokens.append(token)
            step = oracle(ids.new_tensor([[token]]), cache=step.cache, use_cache=True)
        expected.append(tokens)
        appended = model(ids[:, -1:], cache=model(ids[:, :-1], input_features=audio, use_cache=True).cache)
        torch.testing.assert_close(appended.logits, reference[:, -1:], atol=1e-3, rtol=3e-3)

    multi_ids = torch.tensor([[5, 24, 24, 24, 24, 14]], device=device)
    joint = torch.cat(features, dim=0)
    torch.testing.assert_close(model(multi_ids, input_features=joint).logits, oracle(multi_ids, input_features=joint).logits,
                               atol=1e-3, rtol=3e-3)
    with pytest.raises(ValueError, match="audio placeholder tokens"):
        model(multi_ids, input_features=signal)

    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    generated = [[], []]
    encoded = []
    hook = model.model.audio_tower.register_forward_hook(lambda *_args: encoded.append(True))
    try:
        for step in range(10):
            if step in (0, 2):
                request = step // 2
                dispatch.submit(request, ids[0], processor_inputs={"input_features": features[request]}, max_new_tokens=3)
            for name, token, _ in dispatch.step():
                generated[name].append(token)
    finally:
        hook.remove()
    assert generated == expected
    assert len(encoded) == 2
    assert not dispatch._prefix


@pytest.mark.parametrize(("width", "inner", "layers", "count", "digest"), [
    (3072, 8192, 30, 762, "ff7f1716de3a2e07a146277a6b4211fb03632d7b311d64a50ca8b70bb071651b"),
    (5120, 32768, 40, 852, "7464a566af2e611c1d26ee668c4e1d3ef9ced06ac41980f0c9f1f7f2d882b176"),
])
def test_published_voxtral_checkpoint_headers(width, inner, layers, count, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    cfg = {
        "model_type": "voxtral", "architectures": ["VoxtralForConditionalGeneration"],
        "text_config": {"hidden_size": width, "intermediate_size": inner, "num_hidden_layers": layers},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = decoder_class(cfg)(cfg)
    shapes, projections = _source_shapes(model)
    assert len(shapes) == count and len(projections) == layers * 7
    published = {_published_key(key): shape for key, shape in shapes.items()}
    assert hashlib.sha256(json.dumps(published, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
