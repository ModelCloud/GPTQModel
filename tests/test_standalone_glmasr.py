# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM-ASR released weight keys and standalone packed audio generation."""

import hashlib
import json
from copy import deepcopy

import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker
from tests.test_standalone_voxtral import _published_key


@pytest.fixture(scope="module")
def packed_glmasr(tmp_path_factory):
    from safetensors.torch import save_file

    from gptqmodel.models.ports.native.glmasr.configuration_glmasr import GlmAsrConfig
    from gptqmodel.models.ports.native.glmasr.modeling_glmasr import GlmAsrForConditionalGeneration

    config = GlmAsrConfig(
        audio_token_id=90, tie_word_embeddings=False,
        audio_config={
            "hidden_size": 16, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "num_mel_bins": 8,
        },
        text_config={
            "vocab_size": 96, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9373)
        oracle = GlmAsrForConditionalGeneration.build(config, attn_implementation="sdpa").eval()
    root = tmp_path_factory.mktemp("glmasr")
    source = root / "source"
    source.mkdir()
    payload = dict(config.to_dict(), auto_map={"AutoModelForCausalLM": "fail.Model"})
    (source / "config.json").write_text(json.dumps(payload))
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
def test_glmasr_audio_prefill_and_dispatch(packed_glmasr, format_, device):
    from gptqmodel_torch import load_checkpoint

    native, paths = packed_glmasr
    model = load_checkpoint(paths[format_], device=device)
    oracle = deepcopy(native).to(device)
    for name, module in model.named_modules():
        if hasattr(module, "qweight"):
            assert name.startswith("model.language_model.layers.")
            probe = torch.eye(module.in_features, device=device, dtype=model.dtype)
            oracle.get_submodule(name).weight.copy_(module(probe).T)
    assert model.lm_head.weight is not model.get_input_embeddings().weight

    ids = torch.tensor([[5, 90, 90, 7, 90, 90, 90, 8, 9]], device=device)
    signal = torch.randn(2, 8, 32, generator=torch.Generator().manual_seed(420)).to(device)
    mask = torch.arange(32, device=device)[None] < torch.tensor([[17], [29]], device=device)
    requests = [
        {"input_features": signal, "input_features_mask": mask},
        {"input_features": signal.flip(0), "input_features_mask": mask},
    ]
    expected = []
    for media in requests:
        reference_features = oracle.get_audio_features(**media).pooler_output
        assert reference_features.shape == (5, 32)
        torch.testing.assert_close(model.get_audio_features(**media), reference_features, atol=2e-6, rtol=3e-5)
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
    with pytest.raises(ValueError, match="input_features_mask"):
        model(ids, input_features=signal)
    with pytest.raises(ValueError, match="audio placeholder tokens"):
        model(ids[:, :-4], **requests[0])


def test_glmasr_nano_released_header():
    from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
    from gptqmodel_torch.checkpoint import _source_shapes, checkpoint_tied_keys
    from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf
    from gptqmodel_torch.llama import decoder_class

    config = {
        "model_type": "glmasr", "architectures": ["GlmAsrForConditionalGeneration"],
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    assert len(shapes) == 745 and len(projections) == 28 * 7
    assert checkpoint_tied_keys(model) == ("model.language_model.token_embedding.weight", "lm_head.weight")

    def published_key(name):
        name = _published_key(name)
        if name.startswith("audio_tower."):
            # The released Whisper-style encoder keeps *_proj and fc1/fc2.
            for modern, released in (
                (".self_attn.q.", ".self_attn.q_proj."),
                (".self_attn.k.", ".self_attn.k_proj."),
                (".self_attn.v.", ".self_attn.v_proj."),
                (".self_attn.out.", ".self_attn.out_proj."),
                (".final_layernorm.", ".final_layer_norm."),
                (".up.", ".fc1."),
                (".down.", ".fc2."),
            ):
                name = name.replace(modern, released)
            return name
        return default_checkpoint_leaf(default_checkpoint_attn_key(name))

    published = {published_key(name): shape for name, shape in shapes.items()}
    digest = hashlib.sha256(json.dumps(published, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "76633acea36e76bfe1dbd9baec00880b49f7f0037da7499c8d84fb86e846ae73"
