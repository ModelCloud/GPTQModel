# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released-layout ChatGLM quantization and cache parity."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


_PROMPTS = ((1, 7, 4, 6, 9), (1, 7, 4, 6, 8, 11, 19), (5, 18, 34, 1))
_NEW_TOKENS = 4


@pytest.mark.parametrize(("ratio", "checkpoint_format", "wide"), [
    (None, "gptq_v2", False), (500, "gemm", False), (None, "gemm", True),
])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))])
def test_chatglm_packed_checkpoint_and_dispatch(tmp_path, ratio, checkpoint_format, wide, device):
    from safetensors.torch import load_file

    from gptqmodel import SaveConfig, ShardConfig
    from tests.test_chatglm_local_port import _model, _poison

    source = tmp_path / "source"
    original = _model(rope_ratio=ratio, fp32_residual_connection=wide, attn_implementation="sdpa").half().eval()
    original.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="16KB")))
    marker = _poison(source)
    for mode in ("standalone", "reference"):
        subprocess.run([sys.executable, "-m", __name__, mode, str(tmp_path), checkpoint_format, device], check=True, timeout=180)
    assert not marker.exists()
    actual, expected = (load_file(tmp_path / f"{mode}.safetensors") for mode in ("standalone", "reference"))
    torch.testing.assert_close(actual.pop("tokens"), expected.pop("tokens"), atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.005)


@pytest.mark.parametrize(("ratio", "layers", "vocab", "eps", "digest"), [
    (None, 28, 65024, 1e-5, "19add159bd550c652b977b0eb1b175e1b42ee7fccd768eacb24dada3686de299"),
    (500, 40, 151552, 1.5625e-7, "276fadb97f415b83ebdbee7831084699166cf5dfa5c1d4eaa1214a2e85477006"),
])
def test_chatglm_released_checkpoint_inventory(ratio, layers, vocab, eps, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    config = {
        "model_type": "chatglm", "architectures": ["ChatGLMModel"], "num_layers": layers,
        "padded_vocab_size": vocab, "layernorm_epsilon": eps, "rope_ratio": ratio,
        "multi_query_attention": True, "multi_query_group_num": 2, "add_qkv_bias": True,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, packed = _source_shapes(model)
    assert len(packed) == 4 * layers
    shapes.update(dict.fromkeys(model.auxiliary_tensor_keys, (32,)))
    # The pinned inventory predates the post-attention layer norm rename.
    shapes = {k.replace(".post_attn_layernorm.", ".post_attention_layernorm."): v for k, v in shapes.items()}
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
    with pytest.raises(ValueError, match="two-axis"):
        decoder_class(config)({**config, "position_encoding_2d": True, "inner_hidden_size": 16384})


def _serial_tokens(model, device):
    rows = []
    for prompt in _PROMPTS:
        result = model(torch.tensor([prompt], device=device), use_cache=True)
        tokens = []
        for _ in range(_NEW_TOKENS):
            token = result.logits[:, -1:].argmax(dim=-1)
            tokens.append(int(token.item()))
            result = model(token, cache=result.cache, use_cache=True)
        rows.append(tokens)
    return torch.tensor(rows)


@torch.inference_mode()
def _worker(mode, root, checkpoint_format, device):
    from safetensors.torch import save_file

    source, packed = root / "source", root / "packed"
    torch.set_num_threads(1)
    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint
        from gptqmodel_torch.checkpoint import quantize_checkpoint

        quantize_checkpoint(source, packed, group_size=16, checkpoint_format=checkpoint_format)
        model = load_checkpoint(packed, device=device)
        assert model.dtype == torch.float16
        state = model.state_dict()
        assert "transformer.encoder.layers.0.self_attn.fused_qkv.qweight" in state
        assert "transformer.encoder.layers.0.mlp.fused_gate_up.qweight" in state
    else:
        from gptqmodel.models.ports.chatglm.configuration_chatglm import ChatGLMConfig
        from gptqmodel.models.ports.chatglm.modeling_chatglm import ChatGLMForConditionalGeneration
        from tests.test_standalone_qwen2_vl import _glm_unpacked_state

        config = ChatGLMConfig.from_dict(json.loads((source / "config.json").read_text()))
        model = ChatGLMForConditionalGeneration.build(config, attn_implementation="sdpa").to(device, torch.float16).eval()
        from gptqmodel.models.definitions.chatglm import ChatGLMQModel

        state = {
            ChatGLMQModel.checkpoint_key_for_load(name): value
            for name, value in _glm_unpacked_state(packed, device).items()
        }
        model.load_state_dict(state, strict=True)

    ids = torch.tensor([[0, 0, 5, 8, 9], [11, 16, 18, 20, 22]], device=device)
    mask = ids.ne(0)
    positions = torch.arange(7, dtype=torch.long, device=device)[None] + 11
    result = model(ids, position_ids=positions[:, :5], attention_mask=mask, use_cache=True)
    suffix = torch.tensor([[15, 36], [12, 30]], device=device)
    extended_mask = torch.nn.functional.pad(mask, (0, 2), value=True)
    tail = model(suffix, position_ids=positions[:, 5:], attention_mask=extended_mask, cache=result.cache, use_cache=True)
    whole = model(torch.cat((ids, suffix), dim=-1), position_ids=positions, attention_mask=extended_mask, use_cache=False)
    torch.testing.assert_close(tail.logits, whole.logits[:, -2:], atol=0.002, rtol=0.005)
    assert tail.cache.get_seq_length() == 7
    tokens = _serial_tokens(model, device)

    if mode == "standalone":
        assert all(key.shape == value.shape == (2, 2, 7, 8) for key, value in tail.cache.layers.values())
        engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=3, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        events = {i: [] for i in range(len(_PROMPTS))}
        for i, prompt in enumerate(_PROMPTS):
            engine.submit(i, prompt, max_new_tokens=_NEW_TOKENS)
            for request, token, _ in engine.step():
                events[request].append(token)
        for _ in range(sum(len(prompt) + _NEW_TOKENS for prompt in _PROMPTS)):
            if all(len(row) == _NEW_TOKENS for row in events.values()):
                break
            for request, token, _ in engine.step():
                events[request].append(token)
        assert all(len(row) == _NEW_TOKENS for row in events.values())
        torch.testing.assert_close(torch.tensor(list(events.values())), tokens, atol=0, rtol=0)
        with pytest.raises(ValueError, match="seq_length"):
            model(torch.ones((2, 26), dtype=torch.long, device=device), cache=tail.cache, use_cache=True)
        assert tail.cache.get_seq_length() == 7

    save_file(
        {"prefill": result.logits.float().cpu().contiguous(), "cached": tail.logits.float().cpu().contiguous(), "tokens": tokens},
        root / f"{mode}.safetensors",
    )


if __name__ == "__main__":
    _worker(sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4])
