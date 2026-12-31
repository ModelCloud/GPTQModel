# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed XLNet streams, released tensor geometry, and request-local state."""

import hashlib
import json
from collections import defaultdict

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_llama_local_port import save_tokenizer
from tests.test_standalone_llama import convert_sharded


@pytest.fixture(scope="module", params=["unbounded", "bounded", "same-length"])
def xlnet_checkpoints(request, tmp_path_factory):
    from gptqmodel.models.ports.xlnet_decoder import XLNetConfig, XLNetLMHeadModel

    variant = request.param
    config = XLNetConfig(
        vocab_size=64, d_model=32, d_inner=64, n_head=4, n_layer=2, attn_type="uni",
        mem_len=None if variant == "unbounded" else 5, reuse_len=2 if variant == "same-length" else None,
        same_length=variant == "same-length", clamp_len=4, tie_word_embeddings=variant != "same-length",
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(166)
        model = XLNetLMHeadModel(config).half().eval()
        for layer in model.transformer.layer:
            for name in ("r_r_bias", "r_s_bias", "r_w_bias", "seg_embed"):
                getattr(layer.rel_attn, name).uniform_(-0.25, 0.25)
    root = tmp_path_factory.mktemp("xlnet-source")
    source = root / "source"
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="16KB")))
    save_tokenizer(source)
    mode = "convert_gptq_v2" if variant == "bounded" else "convert"
    return source, convert_sharded(source, root / "packed", mode), variant


def _close(actual, expected):
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-3, rtol=5e-3)


def _generate(reference, prompt, count):
    ids = torch.tensor([prompt], device=reference.device)
    mems, tokens = None, []
    for _ in range(count):
        output = reference(**reference.prepare_inputs_for_generation(ids, mems=mems, use_mems=True))
        mems = output.mems
        token = output.logits[:, -1:].argmax(-1)
        tokens.append(token.item())
        ids = torch.cat((ids, token), dim=-1)
    return tokens


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device unavailable",
))])
@torch.inference_mode()
def test_xlnet_packed_two_streams_and_dispatch(xlnet_checkpoints, device):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    source, packed, variant = xlnet_checkpoints
    model = load_checkpoint(packed, device=device)
    reference = GPTQModel.load(str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16)).model.eval()
    original, result = dict(checkpoint_tensors(source)), dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in result) == 4
    for name in original:
        if ".rel_attn." in name:
            assert torch.equal(original[name], result[name])
    assert (model.lm_loss.weight is model.token_embedding.weight) == (variant != "same-length")

    ids = torch.tensor([[1, 5, 9, 7], [5, 4, 3, 9]], device=device)
    segments = torch.tensor([[0, 1, 1, 0], [0, 1, 0, 0]], device=device)
    padding = ids.ne(5)
    perm = torch.zeros((2, 4, 4), dtype=torch.bool, device=device)
    perm[:, 3, 2] = True
    mapping = torch.eye(4, device=device)[[1, 3]].expand(2, -1, -1)
    inputs = {"token_type_ids": segments, "attention_mask": padding, "perm_mask": perm, "target_mapping": mapping}
    expected = reference(ids, **inputs, use_mems=True)
    actual = model(ids, **inputs, use_mems=True)
    _close(actual.logits, expected.logits)
    for state, oracle in zip(actual.mems, expected.mems, strict=True):
        _close(state, oracle)
        if variant == "same-length":
            assert state.size(0) == 2
            assert state.untyped_storage().nbytes() == state.numel() * state.element_size()
    # Reuse the retained hidden states with a different segment and its own padding mask.
    new_ids = ids[:, :3] + 3
    next_inputs = {"token_type_ids": segments[:, :3], "input_mask": ~padding[:, :3]}
    continued = model(new_ids, mems=actual.mems, **next_inputs, use_mems=True)
    oracle = reference(new_ids, mems=expected.mems, **next_inputs, use_mems=True)
    _close(continued.logits, oracle.logits)
    for state, reference_state in zip(continued.mems, oracle.mems, strict=True):
        _close(state, reference_state)

    prompts = {"left": [3, 8, 11, 19, 23, 10, 4], "right": [3, 8, 11, 19, 12, 9]}
    expected_tokens = {name: _generate(reference, prompt, 4) for name, prompt in prompts.items()}
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    engine.submit("left", prompts["left"], max_new_tokens=4)
    events = engine.step() + engine.step()
    engine.submit("right", prompts["right"], max_new_tokens=4)
    for _ in range(13):
        events.extend(engine.step())
    actual_tokens = defaultdict(list)
    for request, token, _ in events:
        actual_tokens[request].append(token)
    assert dict(actual_tokens) == expected_tokens

    if variant == "unbounded":
        # Prefix pages contain projected content tokens, including the last slot of each completed page.
        first = engine._prefix[None, tuple(prompts["left"][:2])]
        row = torch.tensor([prompts["left"][:2]], device=device)
        state = reference(row, use_mems=True).mems
        for lane, (layer, memory) in enumerate(zip(reference.transformer.layer, state, strict=True)):
            for slot, weight in enumerate((layer.rel_attn.k, layer.rel_attn.v)):
                projected = torch.einsum("qbd,dhc->bhqc", memory, weight)[0]
                _close(first.layers[lane, slot], projected)
        engine.submit("warm", prompts["left"], max_new_tokens=1)
        assert engine.step() == [("warm", expected_tokens["left"][0], True)]
    else:
        assert engine.full_prefill and not engine._prefix


@pytest.mark.parametrize("width,layers,heads,digest", [
    (768, 12, 12, "e099c69c9a40205338d10d7e5b70f85af836705421689724e607fb27f350d163"),
    (1024, 24, 16, "9f76107672925a407a403ede70aee64eba8c141b9b76046d213bde9bc7ea386c"),
], ids=["base", "large"])
def test_xlnet_pinned_release_geometry(width, layers, heads, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.xlnet import StandaloneXLNet

    config = {
        "model_type": "xlnet", "architectures": ["XLNetLMHeadModel"], "attn_type": "uni",
        "d_model": width, "n_layer": layers, "n_head": heads, "d_inner": width * 4, "d_head": 64,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = StandaloneXLNet(config)
    shapes, projections = _source_shapes(model)
    assert (len(shapes), len(projections)) == (17 * layers + 4, 2 * layers)
    raw = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(raw).hexdigest() == digest
    with pytest.raises(ValueError, match="attn_type='uni'"):
        StandaloneXLNet(dict(config, attn_type="bi"))
