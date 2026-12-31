# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Validate XLM packing, language conditioning, and the provisional mask position."""

import hashlib
import json
from collections import defaultdict

import pcre
import pytest
import torch

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_llama_local_port import save_tokenizer
from tests.test_standalone_llama import convert_sharded


@pytest.fixture(scope="module", params=[False, True], ids=["tied-learned-awq", "adaptive-sinusoidal-gptq"])
def xlm_checkpoint(request, tmp_path_factory):
    from transformers import XLMConfig, XLMWithLMHeadModel

    adaptive = request.param
    config = XLMConfig(
        vocab_size=64, emb_dim=32, n_layers=2, n_heads=4, n_langs=3, causal=True,
        max_position_embeddings=64, sinusoidal_embeddings=adaptive, asm=adaptive,
        asm_cutoffs=[16, 32] if adaptive else None, asm_div_value=2,
        tie_word_embeddings=not adaptive, gelu_activation=not adaptive,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(711)
        model = XLMWithLMHeadModel(config).half().eval()
        model.transformer.lang_embeddings.weight.uniform_(-0.35, 0.35)
    root = tmp_path_factory.mktemp("xlm-source")
    source = root / "source"
    model.save_pretrained(source, max_shard_size="15KB")
    save_tokenizer(source)
    mode = "convert_gptq_v2" if adaptive else "convert"
    return source, convert_sharded(source, root / "packed", mode)


def _compare(actual, expected):
    torch.testing.assert_close(actual.float(), expected.float(), atol=3e-3, rtol=4e-3)


def _generation_reference(model, prompt, count, *, language, prefix_langs=None):
    tokens = torch.tensor([prompt], device=model.device)
    langs = None if prefix_langs is None else torch.tensor([prefix_langs], device=model.device)
    result = []
    for _ in range(count):
        probe = torch.cat((tokens, tokens.new_full((1, 1), model.config.mask_token_id)), dim=-1)
        probe_langs = torch.full_like(probe, language) if langs is None else torch.cat(
            (langs, langs.new_full((1, 1), language)), dim=-1,
        )
        next_id = model(probe, langs=probe_langs, use_cache=False).logits[:, -1:].argmax(-1)
        tokens = torch.cat((tokens, next_id), dim=-1)
        langs = probe_langs
        result.append(next_id.item())
    return result


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device unavailable",
))])
@torch.inference_mode()
def test_xlm_packed_languages_cache_and_mask_generation(xlm_checkpoint, device):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    source, packed = xlm_checkpoint
    model = load_checkpoint(packed, device=device)
    ref = GPTQModel.load(str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16)).model.eval()
    src, dst = dict(checkpoint_tensors(source)), dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in dst) == 12
    for name in ("transformer.position_embeddings.weight", "transformer.lang_embeddings.weight"):
        assert torch.equal(dst[name], src[name])

    ids = torch.tensor([[3, 5, 7, 2, 9], [2, 9, 5, 7, 11]], device=device)
    langs = torch.tensor([[0, 1, 2, 1, 0], [1, 2, 1, 2, 1]], device=device)
    positions = torch.arange(4, 9, device=device).expand_as(ids)
    type_ids, mask = ids % 5, ids.ne(2)
    kwargs = {"langs": langs, "token_type_ids": type_ids, "attention_mask": mask, "position_ids": positions}
    logits = model(ids, **kwargs).logits
    expect = ref(ids, **kwargs).logits
    _compare(logits, expect)
    changed_language = model(ids, **{**kwargs, "langs": (langs + 1) % 3}).logits
    assert (changed_language - logits).abs().max() > 0.05
    _compare(model(inputs_embeds=model.token_embedding(ids), **kwargs).logits, expect)
    modified = ids.clone()
    modified[:, 3:] = 17
    _compare(model(modified, **kwargs).logits[:, :3], logits[:, :3])
    if model.adaptive:
        torch.testing.assert_close(logits.float().logsumexp(-1), torch.zeros_like(ids, dtype=torch.float32), atol=2e-3, rtol=0)
    else:
        assert model.pred_layer.proj.weight is model.token_embedding.weight

    prefill = model(ids[:, :3], **{key: val[:, :3] for key, val in kwargs.items()}, use_cache=True)
    cached = model(ids, **kwargs, cache=prefill.cache, use_cache=True)
    _compare(cached.logits, expect[:, -2:])
    assert cached.cache.get_seq_length() == ids.size(1)
    prefill = model(ids[:, :3], **{key: val[:, :3] for key, val in kwargs.items()}, use_cache=True)
    appended = model(ids[:, 3:], **{key: val[:, 3:] for key, val in kwargs.items()}, cache=prefill.cache)
    _compare(appended.logits, expect[:, -2:])

    prompt = [3, 5, 7, 9, 11, 13, 15]
    variants = {
        "first": (prompt, 0, None),
        "late": (prompt[:4] + [17, 19], 0, None),
        "foreign": (prompt, 2, [2, 1, 0, 1, 2, 1, 2]),
    }
    expected = {name: _generation_reference(ref, seq, 3, language=lang, prefix_langs=dep)
                for name, (seq, lang, dep) in variants.items()}
    if not model.adaptive:
        assert expected["first"] != expected["foreign"]
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    engine.submit("first", prompt, max_new_tokens=3)
    events = engine.step() + engine.step()
    engine.submit("late", variants["late"][0], max_new_tokens=3)
    foreign_langs = torch.tensor([variants["foreign"][2]], device=device)
    engine.submit("foreign", prompt, max_new_tokens=3, processor_inputs={"lang_id": 2, "langs": foreign_langs})
    foreign_langs.zero_()
    for _ in range(16):
        events.extend(engine.step())
    actual = defaultdict(list)
    for name, token, _ in events:
        actual[name].append(token)
    assert dict(actual) == expected
    assert {name for name, _, finished in events if finished} == set(expected)

    # The first published radix page contains the real prompt's second token.
    first_page = engine._prefix[None, tuple(prompt[:2])]
    prompt_ids = torch.tensor([prompt[:2]], device=device)
    plain = model(prompt_ids, langs=torch.zeros_like(prompt_ids), use_cache=True)
    for i, (key, val) in plain.cache.layers.items():
        _compare(first_page.layers[i, 0], key[0])
        _compare(first_page.layers[i, 1], val[0])
    engine.submit("again", prompt, max_new_tokens=1)
    assert engine.step() == [("again", expected["first"][0], True)]


@pytest.mark.parametrize("vocab,digest", [
    (64699, "2f69e4eece910b8d9b06a411edbadd642c2b76af38a61cb73a4f70f532bd7f4b"),
    (64139, "95271c04d4b4b457f53033883fcf60ebeb9d8ba54e02dec8ae1a3c42d2eaf9e1"),
], ids=["ende", "enfr"])
def test_xlm_release_geometry(vocab, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.xlm import StandaloneXlm

    config = {
        "model_type": "xlm", "architectures": ["XLMWithLMHeadModel"], "causal": True,
        "vocab_size": vocab, "emb_dim": 1024, "n_layers": 6, "n_heads": 8, "n_langs": 2,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = StandaloneXlm(config)
    shapes, packed = _source_shapes(model)
    assert len(shapes) == 103 and len(packed) == 36
    released = {
        "q": "q_lin", "k": "k_lin", "v": "v_lin", "out": "out_lin",
        "up": "lin1", "down": "lin2",
        "self_attn": "attentions",
        "input_layernorm": "layer_norm1", "post_attn_layernorm": "layer_norm2",
    }
    raw_shapes = {}
    for key, shape in shapes.items():
        match = pcre.match(r"^transformer\.layers\.(\d+)\.([a-z_]+)\.(.*)$", key)
        if match is None:
            raw_shapes[key] = shape
            continue
        block = released.get(match.group(2), match.group(2))
        raw_shapes[f"transformer.{block}.{match.group(1)}.{match.group(3)}"] = shape
    raw = json.dumps(raw_shapes, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(raw).hexdigest() == digest
    with pytest.raises(ValueError, match="causal=true"):
        StandaloneXlm(dict(config, causal=False))


@pytest.mark.parametrize(
    "use_lang_emb,n_langs,registers",
    [(False, 2, False), (True, 2, True), (True, 1, False)],
    ids=["disabled", "enabled", "single-language"],
)
def test_xlm_language_embeddings_flag_matches_registration(use_lang_emb, n_langs, registers):
    from gptqmodel_torch.xlm import StandaloneXlm

    config = {
        "model_type": "xlm", "architectures": ["XLMWithLMHeadModel"], "causal": True,
        "vocab_size": 64, "emb_dim": 32, "n_layers": 2, "n_heads": 4, "n_langs": n_langs,
        "use_lang_emb": use_lang_emb,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32},
    }
    model = StandaloneXlm(config)
    # The forward path keys the language-embedding add off this flag, so it must
    # match the registered module exactly.
    assert model.use_lang_emb is registers
    assert hasattr(model.transformer, "lang_embeddings") is registers
