# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise native decode masks and state through a late, partially shared prompt."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels

from gptqmodel import KVCacheConfig, RadixConfig
from gptqmodel.models.base import BaseQModel
from gptqmodel_torch import BatchConfig


_FIXTURES = Path(__file__).parent / "fixtures" / "ports" / "native_parity"


def _token_heads():
    for path in sorted(_FIXTURES.glob("*.json")):
        spec = json.loads(path.read_text())
        for module, name in spec["model_classes"]:
            if name.endswith(("ForCausalLM", "LMHeadModel", "ForConditionalGeneration")) or name == "NemotronH_Omni_Reasoning_V3":
                yield pytest.param(path.stem, spec, module, name, id=name)


@pytest.mark.parametrize(("family", "spec", "module", "name"), list(_token_heads()))
@pytest.mark.parametrize("batch", [2, 3])
def test_interleaved_native_decoder(family, spec, module, name, batch):
    base = f"gptqmodel.models.ports.native.{family}."
    config_class = getattr(importlib.import_module(base + spec["config_module"]), spec["config_class"])
    config = config_class.from_dict(spec["config"])
    config._attn_implementation = "eager"
    torch.manual_seed(128)
    model = getattr(importlib.import_module(base + module), name)(config).eval()
    dispatch = BaseQModel.continuous_dispatch(
        SimpleNamespace(model=model, forward=model),
        kv=KVCacheConfig(backend="paged", tokens_per_page=2, radix=RadixConfig()),
        batching=None if batch == 2 else BatchConfig(batch=batch),
    )
    assert dispatch.batch == batch
    prompts = {"first": [3, 7, 4, 6], "late": [3, 7, 5], "twin": [3, 7, 4, 6]}
    with torch.no_grad(), eager_torch_ssm_kernels():
        expected = {}
        for ident, tokens in prompts.items():
            row = torch.tensor([tokens])
            generated = []
            for _ in range(2):
                scores = model(input_ids=row, use_cache=False).logits[:, -1]
                next_id = scores.argmax(-1)
                generated.append(next_id.item())
                row = torch.cat((row, next_id[:, None]), dim=1)
            expected[ident] = generated

        dispatch.submit("first", prompts["first"], max_new_tokens=2)
        early_events = dispatch.step() + dispatch.step()
        dispatch.submit("late", prompts["late"], max_new_tokens=2)
        dispatch.submit("twin", prompts["twin"], max_new_tokens=2)
        actual = {key: [] for key in prompts}
        finished = set()
        for step in range(11):
            for ident, token, done in (early_events if step == 0 else dispatch.step()):
                assert ident not in finished
                actual[ident].append(token)
                if done:
                    finished.add(ident)
        assert actual == expected
        assert finished == set(expected)
        if not (dispatch.full_prefill or dispatch.replay_prefix or dispatch._requires_rotary_context):
            stats = dispatch.cache_stats()
            assert stats.hits == 2
            # Only models supporting partial pages can reuse the extra token.
            assert stats.partial_hits in (0, 1) if batch == 2 else stats.partial_hits == 0
            assert stats.reused_tokens == 4 + stats.partial_hits
            if name == "LlamaForCausalLM":
                assert stats.partial_hits == int(batch == 2)
            assert stats.kv_bytes or stats.prefix_state_bytes


@pytest.mark.parametrize("family", [
    "bigbird_pegasus", "blenderbot", "blenderbot-small", "marian", "mbart", "mvp", "pegasus", "plbart", "trocr",
    "bert", "bert-generation", "big_bird", "camembert", "data2vec-text", "electra", "ernie",
    "megatron-bert", "rembert", "roberta-prelayernorm", "roc_bert", "roformer", "xlm-roberta", "xlm-roberta-xl", "xmod",
])
def test_registered_standalone_decoder_dispatch(family):
    from gptqmodel.models.auto import MODEL_MAP

    loader = MODEL_MAP[family].loader
    cmod, cname = loader.config_class.rsplit(".", 1)
    mmod, mname = loader.model_class.rsplit(".", 1)
    config_type = getattr(importlib.import_module(cmod), cname)
    model_type = getattr(importlib.import_module(mmod), mname)
    embeddings = {}
    if family == "rembert":
        embeddings.update(input_embedding_size=16, output_embedding_size=48)
    elif family == "electra":
        embeddings["embedding_size"] = 16
    config = config_type(
        vocab_size=48, hidden_size=32, d_model=32, decoder_layers=2, decoder_attention_heads=4,
        encoder_attention_heads=4, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
        decoder_ffn_dim=64, max_position_embeddings=32, is_decoder=True, is_encoder_decoder=False,
        decoder_start_token_id=2, pad_token_id=1, attn_implementation="eager",
        default_language="en_XX", attention_type="original_full", **embeddings,
    )
    torch.manual_seed(247)
    model = model_type(config).eval()
    owner = SimpleNamespace(model=model, forward=model)
    dispatch = BaseQModel.continuous_dispatch(owner, kv=KVCacheConfig(backend="paged", tokens_per_page=2, radix=RadixConfig()), batching=BatchConfig(batch=2))
    prompts = [[3, 7, 4], [3, 7, 5]]
    generated = [[], []]
    with torch.no_grad():
        for i, prompt in enumerate(prompts):
            dispatch.submit(i, prompt, max_new_tokens=3)
        for _ in range(5):
            for i, token, _ in dispatch.step():
                ids = torch.tensor([prompts[i] + generated[i]])
                assert token == model(input_ids=ids, use_cache=False).logits[0, -1].argmax().item()
                generated[i].append(token)
    assert [len(x) for x in generated] == [3, 3]
