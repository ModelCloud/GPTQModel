# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""An explicit placement must keep a tied head with its embedding (#6513).

``ModelLoader.from_quantized`` binds an explicit ``Placement`` on the meta
shell before the checkpoint load. The shell is tied only after that load, so
``Placement.bind`` found no tied group and kept a rule that put ``lm_head`` on
another device than ``model.embed_tokens``. Re-tying then left the shared
tensor on the head's device behind the embedding's placement, and the first
forward raised a device-mismatch ``RuntimeError`` from ``index_select``.

The unit tests bind an untied meta shell with and without the declared pairs.
The GPU test loads a real tied GPTQ checkpoint with the placement from
``docs/weight-loader.md`` and compares it with a single-device load.
"""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from gptqmodel.utils.tied_weights import resolve_tied_weights_keys
from gptqmodel.weight_loader import Placement, Target


_TIED_CHECKPOINT = "ModelCloud/Llama-3.2-1B-gptqmodel-ci-4bit"
_SPLIT_RULES = {
    "": "cuda:0",
    "model.layers.[1:]": "cuda:1",
    "model.norm": "cuda:1",
    "lm_head": "cuda:1",
}


def _untied_meta_shell() -> LlamaForCausalLM:
    """A tied-config Llama built on meta whose head is not shared yet."""

    config = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    with torch.device("meta"):
        model = LlamaForCausalLM(config)
    # The quantized loader's shell holds two separate tensors until the
    # checkpoint load re-ties them.
    model.lm_head.weight = torch.nn.Parameter(torch.empty_like(model.lm_head.weight))
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    return model


def _declared_groups(model) -> list:
    return [[target, source] for target, source in resolve_tied_weights_keys(model).items()]


def test_bind_co_locates_declared_tie_on_untied_shell():
    model = _untied_meta_shell()
    groups = _declared_groups(model)
    assert groups == [["lm_head.weight", "model.embed_tokens.weight"]]

    bound = Placement(_SPLIT_RULES).bind(model, tied_groups=groups)

    # The head follows its first registered member, the input embedding.
    assert bound.resolve("lm_head.weight") == Target.parse("cuda:0")
    assert bound.resolve("model.embed_tokens.weight") == Target.parse("cuda:0")
    # Explicit rules outside the tie are kept.
    assert bound.resolve("model.norm.weight") == Target.parse("cuda:1")
    assert bound.resolve("model.layers.1.mlp.up_proj.weight") == Target.parse("cuda:1")


def test_bind_without_declared_tie_keeps_untied_split():
    # Control: the shell alone does not reveal the tie, which is why the
    # loader must pass the declared pairs.
    model = _untied_meta_shell()
    bound = Placement(_SPLIT_RULES).bind(model)
    assert bound.resolve("lm_head.weight") == Target.parse("cuda:1")


def test_bind_ignores_undeclared_pairs_of_an_untied_config():
    model = _untied_meta_shell()
    model.config.tie_word_embeddings = False
    assert _declared_groups(model) == []
    bound = Placement(_SPLIT_RULES).bind(model, tied_groups=_declared_groups(model))
    assert bound.resolve("lm_head.weight") == Target.parse("cuda:1")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs two CUDA devices",
)
@pytest.mark.parametrize("rotary_device", [None, "accel:1"])
def test_quantized_load_with_split_tied_head_forwards(rotary_device):
    from gptqmodel import GPTQModel, PlacementConfig

    prompt = ["The capital of France is", "GPUs are"]

    reference = GPTQModel.load(_TIED_CHECKPOINT, placement=PlacementConfig(device="cuda:0"))
    tokenizer = reference.tokenizer
    encoded = tokenizer(prompt, return_tensors="pt", padding=True)
    with torch.inference_mode():
        expected = reference.model(**encoded.to("cuda:0")).logits.float().cpu()
    kernel = type(reference.model.model.layers[0].self_attn.q)
    del reference
    torch.cuda.empty_cache()

    model = GPTQModel.load(
        _TIED_CHECKPOINT,
        placement=PlacementConfig(plan=Placement({
            "": "accel:0",
            "model.layers.[8:]": "accel:1",
            "model.norm": "accel:1",
            "model.token_embedding.weight": "accel:0",
            **({"model.rotary_emb": rotary_device} if rotary_device else {}),
            "lm_head.weight": "accel:1",
        })),
    )
    inner = model.model
    # The trigger: the request really splits the work across two devices.
    assert inner.model.layers[0].self_attn.q.qweight.device == torch.device("cuda:0")
    assert inner.model.layers[8].self_attn.q.qweight.device == torch.device("cuda:1")
    assert type(inner.model.layers[0].self_attn.q) is kernel
    # The tie survives the load and sits with the embedding.
    assert inner.lm_head.weight is inner.model.token_embedding.weight
    assert inner.model.token_embedding.weight.device == torch.device("cuda:0")
    assert inner.hf_device_map["lm_head"] == "cuda:0"
    expected_rotary_device = torch.device("cuda:1" if rotary_device else "cuda:0")
    assert inner.model.rotary_emb.inv_freq.device == expected_rotary_device

    with torch.inference_mode():
        actual = inner(**encoded.to("cuda:0")).logits.float().cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-2)

    generated = model.generate(**encoded, max_new_tokens=4, do_sample=False)
    assert generated.shape[1] == encoded["input_ids"].shape[1] + 4
