# SPDX-License-Identifier: Apache-2.0
"""Pin the carried definition's explicit routed-expert ownership contract."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.module_plan import ModulePlan


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "ports" / "native_parity" / "dots3_note.json"
ROUTED_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def test_dots3_note_owns_declared_routed_projection():
    definition = MODEL_MAP["dots3_note"]
    plan = ModulePlan.from_tree(definition.module_tree)
    spec = plan.find("mlp.experts.7.gate_proj")
    assert spec is not None and spec.quantize
    assert plan.find("mlp.experts.7.gate_proj.undeclared") is None


def test_dots3_note_load_hook_leaves_port_classes_untouched():
    """AGENTS.md: a definition never assigns onto a port class at load time."""
    from gptqmodel.models.loader import _call_before_model_load
    from gptqmodel.models.ports.native.dots3_note import modeling_dots3_note

    owners = (modeling_dots3_note, modeling_dots3_note.Dots3NotePreTrainedModel)
    before = [dict(vars(owner)) for owner in owners]
    _call_before_model_load(MODEL_MAP["dots3_note"], model_local_path="", load_quantized_model=False)
    assert [dict(vars(owner)) for owner in owners] == before


def _tiny_dots3_note(definition):
    from gptqmodel.models.ports.native.auto import CONFIG_MAPPING

    config = CONFIG_MAPPING["dots3_note"].from_dict(dict(json.loads(FIXTURE.read_text())["config"]))
    torch.manual_seed(0)
    return definition.loader.from_config(config, attn_implementation="eager").eval()


def test_dots3_note_routed_experts_split_into_declared_linears():
    """The loader's conversion must expose every routed expert as the declared
    ``mlp.experts.<id>.{gate,up,down}_proj`` linears without changing the forward.

    The vendored port stacks routed experts into 3-D ``Dots3NoteExperts``
    parameters. Left fused, the per-expert specs resolve nothing
    (``layer_modules_strict = False``), the experts stay unquantized and the
    checkpoint-backed shell leaves META tensors under ``mlp.experts``.
    """
    pytest.importorskip("defuser")
    from gptqmodel.models.loader import _call_before_model_load, _convert_model_with_defuser
    from gptqmodel.utils.model import find_modules, get_layers_with_prefixes

    definition = MODEL_MAP["dots3_note"]
    # Same order as the loader: definition hook, construction, conversion.
    _call_before_model_load(definition, model_local_path="", load_quantized_model=False)
    model = _tiny_dots3_note(definition)
    num_experts = model.config.n_routed_experts
    input_ids = torch.randint(3, model.config.vocab_size, (2, 9), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        fused_logits = model(input_ids=input_ids).logits

    _convert_model_with_defuser(definition, model, cleanup_original=True)

    fused = [n for n, p in model.named_parameters() if ".mlp.experts." in n and p.dim() == 3]
    assert not fused, f"routed experts were not split: {fused}"

    layers, _ = get_layers_with_prefixes(model, definition.extract_layers_node())
    sparse = [i for i, kind in enumerate(model.config.mlp_layer_types) if kind == "sparse"]
    assert sparse
    plan = ModulePlan.from_tree(definition.module_tree)
    blocks = definition.simple_layer_modules(model_config=model.config, quantize_config=SimpleNamespace(dynamic=None))
    declared = {entry.split(":")[0] for block in blocks for entry in block}
    for index in sparse:
        resolved = find_modules(layers[index])
        for expert in range(num_experts):
            for projection in ROUTED_PROJECTIONS:
                name = f"mlp.experts.{expert}.{projection}"
                assert isinstance(layers[index].get_submodule(name), nn.Linear), name
                assert name in resolved, name
                assert name in declared, name
                spec = plan.find(name)
                assert spec is not None and spec.quantize, name

    with torch.no_grad():
        split_logits = model(input_ids=input_ids).logits
    # Defuser's generic linear loop sums the top-k slots instead of the fused
    # loop's per-expert ``index_add_``; only fp32 rounding may differ.
    torch.testing.assert_close(split_logits, fused_logits)


def test_dots3_note_rotary_follows_declared_layer_types():
    """Released configs can carry a RoPE entry for a type no layer uses; rotary
    initialization must follow ``layer_types`` rather than every
    ``rope_parameters`` key."""
    from gptqmodel.models.ports.native.auto import CONFIG_MAPPING
    from gptqmodel.models.ports.native.dots3_note.modeling_dots3_note import (
        Dots3NoteTextRotaryEmbedding,
    )

    config = CONFIG_MAPPING["dots3_note"]().text_config
    config.num_hidden_layers = 2
    config.layer_types = ["indexed_attention", "indexed_attention"]
    config.qk_rope_head_dim = 8
    config.head_dim = 32
    assert "sliding_attention" in config.rope_parameters
    assert "sliding_attention" not in config.layer_types

    rotary = Dots3NoteTextRotaryEmbedding(config)
    assert set(rotary.rope_type) == {"indexed_attention"}
    assert not hasattr(rotary, "sliding_attention_inv_freq")
    assert rotary.indexed_attention_inv_freq.numel() == config.qk_rope_head_dim // 2

    position_ids = torch.arange(3).unsqueeze(0)
    cos, sin = rotary(torch.zeros(1, 3, config.qk_rope_head_dim), position_ids, "indexed_attention")
    assert cos.shape == sin.shape == (1, 3, config.qk_rope_head_dim)


def test_dots3_note_rotary_resolves_per_layer_width():
    from gptqmodel.models.ports.native.auto import CONFIG_MAPPING
    from gptqmodel.models.ports.native.dots3_note.modeling_dots3_note import (
        Dots3NoteTextRotaryEmbedding,
    )

    config = CONFIG_MAPPING["dots3_note"](swa_head_dim=208, swa_qk_rope_head_dim=16).text_config
    indexed_width = config.per_layer_config["indexed_attention"].qk_rope_head_dim
    sliding_width = config.per_layer_config["sliding_attention"].qk_rope_head_dim
    assert indexed_width != sliding_width

    rotary = Dots3NoteTextRotaryEmbedding(config)
    assert set(rotary.rope_type) == {"indexed_attention", "sliding_attention"}
    assert rotary.indexed_attention_inv_freq.numel() == indexed_width // 2
    assert rotary.sliding_attention_inv_freq.numel() == sliding_width // 2
