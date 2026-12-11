# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Digests of released inference tensor names/shapes, computed from safetensors headers."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.definitions.granite_docling import GraniteDoclingQModel
from gptqmodel.models.definitions.llava_onevision1_5 import LlavaOnevision15QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.granite_docling import GraniteDoclingConfig
from gptqmodel.models.ports.llava_onevision1_5 import LlavaOnevision15Config
from gptqmodel_torch.attention_keys import default_checkpoint_attention_key
from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf


def _released_key(name, granite):
    """Map a canonical runtime tensor name to the released checkpoint spelling."""

    if granite:
        if name.startswith("model.vision_model.encoder.layers."):
            return (
                name.replace(".input_layernorm.", ".layer_norm1.")
                .replace(".post_attention_layernorm.", ".layer_norm2.")
                .replace(".mlp.up.", ".mlp.fc1.")
                .replace(".mlp.down.", ".mlp.fc2.")
                .replace(".self_attn.out.", ".self_attn.out_proj.")
                .replace(".self_attn.q.", ".self_attn.q_proj.")
                .replace(".self_attn.k.", ".self_attn.k_proj.")
                .replace(".self_attn.v.", ".self_attn.v_proj.")
            )
        if name.startswith("model.vision_model.post_attention_layernorm."):
            return name.replace(
                "model.vision_model.post_attention_layernorm.",
                "model.vision_model.post_layernorm.",
            )
        return default_checkpoint_leaf(default_checkpoint_attention_key(name)).replace(
            "token_embedding", "embed_tokens"
        )

    name = (
        name.removeprefix("model.")
        if name.startswith("model.visual.")
        else name.replace("model.language_model.", "model.")
    )
    name = name.replace("visual.cls_embeddings.", "visual.").replace("merger.norm.", "merger.ln_q.")
    name = name.replace("merger.linear_fc1.", "merger.mlp.0.").replace("merger.linear_fc2.", "merger.mlp.2.")
    if name.startswith("visual.blocks."):
        return (
            name.replace(".self_attn.", ".attn.")
            .replace(".input_layernorm.", ".norm1.")
            .replace(".post_attention_layernorm.", ".norm2.")
            .replace(".mlp.up.", ".mlp.fc1.")
            .replace(".mlp.down.", ".mlp.fc2.")
            .replace(".attn.out.", ".attn.proj.")
            .replace(".attn.fused_qkv.", ".attn.qkv.")
        )
    return default_checkpoint_leaf(default_checkpoint_attention_key(name)).replace(
        "token_embedding", "embed_tokens"
    )


# See each port's NOTICE for immutable checkpoint revisions. Granite publishes
# auxiliary mtp.* draft weights separately from its inference decoder.
@pytest.mark.parametrize(
    "variant,digest",
    [
        ("granite-500m", "97e86ce41067998bc47f3b648e448d49502390851dd932da70c8ff74e8c34c41"),
        ("granite-2b", "c7b133a2b23fc3949da3a2f4e424980c6753d24f39c340b06d9e8669d8958356"),
        ("onevision-4b", "652ac0ea28ee7ffdda1e120bc9e9baeddc09c748dea3fa4839edeb5e9ef6327f"),
        ("onevision-8b", "abb2f5f44beded7e1d4f0823f44839d390a7db4036b8dc77126a266f9f5448fc"),
    ],
)
def test_released_tensor_inventory_and_decoder_plan(variant, digest):
    if variant == "granite-500m":
        c = GraniteDoclingConfig(density_router_hidden_size=128)
    elif variant == "granite-2b":
        c = GraniteDoclingConfig(
            text_config={"hidden_size": 2048, "intermediate_size": 8192, "num_hidden_layers": 24},
            vision_config={
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "out_hidden_size": 2048,
                "deepstack_visual_indexes": [8, 16, 24],
                "scale_factor": 2,
                "use_fine_route": False,
            },
        )
    else:
        dim = 2560 if variant == "onevision-4b" else 4096
        c = LlavaOnevision15Config(
            vision_config={"out_hidden_size": dim},
            text_config={
                "hidden_size": dim,
                "num_key_value_heads": 8,
                "num_hidden_layers": 36,
                "intermediate_size": 9728 if dim == 2560 else 12288,
            },
        )
    granite = variant.startswith("granite")
    owner = GraniteDoclingQModel if granite else LlavaOnevision15QModel
    with torch.device("meta"):
        model = owner.loader.from_config(c)
    weights = {}
    for key, value in model.state_dict().items():
        if variant == "granite-500m" and key == "lm_head.weight":
            assert model.lm_head.weight is model.get_input_embeddings().weight
            continue
        weights[_released_key(key, granite)] = list(value.shape)
    assert hashlib.sha256(json.dumps(sorted(weights.items())).encode()).hexdigest() == digest
    if granite:
        assert "mtp" in owner.out_of_model_tensors["prefixes"]

    plan = ModulePlan.from_tree(owner.module_tree)
    decoder = model.model.text_model if granite else model.model.language_model
    linears = {n for n, m in decoder.layers[0].named_modules() if isinstance(m, torch.nn.Linear)}
    quantized = {n for block in owner.simple_layer_modules(c, SimpleNamespace(dynamic=None)) for n in block}
    assert len(linears) == 7 and linears == quantized
    for name, _ in decoder.layers[0].named_parameters():
        module = name.rsplit(".", 1)[0]
        assert plan.find(module).quantize == (module in linears)
