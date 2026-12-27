# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real TeleChat checkpoint owners, not tree-generated stand-ins."""

import hashlib
from types import SimpleNamespace

import pytest
import torch
from awq_neutrality import assert_awq_folds_neutral
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.telechat2 import TeleChat2QModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.telechat2.configuration_telechat2 import Telechat2Config
from gptqmodel.models.ports.telechat2.modeling_telechat2 import Telechat2ForCausalLM, TelechatModel
from tests.test_telechat2_local_port import _config


def _digest(lines):
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


# Geometry from each pinned release config.json, with the sha256 of the sorted
# canonical runtime tensor names and of "name:shape". The released checkpoint
# spellings map onto these names via `canonicalize_checkpoint_key`; the pinned
# values were re-derived from the live meta model and checked against the
# released headers' shape map.
RELEASES = {
    "3B": ((3072, 24, 24, 24, 6144, 131072, False), 243,
           "f74563d3e8fb7786b4b2d2c1fde618ed2e072abd9e210afc9d699f45680035ec",
           "3d24d4e131f2a959b7c28616c30f91981c420c5e6c05e199f0a776ebc26e95fe"),
    "7B-32K": ((4096, 32, 32, 30, 12288, 131072, False), 303,
               "8c37e4b25a88cd2cc168abde3b6f50e5bc01ab01b360259c97dec8c9fff99b84",
               "70da300603c04a8b5c0f302f3e0785569fb03e9079098c3e1790afd106ab8e21"),
    "35B-32K": ((6144, 48, 48, 64, 20480, 131072, False), 643,
                "c0da96a6da3ee6a71d798bbd90accbd46c4e2bd84e01400f7beb2293e90c42aa",
                "61715a17134bb7a96074e28b806db66a645a8e8830fb5aee33a84d5fe6509555"),
    "115B": ((8192, 64, 8, 96, 40960, 131072, False), 963,
             "e02838b42ecfa4d1ef8373d9a74a925b12a3f9ce183d8435e0042a571f14ff8d",
             "fc41b63447bd3f429a4e04704849037d6f5a0a4beed4a4580f4c2bec5b535f9a"),
    "TeleChat1-7B": ((4096, 32, 32, 30, 12288, 160256, False), 302,
                     "970357df4cccc25bb05b8942a0ab6ba03d4f3f4dbc97b660d3268ae62b9a30f3",
                     "8509a915fa12b85440abc2a326bf39885b03c9f6f989b4da51787fd25fe43220"),
}


@pytest.mark.parametrize("release", list(RELEASES))
def test_full_pinned_release_inventory_matches_meta(release):
    (hidden, heads, kv, layers, ffn, vocab, embednorm), count, keys_sha, shapes_sha = RELEASES[release]
    config = Telechat2Config(hidden_size=hidden, n_head=heads, num_key_value_heads=kv, n_layer=layers,
                             ffn_hidden_size=ffn, vocab_size=vocab, embed_layernorm=embednorm)
    with torch.device("meta"):
        model_class = TelechatModel if release == "TeleChat1-7B" else Telechat2ForCausalLM
        model = model_class(config)
    state = model.state_dict()
    assert len(state) == count and all(value.is_meta for value in state.values())
    assert _digest(state) == keys_sha
    if shapes_sha is not None:
        assert _digest(f"{name}:{list(value.shape)}" for name, value in state.items()) == shapes_sha


@pytest.mark.parametrize("kvheads", [1, 4])
@pytest.mark.parametrize("postnorm", [False, True])
@pytest.mark.parametrize("embednorm", [False, True])
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_all_decoder_owners_resolve(kvheads, postnorm, embednorm, device):
    config = _config(num_key_value_heads=kvheads, embed_layernorm=embednorm,
                     apply_residual_connection_post_layernorm=postnorm)
    with torch.device(device):
        model = Telechat2ForCausalLM(config)
    _convert_model_with_defuser(TeleChat2QModel, model, cleanup_original=False)
    wrapper = TeleChat2QModel.__new__(TeleChat2QModel)
    nn.Module.__init__(wrapper)
    wrapper.__dict__["model"] = model
    plan = ModulePlan.from_tree(wrapper.module_tree)
    expected = {"self_attn.q", "self_attn.fused_kv", "self_attn.out",
                "mlp.gate", "mlp.up", "mlp.down"}
    declared = {name for block in wrapper.simple_layer_modules(config, SimpleNamespace(dynamic=None)) for name in block}
    assert declared == expected
    assert MODEL_MAP["telechat"] is TeleChat2QModel
    for layer in model.transformer.h:
        assert len(layer.state_dict()) == 10
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            if spec.quantize:
                assert owner in expected
                assert isinstance(layer.get_submodule(owner), nn.Linear)
            else:
                assert "!" in spec.flags
            assert plan.find(owner + ".undeclared") is None
    assert wrapper.fusable is None
    assert not wrapper.require_trust_remote_code


@pytest.mark.parametrize("kvheads", [1, 2, 4])
@pytest.mark.parametrize("postnorm", [False, True])
def test_awq_scale_folds_preserve_every_decoder_layer_output(kvheads, postnorm):
    torch.manual_seed(5)
    model = Telechat2ForCausalLM(_config(num_key_value_heads=kvheads,
                                         apply_residual_connection_post_layernorm=postnorm)).eval()
    with torch.no_grad():
        for name, value in model.named_parameters():
            if "layernorm" in name:
                value.uniform_(0.5, 1.5)
    _convert_model_with_defuser(TeleChat2QModel, model, cleanup_original=False)
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]])

    def forward():
        return model(input_ids=ids, use_cache=False).logits

    # `key_value` (interleaved K/V rows) is never a source; with post-layernorm
    # residuals the norms feed the residual too, so they are not sources either.
    norm_groups = [
        ("input_layernorm", ["self_attn.q", "self_attn.fused_kv"], []),
        ("post_attention_layernorm", ["mlp.gate", "mlp.up"], []),
    ]
    expected = ([] if postnorm else norm_groups) + [("mlp.up", ["mlp.down"], [])]
    for layer in model.transformer.h:
        checked = assert_awq_folds_neutral(TeleChat2QModel, model, layer, forward)
        assert sorted(checked) == sorted(expected)
