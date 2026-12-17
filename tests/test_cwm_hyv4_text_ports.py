# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import CwmConfig as RefCwmConfig
from transformers import CwmForCausalLM as RefCwmModel
from transformers import HYV4Config as RefHYConfig
from transformers import HYV4ForCausalLM as RefHYModel

from gptqmodel.models.definitions.cwm import CwmQModel
from gptqmodel.models.definitions.hy_v4 import HYV4QModel
from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping
from tests.test_hy_v4_vl_local_port import tiny_config


@pytest.mark.parametrize("family", ["cwm", "hy_v4"])
@pytest.mark.parametrize("original", [False, True])
def test_public_checkpoint_reload_and_cached_decode(tmp_path, family, original):
    if family == "cwm":
        definition, config, cls = CwmQModel, RefCwmConfig, RefCwmModel
        data = {
            "vocab_size": 48, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "sliding_window": 3,
            "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
        }
    else:
        definition, config, cls = HYV4QModel, RefHYConfig, RefHYModel
        data = tiny_config()["text_config"]
        data["rope_parameters"] = {"rope_type": "default", "rope_theta": 10000.0}
    ids = torch.tensor([[1, 5, 9, 3, 12, 6]])
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(42)
        ref = cls(config(**data, attn_implementation="eager")).eval()
        ref.save_pretrained(tmp_path, save_original_format=original)
        if original and family == "hy_v4":
            path = tmp_path / "model.safetensors"
            released = {
                key.replace(".hc_pre.hc_attn_layer.", ".hc_attn_layer.hc_pre.")
                .replace(".hc_pre.hc_mlp_layer.", ".hc_mlp_layer.hc_pre.")
                .replace(".hc_head.hc_pre.", ".hc_head."): value
                for key, value in load_file(path).items()
            }
            assert "model.layers.0.hc_attn_layer.hc_pre.hc_fn" in released
            save_file(released, path)
        local, status = definition.loader.from_pretrained(tmp_path, output_loading_info=True, attn_implementation="eager")
        assert not any(status.values())
        mapping = native_checkpoint_key_mapping(set(local.state_dict()), ref.state_dict().keys())
        assert set(local.state_dict()) == {mapping.get(name, name) for name in ref.state_dict()}
        for model in (ref, local):
            model.eval()
        actual, expected = local(ids[:, :-1], use_cache=True), ref(ids[:, :-1], use_cache=True)
        torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
        actual_next = local(ids[:, -1:], cache=actual.cache)
        expected_next = ref(ids[:, -1:], cache=expected.cache)
        torch.testing.assert_close(actual_next.logits, expected_next.logits, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(local(ids, use_cache=False).logits[:, -1:], actual_next.logits, atol=1e-6, rtol=1e-5)


def test_text_hy_bfloat16_checkpoint_matches_release_precision(tmp_path):
    data = tiny_config()["text_config"]
    data.pop("rope_parameters")
    opts = {"dtype": torch.bfloat16, "attn_implementation": "eager"}
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(41)
        RefHYModel(RefHYConfig(**data)).save_pretrained(tmp_path)
        ref = RefHYModel.from_pretrained(tmp_path, **opts)
        local = HYV4QModel.loader.from_pretrained(tmp_path, **opts)
        ref_params = {name: parameter.dtype for name, parameter in ref.named_parameters()}
        mapping = native_checkpoint_key_mapping({name for name, _ in local.named_parameters()}, ref_params)
        assert {mapping.get(name, name): dtype for name, dtype in ref_params.items()} == {
            name: parameter.dtype for name, parameter in local.named_parameters()
        }
        ids = torch.tensor([[1, 2, 3, 4]])
        torch.testing.assert_close(local(ids).logits, ref(ids).logits, atol=1e-3, rtol=1e-2)
