# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import transformers as oracle
from test_beam_token_classification_local_port import tiny_config
from test_llama_local_port import save_tokenizer

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, OffloadConfig
from gptqmodel.models.ports.beam import BeamConfig, BeamForCausalLM, beam_token_classifier_loader
from gptqmodel.quantization.config import GPTQConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map


@pytest.mark.parametrize("offload", [False, True])
def test_public_causal_loader_rejects_beam_classifier_checkpoint(tmp_path, offload):
    config = tiny_config()
    oracle.BeamForTokenClassification(config).save_pretrained(tmp_path)
    save_tokenizer(tmp_path)
    with pytest.raises(ValueError, match="BeamForTokenClassification"):
        GPTQModel.load(
            str(tmp_path),
            quantization=GPTQConfig(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=offload)),
            backend=BACKEND.TORCH,
            dtypes=DtypeConfig(compute=torch.float32),
        )
    with pytest.raises(ValueError, match="BeamForTokenClassification"):
        BeamForCausalLM.load(tmp_path)
    assert beam_token_classifier_loader.load(tmp_path).score.out_features == config.num_labels


@pytest.mark.parametrize(("dtype", "softcap"), [(torch.float32, None), (torch.bfloat16, 0.15)])
@torch.inference_mode()
def test_causal_logits_loss_and_cached_decode(dtype, softcap):
    torch.manual_seed(794)
    cfg = tiny_config(final_logit_softcapping=softcap, attn_implementation="eager")
    reference = oracle.BeamForCausalLM(cfg).to(dtype).eval()
    port = BeamForCausalLM(BeamConfig.from_dict(cfg.to_dict(), attn_implementation="eager")).to(dtype).eval()
    released = reference.state_dict()
    mapping = runtime_checkpoint_key_map(port, released)
    assert set(mapping) == set(released)
    assert set(mapping.values()) == set(port.state_dict())
    port.load_state_dict({mapping[name]: tensor for name, tensor in released.items()}, strict=True)
    ids = torch.tensor([[4, 7, 2, 10, 11, 3]])
    labels = ids.clone()
    labels[:, 2] = -100
    expected = reference(ids, labels=labels, use_cache=False, output_router_logits=True)
    actual = port(ids, labels=labels, use_cache=False, output_router_logits=True)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.router_logits, expected.router_logits)
    first = port(ids[:, :4], use_cache=True)
    base = reference(ids[:, :4], use_cache=True)
    torch.testing.assert_close(first.logits, base.logits)
    decoded = port(ids[:, 4:], cache=first.cache, use_cache=True, logits_to_keep=1)
    expected_tail = reference(ids[:, 4:], cache=base.cache, use_cache=True, logits_to_keep=1)
    torch.testing.assert_close(decoded.logits, expected_tail.logits)
    torch.testing.assert_close(decoded.logits, expected.logits[:, -1:])
    assert decoded.cache.get_seq_length() == ids.shape[1]
