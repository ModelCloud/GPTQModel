# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker, convert_sharded


def save_hybrid_tokenizer(dst):
    from tokenizers import Tokenizer, models

    from gptqmodel.models.ports.runtime import TokenizersBackend

    TokenizersBackend(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save(dst=dst)


@pytest.fixture(scope="module", params=["ungated_norm", "norm_first", "gate_first", "gate_first_gptq"])
def packed(request, tmp_path_factory):
    from gptqmodel import SaveConfig, ShardConfig
    from gptqmodel.models.ports.native.falcon_h1.configuration_falcon_h1 import FalconH1Config
    from gptqmodel.models.ports.native.falcon_h1.modeling_falcon_h1 import FalconH1ForCausalLM

    root = tmp_path_factory.mktemp("falcon_h1")
    cfg = FalconH1Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        mamba_d_ssm=64,
        mamba_n_heads=8,
        mamba_d_head=8,
        mamba_n_groups=2,
        mamba_d_state=8,
        mamba_chunk_size=4,
        mamba_rms_norm=request.param != "ungated_norm",
        mamba_norm_before_gate=request.param == "norm_first",
        ssm_multipliers=[1.5, 0.85, 1.25, 0.7, 1.3],
        mlp_multipliers=[1.25, 0.75],
        attention_in_multiplier=0.7,
        attention_out_multiplier=1.5,
        ssm_in_multiplier=1.25,
        ssm_out_multiplier=1.3,
        key_multiplier=0.7,
        embedding_multiplier=1.25,
        lm_head_multiplier=0.75,
        mamba_proj_bias=True,
        projectors_bias=False,
        attention_bias=True,
        mlp_bias=True,
        time_step_limit=(0.05, 0.2),
    )
    torch.manual_seed(123)
    FalconH1ForCausalLM(cfg).half().save(root / "dense", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    save_hybrid_tokenizer(dst=root / "dense")
    mode = "convert_gptq_v2" if request.param.endswith("_gptq") else "convert"
    return convert_sharded(root / "dense", root / "packed", mode)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_hybrid_packed_state_and_interleaved_generation(packed, device, tmp_path):
    compare_hybrid_checkpoint(packed, device, tmp_path)


def compare_hybrid_checkpoint(packed, device, tmp_path, *, atol=1e-3, state_atol=None):
    request_atol = state_atol if state_atol is not None else atol
    for mode in ("reference", "standalone"):
        _worker(mode, packed, device, tmp_path / f"{mode}.json", state_atol=request_atol)
    reference = load_file(tmp_path / "reference.safetensors")
    actual = load_file(tmp_path / "standalone.safetensors")
    assert actual.keys() == reference.keys()
    for key in reference:
        tolerance = state_atol if state_atol is not None and key.startswith(("k", "v", "conv", "ssm")) else atol
        torch.testing.assert_close(
            actual[key], reference[key], rtol=3e-3, atol=tolerance, msg=lambda detail: f"{key}: {detail}",
        )
    assert json.loads((tmp_path / "reference.json").read_text()) == json.loads(
        (tmp_path / "standalone.json").read_text()
    )


def padding_probe(model, device, *, absolute_positions=False, recurrent_only=False, prefix=3):
    ids = torch.tensor([[0, 0, 3, 11, 5], [3, 5, 6, 7, 8]], device=device)
    mask = ids.ne(0)
    first_mask = {"linear_attention": mask[:, :prefix]} if recurrent_only else mask[:, :prefix]
    tail_mask = {"linear_attention": mask[:, prefix:]} if recurrent_only else mask
    a = model(ids[:, :prefix], attention_mask=first_mask, use_cache=True)
    positions = {"position_ids": torch.arange(prefix, 5, device=device)[None]} if absolute_positions else {}
    b = model(ids[:, prefix:], attention_mask=tail_mask, cache=a.cache, use_cache=True, **positions)
    return {"padded": torch.cat([a.logits, b.logits], 1)[mask].float().cpu()}


def compare_request_state(model, device, *, atol=1e-3, rtol=3e-3, reference_chunk_size=None):
    from gptqmodel_torch.dispatch import _BatchCache

    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
    dispatch.submit("first", [8, 17, 6, 9], max_new_tokens=4)
    inspected = set()
    for i in range(15):
        if i == 3:
            # No shared prefix. One live request has recurrent state while its new peer starts with zeros.
            dispatch.submit("second", [23, 6, 4], max_new_tokens=3)
        dispatch.step()
        for name, request in dispatch._active.items():
            if not request.position:
                continue
            ids = torch.tensor([request.tokens[:request.position]], device=device)
            ref = None
            for chunk in ids.split(reference_chunk_size or ids.size(1), dim=1):
                ref = model(chunk, cache=ref, use_cache=True).cache
            paged = _BatchCache(
                [request], 2, len(model.model.layers), dispatch.sliding_window, dispatch.layer_windows,
            )
            for layer, block in enumerate(model.model.layers):
                pairs = []
                if hasattr(block, "self_attn") or hasattr(block, "mamba_decoder") or getattr(block, "block_type", None) == "full_attention":
                    pairs.extend(((paged.layers[layer].keys, ref.layers[layer][0]),
                                  (paged.layers[layer].values, ref.layers[layer][1])))
                if hasattr(block, "mamba") or hasattr(block, "mamba_decoder") or getattr(block, "block_type", None) == "linear_attention":
                    pairs.extend(((paged.get_conv_state(layer), ref.get_conv_state(layer)),
                                  (paged.get_recurrent_state(layer), ref.get_recurrent_state(layer))))
                if hasattr(block, "conv"):
                    pairs.append((paged.get_conv_state(layer), ref.get_conv_state(layer)))
                for actual, expected in pairs:
                    torch.testing.assert_close(actual.float(), expected.float(), rtol=rtol, atol=atol)
            inspected.add(name)
    assert inspected == {"first", "second"}
