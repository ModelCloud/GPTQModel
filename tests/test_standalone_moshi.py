# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.models.ports.moshi import MoshiConfig, MoshiForCausalLM
from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint, quantize_moshi_temporal_checkpoint
from gptqmodel_torch.llama import decoder_class
from tests.test_standalone_beam import unpack_weights


@torch.inference_mode()
def test_released_hf_moshika_temporal_layout_on_meta():
    # kmhf/hf-moshika at 76da40229d1efa01b9597b01790b77534b6b4c7e.
    config = {
        "model_type": "moshi", "architectures": ["MoshiForCausalLM"], "hidden_size": 4096,
        "vocab_size": 32000, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 32,
        "head_dim": 128, "ffn_dim": 22528, "sliding_window": 3000, "rms_norm_eps": 1e-8,
        "quantization_config": {"quant_method": "awq", "bits": 4, "version": "gemm", "group_size": 128},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    from gptqmodel_torch.checkpoint import _source_shapes

    shapes, projections = _source_shapes(model)
    canonical = "\n".join(f"{name}:{','.join(map(str, dimensions))}" for name, dimensions in sorted(shapes.items()))
    assert len(shapes) == 259 and len(projections) == 192
    assert hashlib.sha256(canonical.encode()).hexdigest() == "e7c5ab18e2fed684eba3eb6f4fb66bcc0c93dd3c6f68a1fa6a361e236d1fd7db"


@pytest.mark.parametrize("kind", ["gemm", "gptq_v2"])
@torch.inference_mode()
def test_moshi_temporal_pack_cache_and_isolated_fused_prompts(tmp_path, kind):
    torch.manual_seed(812)
    config = MoshiConfig(
        vocab_size=31, hidden_size=32, ffn_dim=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, sliding_window=4, max_position_embeddings=64,
        attn_implementation="eager", pad_token_id=0,
    )
    oracle = MoshiForCausalLM(config).eval()
    source = tmp_path / "composite"
    source.mkdir()
    state = {f"decoder.{name}": value for name, value in oracle.state_dict().items()}
    state["audio_encoder.some_weight"] = torch.ones(2)
    state["depth_decoder.some_weight"] = torch.ones(3)
    save_file(state, source / "model.safetensors")
    composite = {**config.to_dict(), "architectures": ["MoshiForConditionalGeneration"]}
    (source / "config.json").write_text(json.dumps(composite))

    ids = torch.tensor([[31, 3, 6, 7, 8, 9]])
    embeds = torch.randn((1, ids.size(1), config.hidden_size))
    embeds[..., :16] *= 4
    rows = [{"input_ids": ids, "inputs_embeds": embeds}] if kind == "gptq_v2" else None
    packed = tmp_path / "packed"
    with pytest.raises(ValueError, match="quantize_moshi_temporal_checkpoint"):
        quantize_checkpoint(source, packed, group_size=16, checkpoint_format=kind)
    assert not packed.exists()
    quantize_moshi_temporal_checkpoint(
        src=source, dst=packed, group_size=16, checkpoint_format=kind, calibration_data=rows, desc_act=bool(rows),
    )
    tensors = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in tensors) == 12
    assert not any(name.startswith(("audio_encoder.", "decoder.", "depth_decoder.")) for name in tensors)
    assert torch.equal(tensors["model.token_embedding.weight"], state["decoder.model.token_embedding.weight"])
    if rows:
        invalid = tmp_path / "invalid"
        with pytest.raises(ValueError, match="fused embeddings must match"):
            quantize_moshi_temporal_checkpoint(
                source, invalid, group_size=16, checkpoint_format=kind,
                calibration_data=[{"input_ids": ids, "inputs_embeds": embeds[:, 1:]}],
            )
        assert not invalid.exists()
        path = "model.layers.0.self_attn.q.linear.g_idx"
        observed = oracle.model.layers[0].input_layernorm(embeds)
        order = observed.flatten(0, 1).square().sum(0).argsort(descending=True, stable=True)
        expected = torch.arange(32, dtype=torch.int32) // 16
        assert torch.equal(tensors[path][order], expected)
        text = tmp_path / "text-calibrated"
        quantize_moshi_temporal_checkpoint(
            source, text, group_size=16, checkpoint_format=kind, calibration_data=[ids], desc_act=True,
        )
        assert not torch.equal(dict(checkpoint_tensors(text))[path], tensors[path])
    else:
        extracted = tmp_path / "extracted"
        extracted.mkdir()
        (extracted / "config.json").write_text(json.dumps({**composite, "architectures": ["MoshiForCausalLM"]}))
        save_file(oracle.state_dict(), extracted / "model.safetensors")
        ref = tmp_path / "packed-extracted"
        quantize_checkpoint(extracted, ref, group_size=16, checkpoint_format=kind)
        assert all(torch.equal(value, tensors[name]) for name, value in checkpoint_tensors(ref))
    from gptqmodel.models.definitions.moshi import MoshiQModel

    oracle.load_state_dict({
        MoshiQModel.checkpoint_key_for_load(name): value
        for name, value in unpack_weights(tensors, kind, 16, torch.float32).items()
    })
    loaded = load_checkpoint(packed, dtype=torch.float32)
    token_args = {"input_ids": ids}
    fused_args = {"inputs_embeds": embeds}
    for arguments in (token_args, fused_args):
        got = loaded(**arguments, use_cache=True)
        expected = oracle(**arguments, use_cache=True)
        torch.testing.assert_close(got.logits, expected.logits, rtol=2e-5, atol=2e-6)
        assert got.cache.get_seq_length() == ids.size(1)
        assert all(keys.size(2) == config.sliding_window - 1 for keys, _ in got.cache.layers.values())
        token = got.logits[:, -1].argmax(-1, keepdim=True)
        torch.testing.assert_close(
            loaded(token, cache=got.cache, use_cache=True).logits,
            oracle(token, cache=expected.cache, use_cache=True).logits,
            rtol=2e-5, atol=2e-6,
        )

    mask = torch.tensor([[0, 1, 1, 1, 1, 1]])
    prompts = {"text": {}, "positive": {"inputs_embeds": embeds}, "negative": {"inputs_embeds": -embeds}}
    expected = {}
    for label, options in prompts.items():
        tokens = oracle.generate(
            input_ids=ids, attention_mask=mask if options else torch.ones_like(ids),
            max_new_tokens=4, eos_token_id=None, do_sample=False, **options,
        )
        expected[label] = tokens[0, -4:].tolist()
    assert expected["positive"] != expected["negative"]
    dispatch = loaded.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    dispatch.submit("text", ids[0], max_new_tokens=4)
    first = dispatch.step()
    private = embeds.clone()
    dispatch.submit("positive", ids[0], processor_inputs={"inputs_embeds": private, "attention_mask": mask}, max_new_tokens=4)
    dispatch.submit("negative", ids[0], processor_inputs={**prompts["negative"], "attention_mask": mask}, max_new_tokens=4)
    private.zero_()
    events = first + [event for _ in range(12) for event in dispatch.step()]
    assert {label: [token for key, token, _ in events if key == label] for label in prompts} == expected
    assert sum(done for _, _, done in events) == len(prompts)
    text_tokens = ids[0].tolist() + expected["text"][:-1]
    text_pages = {tuple(text_tokens[i : i + 2]) for i in range(0, len(text_tokens) - 1, 2)}
    assert dispatch._prefix and all(chunk in text_pages for _, chunk in dispatch._prefix)
