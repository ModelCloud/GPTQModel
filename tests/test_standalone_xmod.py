# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise X-MOD language routing after standalone checkpoint conversion."""

import hashlib
import json

import pytest
import torch
from torch import nn

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_llama_local_port import save_tokenizer
from tests.test_standalone_llama import convert_sharded


@pytest.fixture(scope="module", params=["post-shared", "pre-separate", "post-raw"])
def xmod_checkpoints(request, tmp_path_factory):
    from gptqmodel.models.ports.bert_decoders.modeling import XmodConfig, XmodForCausalLM

    mode = request.param
    config = XmodConfig(
        vocab_size=48, hidden_size=32, intermediate_size=64, num_attention_heads=4,
        num_hidden_layers=2, max_position_embeddings=64, is_decoder=True,
        add_cross_attention=mode != "post-raw", bos_token_id=0, eos_token_id=2, pad_token_id=1,
        languages=["en_XX", "fr_XX", "de_DE"], default_language="en_XX",
        pre_norm=mode == "pre-separate", adapter_layer_norm=mode == "pre-separate",
        adapter_reuse_layer_norm=mode != "post-raw", ln_before_adapter=mode == "post-shared",
        tie_word_embeddings=True,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(222)
        model = XmodForCausalLM(config).half().eval()
        for layer in model.roberta.encoder.layer:
            for index, adapter in enumerate(layer.output.adapter_modules.values()):
                adapter.dense1.weight.uniform_(-0.2, 0.2)
                adapter.dense2.weight.uniform_(-0.2, 0.2)
                adapter.dense2.bias.uniform_(-0.4 * index, 0.4 * index)
            for norm in layer.modules():
                if isinstance(norm, nn.LayerNorm):
                    norm.weight.uniform_(0.8, 1.2)
                    norm.bias.uniform_(-0.1, 0.1)
    root = tmp_path_factory.mktemp(f"xmod-{mode}")
    dense = root / "dense"
    model.save(dense, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="15KB")))
    save_tokenizer(dense)
    fmt = "convert_gptq_v2" if mode == "pre-separate" else "convert"
    return dense, convert_sharded(dense, root / "packed", fmt)


def _check_logits(candidate, reference, atol=1.5e-3):
    torch.testing.assert_close(candidate.float(), reference.float(), atol=atol, rtol=4e-3)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device unavailable",
))])
@torch.inference_mode()
def test_xmod_packed_adapter_state_and_paged_dispatch(xmod_checkpoints, device):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    dense, packed = xmod_checkpoints
    model = load_checkpoint(packed, device=device)
    reference = GPTQModel.load(str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16),
                               attn=EagerAttn()).model.eval()
    dense_tensors = dict(checkpoint_tensors(dense))
    packed_tensors = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in packed_tensors) == 12
    adapter_keys = {name for name in dense_tensors if ".adapter_" in name}
    assert len(adapter_keys) in (24, 28)
    for name in adapter_keys:
        assert torch.equal(packed_tensors[name], dense_tensors[name])

    # Distinct routes in the same batch and identical prompts distinguish adapter selection from token effects.
    ids = torch.tensor([[1, 5, 11, 13, 23]] * 3, device=device)
    routes = torch.tensor([2, 0, 2], device=device)
    attn = ids.ne(1)
    direct = model(ids, attention_mask=attn, lang_ids=routes).logits
    _check_logits(direct[attn], reference(input_ids=ids, attention_mask=attn, lang_ids=routes).logits[attn])
    _check_logits(direct[0], direct[2])
    assert (direct[0] - direct[1]).abs().max() > 0.05
    prefix = model(ids[:, :3], attention_mask=attn[:, :3], lang_ids=routes, use_cache=True)
    ref_prefix = reference(input_ids=ids[:, :3], attention_mask=attn[:, :3], lang_ids=routes, use_cache=True)
    with pytest.raises(ValueError, match="preserve the cached language"):
        model(ids[:, 3:], lang_ids=routes.roll(1), attention_mask=attn, cache=prefix.cache)
    cached = model(ids[:, 3:], attention_mask=attn, cache=prefix.cache, use_cache=True)
    ref_cached = reference(input_ids=ids[:, 3:], attention_mask=attn, lang_ids=routes,
                           cache=ref_prefix.cache, use_cache=True)
    _check_logits(cached.logits, ref_cached.logits)

    prompt = ids[0, 1:]
    source = torch.linspace(-0.4, 0.6, 5 * 32, device=device, dtype=torch.float16).view(1, 5, 32)
    source_mask = torch.tensor([[True, True, False, True, False]], device=device)
    contexts = {"default": {}, "de": {"lang_ids": [2]}, "fr": {"lang_ids": [1]}}
    if model.config["add_cross_attention"]:
        contexts["fr"].update(encoder_hidden_states=source, encoder_attention_mask=source_mask)
    expected = {}
    for name, context in contexts.items():
        step_input, step_cache, generated = prompt.view(1, -1), None, []
        if "lang_ids" in context:
            context = {**context, "lang_ids": torch.tensor(context["lang_ids"], device=device)}
        for _ in range(3):
            step = reference(input_ids=step_input, cache=step_cache, use_cache=True, **context)
            step_input, step_cache = step.logits[:, -1].argmax(-1, keepdim=True), step.cache
            generated.append(step_input.item())
        expected[name] = generated
    assert len({tuple(tokens) for tokens in expected.values()}) >= 2

    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    engine.submit("default", prompt.tolist(), max_new_tokens=3)
    events = engine.step()
    engine.submit("de", prompt.tolist(), max_new_tokens=3, processor_inputs=contexts["de"])
    engine.submit("fr", prompt.tolist(), max_new_tokens=3, processor_inputs=contexts["fr"])
    for _ in range(4):
        events.extend(engine.step())
    for name, tokens in expected.items():
        assert [(token, done) for ident, token, done in events if ident == name] == list(zip(tokens, (False, False, True)))
    assert not engine._prefix


def test_xmod_base_release_checkpoint_geometry():
    from gptqmodel_torch.bert import StandaloneBert
    from gptqmodel_torch.checkpoint import _source_shapes

    # facebook/xmod-base 1ff23836a9ee8b9656553630c33506a9a8a59c4f metadata.
    languages = (
        "en_XX", "id_ID", "vi_VN", "ru_RU", "fa_IR", "sv_SE", "ja_XX", "fr_XX", "de_DE", "ro_RO", "ko_KR", "hu_HU",
        "es_XX", "fi_FI", "uk_UA", "da_DK", "pt_XX", "no_XX", "th_TH", "pl_PL", "bg_BG", "nl_XX", "zh_CN", "he_IL",
        "el_GR", "it_IT", "sk_SK", "hr_HR", "tr_TR", "ar_AR", "cs_CZ", "lt_LT", "hi_IN", "zh_TW", "ca_ES", "ms_MY",
        "sl_SI", "lv_LV", "ta_IN", "bn_IN", "et_EE", "az_AZ", "sq_AL", "sr_RS", "kk_KZ", "ka_GE", "tl_XX", "ur_PK",
        "is_IS", "hy_AM", "ml_IN", "mk_MK", "be_BY", "la_VA", "te_IN", "eu_ES", "gl_ES", "mn_MN", "kn_IN", "ne_NP",
        "sw_KE", "si_LK", "mr_IN", "af_ZA", "gu_IN", "cy_GB", "eo_EO", "km_KH", "ky_KG", "uz_UZ", "ps_AF", "pa_IN",
        "ga_IE", "ha_NG", "am_ET", "lo_LA", "ku_TR", "so_SO", "my_MM", "or_IN", "sa_IN",
    )
    config = {
        "model_type": "xmod", "architectures": ["XmodForCausalLM"], "is_decoder": True,
        "hidden_size": 768, "intermediate_size": 3072, "num_attention_heads": 12,
        "num_hidden_layers": 12, "vocab_size": 250002, "max_position_embeddings": 514, "type_vocab_size": 1,
        "layer_norm_eps": 1e-5, "pad_token_id": 1, "languages": languages,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
    }
    with torch.device("meta"):
        model = StandaloneBert(config)
    geometries, packable = _source_shapes(model)
    assert model.lm_head.decoder.weight is model.roberta.embeddings.token_embedding.weight
    geometries.pop("lm_head.decoder.weight")
    assert (len(geometries), len(packable)) == (4090, 72)
    canonical = json.dumps(geometries, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == "96480c3d985e57a8522062b1a55818839195828caed10db6f5b4eeb86b44ca15"
    with pytest.raises(ValueError, match="is_decoder=true"):
        StandaloneBert(dict(config, architectures=["XmodForMaskedLM"], is_decoder=False))
