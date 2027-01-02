# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import KVCacheConfig, RadixConfig
from gptqmodel.models.dispatch import resolve_dispatch_model
from gptqmodel.models.ports.rwkv import RwkvConfig, RwkvForCausalLM
from gptqmodel.models.ports.xlstm import xLSTMConfig, xLSTMForCausalLM
from gptqmodel_torch.dispatch import _BatchCache, _Page, _Request


def test_continuous_dispatch_rejects_a_multi_device_model_with_actionable_error():
    from gptqmodel.models.base import BaseQModel

    class ShardedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Parameter(torch.zeros(1))
            self.second = torch.nn.Parameter(torch.zeros(1, device="meta"))

    model = ShardedModel().eval()
    with pytest.raises(
        ValueError,
        match=r"single resident CPU or GPU model; found tensors on cpu, meta",
    ):
        BaseQModel.continuous_dispatch(SimpleNamespace(model=model))


@pytest.mark.parametrize("family", ["rwkv", "xlstm"])
@torch.inference_mode()
def test_recurrent_cohort_preserves_each_rows_state_when_reordered(family):
    if family == "rwkv":
        model = RwkvForCausalLM(RwkvConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2))
    else:
        model = xLSTMForCausalLM(
            xLSTMConfig(
                vocab_size=64,
                hidden_size=64,
                embedding_dim=64,
                num_heads=4,
                num_blocks=2,
                num_hidden_layers=2,
                qk_dim_factor=1.0,
                v_dim_factor=1.0,
            )
        )
    model.eval()
    call = resolve_dispatch_model(model, forward=model.forward)
    assert not call.replay_prefix
    ids = torch.tensor([[1, 4, 7, 9], [1, 12, 3, 5]])
    rows = [_Request(row.tolist(), 1, frozenset(), pages=[_Page()]) for row in ids]
    for i in range(ids.shape[1]):
        order = [1, 0] if i % 2 else [0, 1]
        for row in rows:
            row.position = i
            if i and i % 2 == 0:
                row.pages.append(_Page())
        cache = _BatchCache([rows[j] for j in order], 2)
        output = call(ids[order, i : i + 1], cache=cache, use_cache=True)
        expected = model(ids[order, : i + 1]).logits[:, -1:]
        torch.testing.assert_close(output.logits, expected, rtol=2e-5, atol=4e-6)


def test_dispatch_routes_explicit_cache_and_rejects_classification_heads():
    from gptqmodel_torch.text_traits import PAGED_TEXT

    class ExampleForCausalLM:
        text_traits = PAGED_TEXT
        config = SimpleNamespace(model_type="example")

        def forward(self, input_ids, cache):
            return input_ids, cache

    class ExampleForSequenceClassification(ExampleForCausalLM):
        pass

    model = ExampleForCausalLM()
    call = resolve_dispatch_model(model, forward=model.forward)
    cache = object()
    assert call(3, cache=cache, attention_mask=1, use_cache=True) == (3, cache)
    assert resolve_dispatch_model(ExampleForSequenceClassification()) is None


@pytest.mark.parametrize(
    ("family", "factory"),
    [
        ("baichuan", "tiny_model"),
        ("grinmoe", "tiny_model"),
        ("instella", "tiny_model"),
        ("xverse", "tiny_model"),
        ("telechat2", "_model"),
        ("exaone", "tiny_model"),
        ("spark2_5", "tiny_model"),
        ("minicpm", "_model"),
        ("ouro", "tiny_model"),
        ("moss", "_model"),
        ("klear", "KlearMoeForCausalLM"),
        ("pangu_alpha", "GPTPanguForCausalLM"),
        ("mobilellm", "_model"),
        ("openvla", "_model"),
        ("ernie4_5_moe", "tiny_model"),
        ("llava_qwen2", "_model"),
        ("mage_vl", "_model"),
        ("mimo", "tiny_model"),
        ("minicpm_o", "tiny_model"),
        ("nemotron_omni", "tiny_model"),
        ("ovis2_5", "_model"),
        ("ovis", "tiny_model"),
        ("phi4", "_model"),
        ("ricursive", "_model"),
        ("solar_open2", "tiny_model"),
        ("xing4_0", "tiny_model"),
    ],
)
@torch.inference_mode()
def test_custom_kv_decoder_matches_full_context_batched_logits(family, factory):
    from importlib import import_module

    fixture = import_module(f"test_{family}_local_port")
    if family == "mobilellm":
        from gptqmodel.models.ports.mobilellm import MobileLLMConfig

        config = MobileLLMConfig(
            vocab_size=48,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
        )
        model = fixture._model(config)
    elif family == "ernie4_5_moe":
        # The upstream checkpoint fixture has no native cache declaration.
        assert resolve_dispatch_model(fixture.tiny_model()) is None
        config = fixture.VendoredErnie4_5_MoeConfig.from_dict(fixture.tiny_config().to_dict())
        model = fixture.VendoredErnie4_5_MoeForCausalLM(config).eval()
    elif family in {"klear", "pangu_alpha"}:
        model = getattr(fixture, factory)(fixture.tiny_config()).eval()
    else:
        model = getattr(fixture, factory)().eval()
    call = resolve_dispatch_model(model)
    assert call is not None and not call.replay_prefix
    ids = torch.tensor([[4, 9, 7], [3, 5, 8]])
    rows = [_Request(row.tolist(), 1, frozenset(), pages=[_Page()]) for row in ids]
    for i in range(ids.shape[1]):
        for row in rows:
            row.position = i
            if i == 2:
                row.pages.append(_Page())
        cache = _BatchCache(rows, 2, model.config.get_text_config().num_hidden_layers)
        mask = torch.ones_like(ids[:, : i + 1])
        actual = call(ids[:, i : i + 1], cache=cache, attention_mask=mask, use_cache=True)
        expected = model(input_ids=ids[:, : i + 1], attention_mask=mask, use_cache=False)
        torch.testing.assert_close(actual.logits, expected.logits[:, -1:], rtol=4e-5, atol=6e-6)


@pytest.mark.parametrize("family", ["reformer", "qwen", "xlnet", "cpmant", "blt", "chatglm"])
@torch.inference_mode()
def test_prompt_sensitive_dispatch_matches_cached_standalone_generation(family):
    if family == "chatglm":
        from test_chatglm_local_port import _model

        model = _model(pre_seq_len=3)
    elif family == "qwen":
        from test_qwen_local_port import tiny_model

        model = tiny_model(seq_length=4, use_dynamic_ntk=True)
    elif family == "reformer":
        from gptqmodel.models.ports.reformer import ReformerConfig, ReformerModelWithLMHead

        model = ReformerModelWithLMHead(
            ReformerConfig(
                is_decoder=True,
                hidden_size=32,
                feed_forward_size=64,
                vocab_size=64,
                attn_layers=["local", "lsh"],
                num_attention_heads=4,
                attention_head_size=8,
                local_attn_chunk_length=4,
                lsh_attn_chunk_length=4,
                hash_seed=17,
                num_hashes=2,
                num_buckets=[2, 4],
                axial_pos_shape=[4, 8],
                axial_pos_embds_dim=[16, 16],
                max_position_embeddings=32,
            )
        )
    elif family == "xlnet":
        from gptqmodel.models.ports.xlnet_decoder import XLNetConfig, XLNetLMHeadModel

        model = XLNetLMHeadModel(
            XLNetConfig(
                d_model=32, n_head=4, n_layer=2, d_inner=48, vocab_size=64, mem_len=5, attn_type="uni", dropout=0.0
            )
        )
    elif family == "cpmant":
        from gptqmodel.models.ports.cpmant import CpmAntConfig, CpmAntForCausalLM

        model = CpmAntForCausalLM(
            CpmAntConfig(
                vocab_size=48,
                hidden_size=32,
                num_attention_heads=4,
                dim_head=8,
                dim_ff=48,
                num_hidden_layers=2,
                prompt_length=3,
                prompt_types=4,
                segment_types=3,
                position_bias_num_buckets=32,
            )
        )
    else:
        from test_blt_local_port import BltConfig, BltForCausalLM, tiny

        model = BltForCausalLM(BltConfig(**tiny()))
    model.eval()
    call = resolve_dispatch_model(model)
    assert call.replay_prefix == (family == "blt")
    assert call.full_prefill == (family not in {"blt", "chatglm"})
    ids = torch.tensor([[4, 5, 6, 7, 8, 9, 3, 4], [5, 4, 6, 7, 9, 3, 4, 2]])
    rows = [_Request(row.tolist(), 1, frozenset()) for row in ids]
    states = [None, None]
    for start, stop in [(0, 5), (5, 6), (6, 7), (7, 8)]:
        order = [1, 0] if stop % 2 else [0, 1]
        for row in rows:
            row.position = start
            while len(row.pages) * 2 < stop:
                row.pages.append(_Page())
        cache = _BatchCache([rows[j] for j in order], 2, getattr(model.config, "num_hidden_layers", 0))
        actual = call(
            ids[order, :stop] if call.replay_prefix else ids[order, start:stop],
            cache=cache,
            use_cache=True,
            attention_mask=torch.ones_like(ids[order, :stop]),
        )
        for i, j in enumerate(order):
            row = ids[j : j + 1]
            if family == "xlnet":
                output = model(**model.prepare_inputs_for_generation(row[:, :stop], mems=states[j], use_mems=True))
                states[j] = output.mems
            elif family == "blt":
                output = model(input_ids=row[:, :stop], use_cache=False)
            else:
                tokens = row[:, :stop] if family == "cpmant" else row[:, start:stop]
                output = model(input_ids=tokens, cache=states[j], use_cache=True)
                states[j] = output.cache
            torch.testing.assert_close(actual.logits[i, -1], output.logits[0, -1], rtol=5e-5, atol=8e-6)


@pytest.mark.parametrize("family", ["qwen2_5_omni", "qwen3_omni_moe", "ovis2_6_moe", "ovis2_6_next"])
@torch.inference_mode()
def test_text_only_composite_uses_its_token_head(family):
    from eager_ssm_kernels import eager_torch_ssm_kernels

    if family.startswith("ovis"):
        from test_ovis2_6_moe_local_port import CASES, build

        model = build(*CASES[int(family.endswith("next"))], convert=False)
        decoder = model.llm
    else:
        import json
        from importlib import import_module
        from pathlib import Path

        spec = json.loads((Path(__file__).parent / "fixtures/ports/native_parity" / f"{family}.json").read_text())
        base = f"gptqmodel.models.ports.native.{family}."
        prefix = "Qwen2_5Omni" if family == "qwen2_5_omni" else "Qwen3OmniMoe"
        config = getattr(import_module(base + spec["config_module"]), prefix + "Config")(
            enable_audio_output=False, thinker_config=spec["config"]
        )
        model = getattr(import_module(base + spec["model_classes"][0][0]), prefix + "ForConditionalGeneration")(
            config
        ).eval()
        decoder = model.thinker
    call = resolve_dispatch_model(model)
    assert call.model is decoder
    ids = torch.tensor([[4, 5, 8], [3, 9, 2]])
    rows = [_Request(row.tolist(), 1, frozenset(), pages=[_Page()]) for row in ids]
    with eager_torch_ssm_kernels():
        for pos in range(3):
            for row in rows:
                row.position = pos
            cache = _BatchCache(rows, 4, decoder.config.get_text_config().num_hidden_layers)
            output = call(
                ids[:, pos : pos + 1], cache=cache, attention_mask=torch.ones_like(ids[:, : pos + 1]), use_cache=True
            )
            expected = decoder(
                input_ids=ids[:, : pos + 1], attention_mask=torch.ones_like(ids[:, : pos + 1]), use_cache=False
            )
            torch.testing.assert_close(output.logits[:, -1], expected.logits[:, -1], rtol=5e-5, atol=8e-6)


@pytest.mark.parametrize("family", ["minimax", "locateanything-qwen2", "locateanything-qwen3"])
@torch.inference_mode()
def test_original_minimax_and_localization_decoder(family):
    if family == "minimax":
        from test_minimax_m2_local_port import tiny_model

        model = tiny_model("minimax")
    else:
        from test_locateanything_cleanroom_fixtures import load

        model = load("qwen3_bias" if family.endswith("3") else "qwen2_gqa", "eager")
    call = resolve_dispatch_model(model)
    ids = torch.tensor([[1, 4, 6], [1, 5, 7]])
    rows = [_Request(row.tolist(), 1, frozenset(), pages=[_Page()]) for row in ids]
    for pos in range(3):
        for row in rows:
            row.position = pos
        cache = _BatchCache(rows, 4, model.config.get_text_config().num_hidden_layers)
        actual = call(
            ids[:, pos : pos + 1], cache=cache, attention_mask=torch.ones_like(ids[:, : pos + 1]), use_cache=True
        )
        expected = model(
            input_ids=ids[:, : pos + 1], attention_mask=torch.ones_like(ids[:, : pos + 1]), use_cache=False
        )
        torch.testing.assert_close(actual.logits[:, -1], expected.logits[:, -1], atol=8e-6, rtol=5e-5)


@pytest.mark.parametrize(("family", "kind"), [("llama", "dynamic"), ("llama", "longrope"), ("mobilellm", "dynamic")])
@torch.inference_mode()
def test_dynamic_rotary_full_prefill_and_frequency_state_are_request_local(family, kind):
    from copy import deepcopy

    from gptqmodel.models.base import BaseQModel
    from gptqmodel.models.ports.mobilellm import MobileLLMConfig, MobileLLMForCausalLM
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM

    config_type, model_type = (
        (LlamaConfig, LlamaForCausalLM) if family == "llama" else (MobileLLMConfig, MobileLLMForCausalLM)
    )
    parameters = {"rope_type": kind, "factor": 8.0, "rope_theta": 100.0}
    if kind == "longrope":
        parameters.update(original_max_position_embeddings=4, short_factor=[1.0] * 4, long_factor=[6.0] * 4)
    config = config_type(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4,
        rope_parameters=parameters,
        attn_implementation="eager",
    )
    model = model_type(config).eval()
    prompts = [[1, 9, 6, 5, 4, 3, 2, 7, 5], [1, 4, 3, 2, 8]]
    expected = []
    for tokens in prompts:
        oracle = deepcopy(model)
        ids = torch.tensor([tokens])
        cache = None
        steps = []
        for _ in range(3):
            output = oracle(input_ids=ids, cache=cache, use_cache=True)
            steps.append(output.logits[:, -1])
            ids = steps[-1].argmax(-1, keepdim=True)
            cache = output.cache
        expected.append(steps)
    observed = []

    def record(**kwargs):
        result = model(**kwargs)
        observed.append((kwargs["input_ids"].size(1), result.logits[:, -1]))
        return result

    dispatch = BaseQModel.continuous_dispatch(SimpleNamespace(model=model, forward=record), kv=KVCacheConfig(backend="paged", tokens_per_page=2, radix=RadixConfig()))
    rotary = model.model.rotary_emb if family == "llama" else model.model.layers[0].self_attn.rotary_emb
    saved = rotary.inv_freq
    original = saved.clone()
    dispatch.submit(0, prompts[0], max_new_tokens=3)
    received = dispatch.step()
    dispatch.submit(1, prompts[1], max_new_tokens=3)
    for _ in range(3):
        received += dispatch.step()
    counts = [0, 0]
    for (ident, token, _), (width, logits) in zip(received, observed, strict=True):
        assert width == (len(prompts[ident]) if counts[ident] == 0 else 1)
        torch.testing.assert_close(logits, expected[ident][counts[ident]], atol=1e-6, rtol=1e-5)
        assert logits.argmax().item() == token
        counts[ident] += 1
    assert counts == [3, 3]
    assert rotary.inv_freq is saved
    torch.testing.assert_close(saved, original, rtol=0, atol=0)
    if kind == "longrope":
        assert not hasattr(rotary, "long_inv_freq")
    assert rotary.max_seq_len_cached == 4 if family == "llama" else rotary._base == rotary.rope_theta
    assert not dispatch._prefix


@pytest.mark.parametrize("family", ["bart", "whisper"])
def test_encoder_inputs_cannot_authorize_out_of_range_decoder_tokens(family):
    from test_encoder_decoder_dispatch import _case

    from gptqmodel.models.base import BaseQModel

    model, sources = _case(family)
    scheduler = BaseQModel.continuous_dispatch(SimpleNamespace(model=model, forward=model))
    for bad in [-1, model.config.vocab_size]:
        with pytest.raises(ValueError, match="outside model vocabulary"):
            scheduler.submit("retry", [bad], max_new_tokens=1, processor_inputs=sources[0])
    scheduler.submit("retry", [1], max_new_tokens=1, processor_inputs=sources[0])
    assert scheduler.step()[0][2]


@torch.inference_mode()
def test_dynamic_rope_resets_at_original_context_limit():
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM

    torch.manual_seed(121)
    context_length = 16
    config = LlamaConfig(
        vocab_size=64, hidden_size=96, intermediate_size=192, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=context_length,
        rope_parameters={"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 4.0},
    )
    model = LlamaForCausalLM(config).eval()
    prompt = torch.randint(0, 64, (1, context_length))
    long_prompt = torch.randint(0, 64, (1, 96))
    rope = model.model.rotary_emb
    original_frequencies = rope.inv_freq.clone()
    expected = model(prompt, use_cache=False).logits
    model(long_prompt, use_cache=False)
    assert not torch.equal(rope.inv_freq, original_frequencies)

    actual = model(prompt, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(rope.inv_freq, original_frequencies, rtol=0, atol=0)
