# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=["plain", "sinks", "deci_nas"])
def packed(tmp_path_factory, request):
    from gptqmodel.models.ports.decilm.configuration_decilm import DeciLMConfig
    from gptqmodel.models.ports.decilm.modeling_decilm import DeciLMForCausalLM
    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("nas")
    dense = root / "dense"
    sinks = request.param == "sinks"
    blocks = [
        {"attention": {"no_op": True}, "ffn": {"no_op": True}},
        {"attention": {"no_op": True}, "ffn": {"ffn_mult": 2.0}},
        {"attention": {"n_heads_in_group": 4}, "ffn": {"no_op": True}},
        {"attention": {"replace_with_linear": True}, "ffn": {"replace_with_linear": True}},
        {
            "attention": {
                "n_heads_in_group": 2,
                "window_length": 4,
                **({"unshifted_sink": True, "num_sink_tokens": 2} if sinks else {}),
            },
            "ffn": {"ffn_mult": 6.5},
        },
        {
            "attention": {
                "n_heads_in_group": 1,
                **(
                    {"num_sink_tokens": 2, "window_length": 30, "use_prefill_window_in_sink_attention": True}
                    if sinks
                    else {}
                ),
            },
            "ffn": {"no_op": True},
        },
    ]
    config = DeciLMConfig(
        model_type="deci" if request.param == "deci_nas" else "nemotron-nas",
        vocab_size=96,
        hidden_size=64,
        num_hidden_layers=len(blocks),
        num_attention_heads=4,
        num_key_value_heads=None,
        intermediate_size=None,
        block_configs=blocks,
        max_position_embeddings=128,
        tie_word_embeddings=sinks,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(405)
        model = DeciLMForCausalLM(config).half().eval()
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.uniform_(0.5, 1.5)
        model.save(dense, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="24KB")))
    save_tokenizer(dense)
    modes = {"plain": "convert", "sinks": "convert_gptq_v2", "deci_nas": "calibrate_gptq_v2"}
    return convert_sharded(dense, root / "packed", modes[request.param])


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_nas_packed_and_paged(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)


def test_nas_cache_failure_preserves_history(packed):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed, device="cpu")
    if not model.has_sinks:
        with torch.inference_mode():
            cache = model(torch.tensor([[3, 5]]), use_cache=True).cache
            assert cache.get_seq_length() == 2
            assert set(cache.layers) == {2, 4, 5}
        return
    prompt = torch.arange(28)[None]
    with torch.inference_mode():
        cache = model(prompt, use_cache=True).cache
        reference = model(prompt, use_cache=True).cache
        with pytest.raises(ValueError, match="continuation chunks"):
            model(torch.arange(28)[None], cache=cache, use_cache=True)
        assert cache.get_seq_length() == 28
        ids = torch.tensor([[29, 30]])
        result = model(ids, cache=cache, use_cache=True)
        expected = model(ids, cache=reference, use_cache=True)
        torch.testing.assert_close(result.logits, expected.logits, atol=0, rtol=0)
        assert result.cache is cache
        assert cache.sinks[5][0].size(-2) == 30


def test_nas_padding_and_additive_masks(packed):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint

    standalone = load_checkpoint(packed, device="cpu")
    native = GPTQModel.load(
        str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    ).model.eval()
    with torch.inference_mode():
        for mode in ("padding", "additive"):
            caches = [None, None]
            ids = torch.arange(36)[None]
            for start, end in ((0, 28), (28, 31), (31, 36)):
                mask = torch.ones(1, end, dtype=torch.long)
                mask[:, 4:6] = 0
                if mode == "additive":
                    mask = torch.zeros_like(mask, dtype=torch.float16).masked_fill_(~mask.bool(), -1000)
                    mask = mask[:, None, None, :].expand(1, 1, end - start, end)
                logits = []
                for i, model in enumerate((native, standalone)):
                    output = model(ids[:, start:end], cache=caches[i], attention_mask=mask, use_cache=True)
                    logits.append(output.logits)
                    caches[i] = output.cache
                torch.testing.assert_close(logits[0], logits[1], atol=1e-3, rtol=2e-3)
