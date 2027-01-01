# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import Kolibri1_1Config as ReferenceConfig
from transformers import Kolibri1_1ForCausalLM as ReferenceModel

from gptqmodel import OffloadConfig
from gptqmodel.models.definitions.kolibri1_1 import Kolibri1_1QModel
from gptqmodel.models.ports.kolibri1_1 import Kolibri1_1Config


def tiny():
    return {
        "vocab_size": 48,
        "hidden_size": 32,
        "head_dim": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 4,
        "sliding_window": 4,
        "num_experts": 3,
        "num_experts_per_tok": 2,
        "shared_expert_intermediate_size": 16,
        "mlp_only_intermediate_size": 32,
        "moe_intermediate_size": 16,
        "index_topk": 2,
        "index_pool_size": 4,
        "index_compression": 2,
        "index_num_heads": 1,
        "index_num_sink_tokens": 1,
        "index_num_local_tokens": 1,
        "mlp_only_layers": [0],
        "kv_source_layers": [0, 1, 2, 1],
        "index_layers": [1],
        "pad_token_id": 0,
        "layer_types": ["sliding_attention", "indexed_attention", "sliding_attention", "indexed_attention"],
    }


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_shared_sparse_kv_prefill_cached_decoding_and_reload(tmp_path, backend, dtype):
    torch.manual_seed(1447)
    reference = ReferenceModel._from_config(ReferenceConfig(**tiny()), dtype=dtype, attn_implementation=backend).eval()
    port = Kolibri1_1QModel.loader.build(
        Kolibri1_1Config(**tiny()), dtype=dtype, attn_implementation=backend
    ).eval()
    port.load_state_dict(
        {Kolibri1_1QModel.checkpoint_key_for_load(name): value for name, value in reference.state_dict().items()},
        strict=True,
    )
    port.save(tmp_path)
    restored = Kolibri1_1QModel.loader.load(tmp_path, dtype=dtype, attn_implementation=backend).eval()
    ids = torch.tensor([[0, 0, 4, 6, 8, 4, 3, 7, 9, 4, 8], [2, 1, 4, 6, 8, 4, 3, 7, 9, 4, 8]])
    reference_cache = local_cache = None
    with torch.inference_mode():
        for start, stop in [(0, 7), (7, 9), (9, 11)]:
            kw = {
                "attention_mask": ids[:, :stop].ne(0),
                "output_attentions": backend == "eager",
                "output_router_logits": True,
            }
            expected = reference(ids[:, start:stop], cache=reference_cache, **kw)
            actual = restored(ids[:, start:stop], cache=local_cache, **kw)
            tol = 5e-6 if dtype == torch.float32 else 0.01
            torch.testing.assert_close(actual.logits, expected.logits, rtol=tol, atol=tol)
            if backend == "eager":
                torch.testing.assert_close(actual.attentions[1].bool(), expected.attentions[1].bool())
            assert len(actual.router_logits) == len(expected.router_logits) == 3
            reference_cache, local_cache = expected.cache, actual.cache
            assert local_cache.get_seq_length() == stop
        torch.testing.assert_close(
            restored.generate(ids, attention_mask=ids.ne(0), max_new_tokens=3),
            reference.generate(ids, attention_mask=ids.ne(0), max_new_tokens=3),
        )


@pytest.mark.parametrize("offload", [False, True])
def test_public_quantization_replays_producer_and_pool(tmp_path, offload):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig

    source = tmp_path / "source"
    cfg = Kolibri1_1Config(**{**tiny(), "num_experts_per_tok": 3})
    m = Kolibri1_1QModel.loader.build(cfg).eval()
    m.save(source)
    vocab = {"<pad>": 0, **{str(i): i for i in range(1, cfg.vocab_size)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>").save_pretrained(source)
    quant = AWQConfig(
        placement=PlacementConfig(device="cpu"),
        group_size=16,
        fallback=None,
        offload=OffloadConfig(enabled=offload, path=str(tmp_path / 'offload')),
    )
    loaded = GPTQModel.load(str(source), quantization=quant, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16))
    ids = torch.tensor([[2, 3, 4, 5, 6, 7]])
    loaded.quantize(
        CalibrationConfig(
            dataset=[{"input_ids": ids, "attention_mask": torch.ones_like(ids)}], batch_size=1, min_length=1
        ),
        backend=BACKEND.TORCH,
    )
    assert isinstance(loaded.model.model.layers[3].self_attn.q, AwqTorchLinear)
    assert not hasattr(loaded.model.model.layers[3].self_attn, "k")
    assert isinstance(loaded.model.model.layers[0].mlp.down, AwqTorchLinear)
    assert isinstance(loaded.model.model.layers[1].mlp.experts[0].down, AwqTorchLinear)
    packed_names = {key for key, module in loaded.model.named_modules() if isinstance(module, AwqTorchLinear)}
    expected_names = set()
    for i in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{i}."
        projected = ["q", "out"]
        if cfg.kv_source_layers[i] == i:
            projected.extend(["k", "v"])
        expected_names.update(prefix + "self_attn." + name for name in projected)
        mlps = (
            ["mlp"]
            if i in cfg.mlp_only_layers
            else ["mlp.shared_experts", *(f"mlp.experts.{j}" for j in range(cfg.num_experts))]
        )
        expected_names.update(
            prefix + mlp + "." + name for mlp in mlps for name in ["up", "down", "gate"]
        )
    assert packed_names == expected_names
    expected = loaded.model(ids).logits
    loaded.save(str(tmp_path / "packed"))
    reloaded = GPTQModel.load(str(tmp_path / "packed"), backend=BACKEND.AWQ_TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))
    torch.testing.assert_close(reloaded.model(ids).logits, expected, rtol=0, atol=0)


def test_chunked_indexer_keeps_query_specific_pool(monkeypatch):
    from gptqmodel.models.ports.kolibri1_1 import modeling

    cfg = Kolibri1_1Config(**tiny())
    model = Kolibri1_1QModel.loader.build(cfg, attn_implementation="eager").eval()
    ids = torch.tensor([[3, 2, 1, 6, 7, 1, 4, 8]])
    with torch.no_grad():
        reference = model(ids, output_attentions=True)
        monkeypatch.setattr(modeling, "_MAX_INDEX_LOGITS", 1)
        chunked = model(ids, output_attentions=True)
    for full, rows in zip(reference.attentions, chunked.attentions, strict=True):
        torch.testing.assert_close(rows, full)
    torch.testing.assert_close(chunked.logits, reference.logits)


def test_release_metadata_and_multilingual_tokenizer():
    from transformers import AutoTokenizer

    repo = "Aleph-Alpha/Kolibri-1.1"
    revision = "bfc33150d363f55a86cd4f0f7f79711deb9e0361"
    ref_config = ReferenceConfig.from_pretrained(repo, revision=revision)
    port_config = Kolibri1_1QModel.loader.load_config(repo, revision=revision)
    with torch.device("meta"):
        reference = ReferenceModel(ref_config)
        local = Kolibri1_1QModel.loader.build(port_config)
    shapes = {name: value.shape for name, value in local.state_dict().items()}
    reference_shapes = {
        Kolibri1_1QModel.checkpoint_key_for_load(name): value.shape
        for name, value in reference.state_dict().items()
    }
    assert shapes == reference_shapes
    assert len(shapes) == 827
    tokenizer = Kolibri1_1QModel.loader.load_tokenizer(repo, revision=revision)
    oracle = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=False)
    texts = ["Hallo, Welt!", "🤝שלום\n", "die frühe Eröffnung"]
    assert tokenizer(texts).input_ids == oracle(texts).input_ids



def test_default_config_meta_builds_without_external_checkpoint():
    with torch.device("meta"):
        model = Kolibri1_1QModel.loader.build(Kolibri1_1Config())
    assert model.model.token_embedding.padding_idx is None
    assert len(model.model.layers) == 50


def test_checkpoint_key_hooks_keep_runtime_names_canonical():
    """Released spellings are translated at the checkpoint boundary, not in the model."""
    load = Kolibri1_1QModel.checkpoint_key_for_load
    save = Kolibri1_1QModel.checkpoint_key_for_save
    cases = {
        "model.embed_tokens.weight": "model.token_embedding.weight",
        "model.layers.0.self_attn.q_proj.weight": "model.layers.0.self_attn.q.weight",
        "model.layers.0.self_attn.o_proj.weight": "model.layers.0.self_attn.out.weight",
        "model.layers.0.mlp.gate_proj.weight": "model.layers.0.mlp.gate.weight",
        "model.layers.3.mlp.experts.7.up_proj.weight": "model.layers.3.mlp.experts.7.up.weight",
        "model.layers.3.mlp.gate.weight": "model.layers.3.mlp.router.weight",
        "model.layers.3.moe.router.expert_bias": "model.layers.3.mlp.router.e_score_correction_bias",
        "model.layers.3.post_attn_norm.weight": "model.layers.3.post_self_attn_layernorm.weight",
        "model.layers.3.post_ffn_norm.weight": "model.layers.3.post_mlp_layernorm.weight",
    }
    for released, canonical in cases.items():
        assert load(released) == canonical
        assert save(canonical) == released

    with torch.device("meta"):
        model = Kolibri1_1QModel.loader.build(Kolibri1_1Config())
    for name in model.state_dict():
        assert load(save(name)) == name
