# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast

from gptqmodel import GPTQModel
from gptqmodel.models.definitions.ernie5_5 import Ernie5_5QModel
from gptqmodel.models.ports.ernie5_5 import gptq as ernie_gptq
from gptqmodel.models.ports.ernie5_5.configuration import Ernie5_5Config
from gptqmodel.models.ports.ernie5_5.gptq import ErnieGPTQLinear, quantizable_path
from gptqmodel.models.ports.ernie5_5.modeling import Ernie5_5ForCausalLM
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import AWQConfig, CalibrationConfig, QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.weight_loader import Placement
from gptqmodel_torch.ernie5_5.attention import (
    ErnieCache,
    ErnieCompressor,
    ErnieHcaAttention,
    ErnieIndexer,
    ErnieMlaAttention,
    ErnieRotary,
    HcaState,
    MlaState,
    interleaved_rotate,
    neox_rotate,
)
from gptqmodel_torch.ernie5_5.backbone import ErnieDraftCache
from gptqmodel_torch.ernie5_5.layers import (
    ErnieHyperConnection,
    ErnieLatentMoE,
    ErnieMHCCollapse,
    ErnieOutputHead,
    ErniePackedLinear,
    ErnieRMSNorm,
    ErnieRouter,
    fp8_roundtrip,
    multimax,
    situ,
)
from tests.accelerator_gates import requires_nvidia_cuda


def _tiny_release_config():
    return {
        "architectures": ["Ernie5_5_MoeForCausalLM"],
        "model_type": "ernie5_5_moe",
        "dtype": "bfloat16",
        "torch_dtype": "bfloat16",
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 32,
        "moe_intermediate_size": 32,
        "moe_latent_size": 32,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "o_groups": 2,
        "o_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "qk_pos_emb_head_dim": 16,
        "v_head_dim": 32,
        "hybrid_mla_num_attention_heads": 4,
        "hybrid_mla_num_key_value_heads": 4,
        "hybrid_mla_q_lora_rank": 32,
        "hybrid_mla_kv_lora_rank": 32,
        "hybrid_mla_qk_nope_head_dim": 16,
        "hybrid_mla_qk_rope_head_dim": 16,
        "hybrid_mla_v_head_dim": 16,
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": 2,
        "sliding_window": 4,
        "compress_ratios": [128, -2, 128],
        "compress_rope_theta": 160000.0,
        "rope_theta": 8000000.0,
        "rope_scaling": {
            "type": "yarn",
            "factor": 16,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 65536,
        },
        "rms_norm_eps": 1e-6,
        "n_routed_experts": 3,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "hc_mult": 2,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 4,
        "dspark_target_layer_ids": [1, 2],
        "dspark_block_size": 3,
        "dspark_noise_token_id": 5,
        "dspark_markov_rank": 8,
        "dspark_n_routed_experts": 3,
        "dspark_num_experts_per_tok": 2,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "expert_dtype": "mxfp4",
            "scale_fmt": "ue8m0",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        },
    }


def _tiny_quantizable_paths():
    paths = set()
    paths.update(
        f"layers.0.self_attn.{name}"
        for name in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
    )
    paths.update(f"layers.0.mlp.{name}" for name in ("gate", "up", "down"))
    paths.update(
        f"layers.1.self_attn.{name}"
        for name in ("wq_a", "wq_b", "wkv_a", "wkv_b", "wo_b")
    )
    paths.update(f"layers.2.self_attn.{name}" for name in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"))
    for layer in (1, 2):
        paths.update(
            f"layers.{layer}.mlp.{name}"
            for name in ("fc1_latent_proj", "fc2_latent_proj")
        )
        for expert in range(3):
            paths.update(
                f"layers.{layer}.mlp.experts.{expert}.{name}"
                for name in ("gate", "up", "down")
            )
        paths.update(
            f"layers.{layer}.mlp.shared_experts.{name}"
            for name in ("gate", "up", "down")
        )
    return frozenset(paths)


_TINY_QUANTIZABLE_PATHS = _tiny_quantizable_paths()
_TINY_UNROUTED_EXPERT_PATHS = frozenset(
    f"layers.{layer}.mlp.experts.2.{name}"
    for layer in (1, 2)
    for name in ("gate", "up", "down")
)


def _e8m0_ones(shape):
    return torch.full(shape, 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)


def _fp8_pair(tensors, weight_name, scale_name, rows, cols, generator):
    tensors[weight_name] = (torch.randn((rows, cols), generator=generator) * 0.25).to(torch.float8_e4m3fn)
    tensors[scale_name] = _e8m0_ones(((rows + 127) // 128, (cols + 127) // 128))


def _mxfp4_pair(tensors, weight_name, scale_name, rows, cols, generator):
    tensors[weight_name] = torch.randint(
        0, 256, (rows, cols // 2), generator=generator, dtype=torch.int64,
    ).to(torch.uint8)
    tensors[scale_name] = _e8m0_ones((rows, cols // 32))


def _bf16(tensors, name, shape, generator, *, value=0.04):
    tensors[name] = (torch.randn(shape, generator=generator) * value).to(torch.bfloat16)


def _fp32(tensors, name, shape, generator=None, *, fill=None):
    if fill is not None:
        tensors[name] = torch.full(shape, fill, dtype=torch.float32)
    else:
        tensors[name] = torch.randn(shape, generator=generator) * 0.04


def _routing_weights(tensors, prefix, experts, hidden):
    weight = torch.zeros((experts, hidden), dtype=torch.bfloat16)
    weight[0].fill_(5.0)
    weight[1].fill_(4.0)
    if experts > 2:
        weight[2:].fill_(-5.0)
    tensors[prefix + ".gate.weight"] = weight
    tensors[prefix + ".gate.weight_1"] = torch.zeros((experts, hidden), dtype=torch.bfloat16)


def _add_hyper_connection(tensors, prefix, streams, hidden):
    mixes = streams * (streams + 2)
    tensors[prefix + ".mapping_proj.weight"] = torch.randn((streams * hidden, mixes)) * 0.04
    tensors[prefix + ".bias"] = torch.zeros(mixes, dtype=torch.float32)
    for name, value in (
        ("alpha_pre", 0.75),
        ("alpha_post", 1.25),
        ("alpha_res", 1.75),
    ):
        tensors[prefix + "." + name] = torch.tensor([value], dtype=torch.float32)


def _add_hca_attention(tensors, prefix, config, generator, *, compressor):
    hidden = config["hidden_size"]
    q_lora = config["q_lora_rank"]
    head_dim = config["head_dim"]
    heads = config["num_attention_heads"]
    groups = config["o_groups"]
    o_lora = config["o_lora_rank"]
    _bf16(tensors, prefix + ".q_layernorm.weight", (q_lora,), generator, value=0.01)
    _bf16(tensors, prefix + ".kv_layernorm.weight", (head_dim,), generator, value=0.01)
    _fp8_pair(
        tensors, prefix + ".linear_q_down_proj.weight",
        prefix + ".linear_q_down_proj.weight_scale_inv", q_lora, hidden, generator,
    )
    _fp8_pair(
        tensors, prefix + ".linear_q_up_proj.weight",
        prefix + ".linear_q_up_proj.weight_scale_inv", heads * head_dim, q_lora, generator,
    )
    _fp8_pair(
        tensors, prefix + ".gate_proj.weight", prefix + ".gate_proj.weight_scale_inv",
        groups * o_lora, q_lora, generator,
    )
    _fp8_pair(
        tensors, prefix + ".linear_kv_proj.weight", prefix + ".linear_kv_proj.weight_scale_inv",
        head_dim, hidden, generator,
    )
    _fp8_pair(
        tensors, prefix + ".linear_o_group_proj", prefix + ".linear_o_group_proj_scale_inv",
        groups * o_lora, head_dim * heads // groups, generator,
    )
    _fp8_pair(
        tensors, prefix + ".o_proj.weight", prefix + ".o_proj.weight_scale_inv",
        hidden, groups * o_lora, generator,
    )
    _bf16(tensors, prefix + ".vha_postmix_U", (heads, heads // 4), generator, value=0.02)
    _bf16(tensors, prefix + ".vha_postmix_V", (heads, heads // 4), generator, value=0.02)
    tensors[prefix + ".core_attention.attn_sink"] = torch.zeros(heads, dtype=torch.float32)
    if compressor:
        _bf16(tensors, prefix + ".core_attention.compressor.linear_wkv.weight", (head_dim, hidden), generator)
        _bf16(tensors, prefix + ".core_attention.compressor.linear_wgate.weight", (head_dim, hidden), generator)
        tensors[prefix + ".core_attention.compressor.ape"] = torch.randn((128, head_dim)) * 0.02
        tensors[prefix + ".core_attention.compressor.norm.weight"] = torch.ones(
            head_dim, dtype=torch.float32,
        )


def _add_mla_attention(tensors, prefix, config, generator):
    hidden = config["hidden_size"]
    q_lora = config["hybrid_mla_q_lora_rank"]
    kv_lora = config["hybrid_mla_kv_lora_rank"]
    heads = config["hybrid_mla_num_attention_heads"]
    nope = config["hybrid_mla_qk_nope_head_dim"]
    rope = config["hybrid_mla_qk_rope_head_dim"]
    value = config["hybrid_mla_v_head_dim"]
    index_heads = config["index_n_heads"]
    index_dim = config["index_head_dim"]
    _bf16(tensors, prefix + ".q_a_layernorm.weight", (q_lora,), generator, value=0.01)
    _bf16(tensors, prefix + ".kv_a_layernorm.weight", (kv_lora,), generator, value=0.01)
    _fp8_pair(
        tensors, prefix + ".q_a_proj.weight", prefix + ".q_a_proj.weight_scale_inv",
        q_lora, hidden, generator,
    )
    _fp8_pair(
        tensors, prefix + ".q_b_proj.weight", prefix + ".q_b_proj.weight_scale_inv",
        heads * (nope + rope), q_lora, generator,
    )
    _fp8_pair(
        tensors, prefix + ".kv_a_proj_with_mqa.weight",
        prefix + ".kv_a_proj_with_mqa.weight_scale_inv", kv_lora + rope, hidden, generator,
    )
    _fp8_pair(
        tensors, prefix + ".kv_b_proj.weight", prefix + ".kv_b_proj.weight_scale_inv",
        heads * (nope + value), kv_lora, generator,
    )
    _fp8_pair(
        tensors, prefix + ".o_proj.weight", prefix + ".o_proj.weight_scale_inv",
        hidden, heads * value, generator,
    )
    _fp8_pair(
        tensors, prefix + ".gate_proj.weight", prefix + ".gate_proj.weight_scale_inv",
        heads * value, q_lora, generator,
    )
    _bf16(tensors, prefix + ".vha_postmix_U", (heads, heads // 4), generator, value=0.02)
    _bf16(tensors, prefix + ".vha_postmix_V", (heads, heads // 4), generator, value=0.02)
    tensors[prefix + ".core_attention.softmax_offset"] = torch.zeros(heads, dtype=torch.float32)
    indexer = prefix + ".core_attention.indexer"
    _fp8_pair(
        tensors, indexer + ".wq_b.weight", indexer + ".wq_b.weight_scale_inv",
        index_heads * index_dim, q_lora, generator,
    )
    _bf16(tensors, indexer + ".wk.weight", (index_dim, hidden), generator)
    _bf16(tensors, indexer + ".weights_proj.weight", (index_heads, hidden), generator)
    _bf16(tensors, indexer + ".k_norm.weight", (index_dim,), generator, value=0.01)
    _bf16(tensors, indexer + ".k_norm.bias", (index_dim,), generator, value=0.01)


def _add_moe(tensors, prefix, config, generator):
    hidden = config["hidden_size"]
    latent = config["moe_latent_size"]
    intermediate = config["moe_intermediate_size"]
    experts = config["n_routed_experts"]
    _fp8_pair(
        tensors, prefix + ".fc1_latent_proj.weight", prefix + ".fc1_latent_proj.weight_scale_inv",
        latent, hidden, generator,
    )
    _fp8_pair(
        tensors, prefix + ".fc2_latent_proj.weight", prefix + ".fc2_latent_proj.weight_scale_inv",
        hidden, latent, generator,
    )
    _bf16(tensors, prefix + ".latent_norm.weight", (latent,), generator, value=0.01)
    _routing_weights(tensors, prefix, experts, hidden)
    scales = torch.ones(experts, dtype=torch.float32)
    scales[0] = 0.5
    scales[1] = 1.25
    if experts > 2:
        scales[2:] = 2.0
    tensors[prefix + ".gate.routed_scaling_factor_param"] = scales
    tensors[prefix + ".e_score_correction_bias"] = torch.zeros(experts, dtype=torch.float32)
    shared = prefix + ".shared_experts"
    _fp8_pair(
        tensors, shared + ".w1.weight", shared + ".w1.weight_scale_inv",
        intermediate, hidden, generator,
    )
    _fp8_pair(
        tensors, shared + ".w3.weight", shared + ".w3.weight_scale_inv",
        intermediate, hidden, generator,
    )
    _fp8_pair(
        tensors, shared + ".w2.weight", shared + ".w2.weight_scale_inv",
        hidden, intermediate, generator,
    )
    for expert in range(experts):
        expert_prefix = f"{prefix}.experts.{expert}"
        _mxfp4_pair(
            tensors, expert_prefix + ".w1.weight", expert_prefix + ".w1.weight_scale_inv",
            intermediate, latent, generator,
        )
        _mxfp4_pair(
            tensors, expert_prefix + ".w3.weight", expert_prefix + ".w3.weight_scale_inv",
            intermediate, latent, generator,
        )
        _mxfp4_pair(
            tensors, expert_prefix + ".w2.weight", expert_prefix + ".w2.weight_scale_inv",
            hidden, intermediate, generator,
        )


def _write_tiny_checkpoint(root, *, o_groups=2):
    config = _tiny_release_config()
    config["o_groups"] = o_groups
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    generator = torch.Generator().manual_seed(20261224)
    tensors = {}
    hidden = config["hidden_size"]
    vocab = config["vocab_size"]
    streams = config["hc_mult"]
    target_layers = config["dspark_target_layer_ids"]
    _bf16(tensors, "model.embed_tokens.weight", (vocab, hidden), generator)
    _bf16(tensors, "lm_head.weight", (vocab, hidden), generator)
    _bf16(tensors, "model.norm.weight", (hidden,), generator, value=0.01)
    _fp32(tensors, "model.lm_head.multimax_ranges", (4,), fill=0.0)
    tensors["model.lm_head.multimax_ranges"] = torch.tensor([-8.0, 8.0, -8.0, 8.0], dtype=torch.float32)
    tensors["model.lm_head.multimax_ts"] = torch.tensor([0.5, 0.25, 0.125, 0.75], dtype=torch.float32)
    tensors["model.mhc_contract.hc_head_fn"] = torch.randn((streams * hidden, streams)) * 0.04
    _fp32(tensors, "model.mhc_contract.hc_head_base", (streams,), fill=0.0)
    _fp32(tensors, "model.mhc_contract.hc_head_scale", (1,), fill=1.0)

    for layer, ratio in enumerate(config["compress_ratios"]):
        prefix = f"model.layers.{layer}"
        _bf16(tensors, prefix + ".input_layernorm.weight", (hidden,), generator, value=0.01)
        _bf16(tensors, prefix + ".post_attention_layernorm.weight", (hidden,), generator, value=0.01)
        _add_hyper_connection(tensors, prefix + ".self_attention_hyper_connection", streams, hidden)
        _add_hyper_connection(tensors, prefix + ".mlp_hyper_connection", streams, hidden)
        attention = prefix + ".self_attn"
        if ratio == -2:
            _add_mla_attention(tensors, attention, config, generator)
        else:
            _add_hca_attention(tensors, attention, config, generator, compressor=True)
        if layer < config["first_k_dense_replace"]:
            intermediate = config["intermediate_size"]
            _fp8_pair(
                tensors, prefix + ".mlp.gate_proj.weight", prefix + ".mlp.gate_proj.weight_scale_inv",
                intermediate, hidden, generator,
            )
            _fp8_pair(
                tensors, prefix + ".mlp.up_proj.weight", prefix + ".mlp.up_proj.weight_scale_inv",
                intermediate, hidden, generator,
            )
            _fp8_pair(
                tensors, prefix + ".mlp.down_proj.weight", prefix + ".mlp.down_proj.weight_scale_inv",
                hidden, intermediate, generator,
            )
        else:
            _add_moe(tensors, prefix + ".block_sparse_moe", config, generator)

    feature_width = hidden * len(target_layers)
    _fp8_pair(
        tensors, "model.mtp.feature_projection.weight", "model.mtp.feature_projection.weight_scale_inv",
        hidden, feature_width, generator,
    )
    _bf16(tensors, "model.mtp.feature_norm.weight", (hidden,), generator, value=0.01)
    tensors["model.mtp.mhc_contract.hc_head_fn"] = torch.randn((streams * hidden, streams)) * 0.04
    _fp32(tensors, "model.mtp.mhc_contract.hc_head_base", (streams,), fill=0.0)
    _fp32(tensors, "model.mtp.mhc_contract.hc_head_scale", (1,), fill=1.0)
    _bf16(tensors, "model.mtp.norm.weight", (hidden,), generator, value=0.01)
    rank = config["dspark_markov_rank"]
    _bf16(tensors, "model.mtp.markov_head.markov_w1.weight", (rank, vocab), generator)
    _bf16(tensors, "model.mtp.markov_head.markov_w2.weight", (vocab, rank), generator)
    tensors["model.mtp.confidence_head.projection.weight"] = (
        torch.randn((1, hidden + rank)) * 0.04
    ).to(torch.float32)

    for stage in range(len(target_layers)):
        prefix = f"model.mtp.{stage}"
        _bf16(tensors, prefix + ".input_layernorm.weight", (hidden,), generator, value=0.01)
        _bf16(tensors, prefix + ".post_attention_layernorm.weight", (hidden,), generator, value=0.01)
        _add_hyper_connection(tensors, prefix + ".self_attention_hyper_connection", streams, hidden)
        _add_hyper_connection(tensors, prefix + ".mlp_hyper_connection", streams, hidden)
        _add_hca_attention(tensors, prefix + ".self_attn", config, generator, compressor=False)
        _add_moe(tensors, prefix + ".block_sparse_moe", config, generator)

    draft_names = [name for name in tensors if name.startswith("model.mtp.")]
    split_names = [
        "model.layers.1.self_attn.kv_b_proj.weight_scale_inv",
        "model.layers.0.self_attn.linear_o_group_proj_scale_inv",
    ]
    extra_names = set(draft_names + split_names)
    extra = {name: tensors[name] for name in extra_names}
    main = {name: tensor for name, tensor in tensors.items() if name not in extra_names}
    save_file(main, root / "main.safetensors")
    save_file(extra, root / "extra.safetensors")
    weight_map = {}
    for name in main:
        weight_map[name] = "main.safetensors"
    for name in extra:
        weight_map[name] = "extra.safetensors"
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}, indent=2), encoding="utf-8",
    )

    vocabulary = {"<s>": 0, "</s>": 1, "<pad>": 2, "<unk>": 3}
    vocabulary.update({f"t{index}": index for index in range(4, vocab)})
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    ).save_pretrained(root)
    return root


@pytest.fixture
def ernie_checkpoint(tmp_path):
    return _write_tiny_checkpoint(tmp_path)


@pytest.fixture
def ernie_model(ernie_checkpoint):
    return GPTQModel.load(ernie_checkpoint, device="cpu")


def test_ernie55_config_schedule_and_release_roundtrip(tmp_path):
    config = Ernie5_5Config()
    assert config.layers_hidden == 43
    assert config.experts == 512
    assert config.experts_per_token == 10
    assert config.mla_layer_ids == (7, 14, 21, 28, 35, 42)
    assert len(config.compress_ratios) == 43
    assert config.compress_ratios[7] == -2
    assert config.compress_ratios[42] == -2
    assert config.compress_rope_parameters["rope_theta"] == 160000.0
    assert config.compress_rope_parameters["factor"] == 16.0
    payload = config.to_dict()
    assert payload["n_routed_experts"] == 512
    assert payload["hybrid_mla_num_attention_heads"] == 64
    assert "experts" not in payload
    config.save_pretrained(tmp_path)
    restored = Ernie5_5Config.from_pretrained(tmp_path)
    assert restored.to_dict()["compress_ratios"] == config.to_dict()["compress_ratios"]
    assert restored.mla_layer_ids == config.mla_layer_ids

    tiny = Ernie5_5Config.from_dict(_tiny_release_config())
    assert tiny.layers_hidden == 3
    assert tiny.mla_layer_ids == (1,)
    assert tiny.rope_theta == 8000000.0
    assert tiny.compress_rope_theta == 160000.0
    assert tiny.dspark_target_layer_ids == [1, 2]

    aliased = Ernie5_5Config(n_routed_experts=3, num_experts_per_tok=2)
    assert aliased.experts == 3
    assert aliased.experts_per_token == 2
    with pytest.raises(ValueError, match="compression schedule"):
        Ernie5_5Config(num_hidden_layers=3, compress_ratios=[128, -2])
    with pytest.raises(ValueError, match="compression ratios"):
        Ernie5_5Config(num_hidden_layers=3, compress_ratios=[128, -2, 64])
    with pytest.raises(ValueError, match="top-k"):
        Ernie5_5Config(experts=3, experts_per_token=4)
    with pytest.raises(ValueError, match="power of two"):
        Ernie5_5Config(index_head_dim=12, mla_qk_rope_head_dim=8)
    with pytest.raises(ValueError, match="dSpark"):
        Ernie5_5Config(dspark_target_layer_ids=[1, 1])
    with pytest.raises(ValueError, match="contiguous"):
        Ernie5_5Config(num_hidden_layers=3, compress_ratios=[128, -2, 128], moe_layer_freq=2)
    with pytest.raises(ValueError, match="DSpark top-k"):
        Ernie5_5Config(
            dspark_target_layer_ids=[1],
            dspark_n_routed_experts=1,
            dspark_num_experts_per_tok=2,
        )
    with pytest.raises(ValueError, match="DSpark expert"):
        Ernie5_5Config(dspark_n_routed_experts=-1)
    with pytest.raises(ValueError, match="sigmoid router group"):
        Ernie5_5Config(moe_shared_expert_gate=True)
    with pytest.raises(ValueError, match="per-head QK norm"):
        Ernie5_5Config(use_vha_attention=False)
    with pytest.raises(ValueError, match="bundles its DSpark draft"):
        Ernie5_5Config(num_nextn_predict_layers=1)


def test_ernie55_public_load_and_module_plan(ernie_checkpoint, ernie_model):
    assert isinstance(ernie_model, Ernie5_5QModel)
    assert type(ernie_model.model) is Ernie5_5ForCausalLM
    assert type(ernie_model.model.config) is Ernie5_5Config
    assert ernie_model.model.tokenizer.pad_token_id == 0
    assert not ernie_model.quantized

    plan = ernie_model.module_plan()
    assert ernie_model.extract_layers_node() == ["layers"]
    assert ernie_model.lm_head == "lm_head"
    assert ernie_model.pre_lm_head_norm_module == "final_layernorm"
    assert plan.shared_expert_containers() == ("mlp.shared_experts",)
    assert plan.expert_root("mlp.experts.2.gate") == "mlp.experts.2"
    assert "!" not in plan.find("self_attn.wq_a").flags
    assert "!" in plan.find("self_attn.compressor.wkv").flags
    assert plan.find("self_attn.compressor.wkv.undeclared") is None

    model = ernie_model.model
    for layer in model.layers:
        for key, value in layer.state_dict().items():
            owner = key.rsplit(".", 1)[0]
            assert plan.find(owner) is not None, key
            assert not value.is_meta, key
    assert all(not value.is_meta for value in model.state_dict().values())
    assert len(model.mtp.layers) == 2
    assert model.layers[0].self_attn.compressor is not None
    assert not hasattr(model.layers[1].self_attn, "compressor")
    assert model.layers[1].self_attn.indexer is not None
    assert model.layers[2].self_attn.compressor is not None
    assert model.layers[0].self_attn.wq_a.weight.dtype == torch.float8_e4m3fn
    assert model.layers[0].self_attn.wo_a.weight.dtype == torch.float8_e4m3fn
    assert model.layers[1].mlp.experts[0].gate.weight.dtype == torch.int8
    assert len(model.layers) == 3


def test_ernie55_checkpoint_orientation_and_alpha_order(ernie_checkpoint, ernie_model):
    model = ernie_model.model
    mapping = _source_tensor(
        ernie_checkpoint,
        "model.layers.0.self_attention_hyper_connection.mapping_proj.weight",
    )
    bias = _source_tensor(ernie_checkpoint, "model.layers.0.self_attention_hyper_connection.bias")
    torch.testing.assert_close(model.layers[0].attn_hc.fn, mapping.t(), atol=0, rtol=0)
    torch.testing.assert_close(model.layers[0].attn_hc.base, bias, atol=0, rtol=0)
    alpha = torch.stack(
        [
            _source_tensor(
                ernie_checkpoint,
                f"model.layers.0.self_attention_hyper_connection.{slot}",
            )
            for slot in ("alpha_pre", "alpha_post", "alpha_res")
        ],
    ).squeeze(-1)
    torch.testing.assert_close(model.layers[0].attn_hc.scale, alpha, atol=0, rtol=0)

    head_fn = _source_tensor(ernie_checkpoint, "model.mhc_contract.hc_head_fn")
    torch.testing.assert_close(model.mhc_contract.fn, head_fn.t(), atol=0, rtol=0)
    draft_fn = _source_tensor(ernie_checkpoint, "model.mtp.mhc_contract.hc_head_fn")
    torch.testing.assert_close(model.mtp.mhc_contract.fn, draft_fn.t(), atol=0, rtol=0)


def test_ernie55_explicit_tokenizer_and_hostile_auto_map(ernie_checkpoint):
    checkpoint_tokenizer = PreTrainedTokenizerFast.from_pretrained(ernie_checkpoint)
    checkpoint_tokenizer.pad_token = "t20"
    config_path = ernie_checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["auto_map"] = {
        "AutoConfig": "missing.Config",
        "AutoModelForCausalLM": "missing.Model",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    model = GPTQModel.load(
        ernie_checkpoint, device="cpu", tokenizer=checkpoint_tokenizer, trust_remote_code=False,
    )
    assert type(model.model) is Ernie5_5ForCausalLM
    assert model.model.tokenizer.pad_token_id == 20


def test_ernie55_loads_release_tokenizer_metadata_without_checkpoint_code(ernie_checkpoint, tmp_path):
    config_path = ernie_checkpoint / "tokenizer_config.json"
    config = _read_json(config_path)
    config["tokenizer_class"] = "ErnieChatTokenizer"
    config["auto_map"] = {"AutoTokenizer": ["tokenization_ernie.ErnieChatTokenizer", None]}
    _write_json(config_path, config)
    (ernie_checkpoint / "tokenization_ernie.py").write_text(
        'raise AssertionError("checkpoint tokenizer code executed")\n', encoding="utf-8",
    )
    reference = Tokenizer.from_file(str(ernie_checkpoint / "tokenizer.json"))
    reference.pre_tokenizer = Whitespace()
    reference.save(str(ernie_checkpoint / "tokenizer.json"))
    text = "t4 t11 t9"
    expected_ids = reference.encode(text, add_special_tokens=False).ids
    assert expected_ids == [4, 11, 9]
    wrapped = GPTQModel.load(ernie_checkpoint, device="cpu")
    assert wrapped.tokenizer.encode(text, add_special_tokens=False) == expected_ids
    assert wrapped.tokenizer.pad_token_id == 0
    save_dir = tmp_path / "local-tokenizer"
    wrapped.save(save_dir)
    reloaded = GPTQModel.load(save_dir, device="cpu")
    assert reloaded.tokenizer.encode(text, add_special_tokens=False) == expected_ids


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _source_tensor(checkpoint, name):
    weight_map = _read_json(checkpoint / "model.safetensors.index.json")["weight_map"]
    with safe_open(checkpoint / weight_map[name], framework="pt") as handle:
        return handle.get_tensor(name)


def test_ernie55_missing_source_projection(ernie_checkpoint):
    index_path = ernie_checkpoint / "model.safetensors.index.json"
    index = _read_json(index_path)
    del index["weight_map"]["model.layers.0.self_attn.o_proj.weight"]
    _write_json(index_path, index)
    with pytest.raises(ValueError, match=r"Missing ERNIE checkpoint tensor"):
        GPTQModel.load(ernie_checkpoint, device="cpu")

    index = _read_json(index_path)
    index["weight_map"]["model.layers.0.self_attn.o_proj.weight"] = "main.safetensors"
    del index["weight_map"]["model.layers.0.self_attn.o_proj.weight_scale_inv"]
    _write_json(index_path, index)
    with pytest.raises(ValueError, match=r"Missing ERNIE checkpoint tensor"):
        GPTQModel.load(ernie_checkpoint, device="cpu")


def test_ernie55_duplicate_and_unexpected_keys(ernie_checkpoint):
    index_path = ernie_checkpoint / "model.safetensors.index.json"
    index = _read_json(index_path)
    index["weight_map"]["model.layers.0.self_attn.q_a_proj.weight"] = "main.safetensors"
    _write_json(index_path, index)
    with pytest.raises(
        ValueError,
        match=r"Duplicate ERNIE checkpoint tensor model\.layers\.0\.self_attn\.q_a_proj\.weight",
    ):
        GPTQModel.load(ernie_checkpoint, device="cpu")

    index = _read_json(index_path)
    index["weight_map"].pop("model.layers.0.self_attn.q_a_proj.weight")
    index["weight_map"]["layers.0.undeclared.weight"] = "main.safetensors"
    _write_json(index_path, index)
    with pytest.raises(
        ValueError,
        match=r"Unexpected ERNIE checkpoint tensor layers\.0\.undeclared\.weight",
    ):
        GPTQModel.load(ernie_checkpoint, device="cpu")


def test_ernie55_alpha_slots_must_be_complete(ernie_checkpoint):
    index_path = ernie_checkpoint / "model.safetensors.index.json"
    index = _read_json(index_path)
    del index["weight_map"]["model.layers.0.self_attention_hyper_connection.alpha_res"]
    _write_json(index_path, index)
    with pytest.raises(
        ValueError,
        match=r"hyper-connection scale .* must have pre, post, and residual entries",
    ):
        GPTQModel.load(ernie_checkpoint, device="cpu")


def test_ernie55_rejects_mixed_hyper_connection_scale_owners(ernie_checkpoint):
    index_path = ernie_checkpoint / "model.safetensors.index.json"
    index = _read_json(index_path)
    main_path = ernie_checkpoint / "main.safetensors"
    main = load_file(main_path)
    key = "layers.0.attn_hc.scale"
    main[key] = torch.tensor([2.0, 3.0, 4.0])
    save_file(main, main_path)
    for weight_map in (
        {key: main_path.name, **index["weight_map"]},
        {**index["weight_map"], key: main_path.name},
    ):
        _write_json(index_path, {**index, "weight_map": weight_map})
        with pytest.raises(ValueError, match="Duplicate ERNIE checkpoint tensor"):
            GPTQModel.load(ernie_checkpoint, device="cpu")


def test_ernie55_rejects_mismatched_shapes_and_scale_codes(ernie_checkpoint):
    main_path = ernie_checkpoint / "main.safetensors"
    main = load_file(main_path)
    main["model.norm.weight"] = torch.zeros(16, dtype=torch.bfloat16)
    save_file(main, main_path)
    with pytest.raises(ValueError, match=r"model\.norm\.weight has shape"):
        GPTQModel.load(ernie_checkpoint, device="cpu")

    main = load_file(main_path)
    main["model.norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
    main["model.layers.0.self_attn.linear_q_down_proj.weight"] = torch.zeros(
        (32, 32), dtype=torch.bfloat16,
    )
    save_file(main, main_path)
    with pytest.raises(ValueError, match=r"linear_q_down_proj\.weight has dtype"):
        GPTQModel.load(ernie_checkpoint, device="cpu")

    main = load_file(main_path)
    main["model.layers.0.self_attn.linear_q_down_proj.weight"] = (
        torch.zeros((32, 32), dtype=torch.float32).to(torch.float8_e4m3fn)
    )
    save_file(main, main_path)
    extra_path = ernie_checkpoint / "extra.safetensors"
    extra = load_file(extra_path)
    extra["model.layers.0.self_attn.linear_o_group_proj_scale_inv"] = torch.full(
        (1, 1), 255, dtype=torch.uint8,
    )
    save_file(extra, extra_path)
    with pytest.raises(ValueError, match="E8M0 NaN"):
        GPTQModel.load(ernie_checkpoint, device="cpu")


def test_ernie55_rejects_unsupported_source_quantization(ernie_checkpoint):
    config_path = ernie_checkpoint / "config.json"
    config = _read_json(config_path)
    config["quantization_config"]["expert_dtype"] = "fp4"
    _write_json(config_path, config)
    with pytest.raises(ValueError, match="MXFP4"):
        GPTQModel.load(ernie_checkpoint, device="cpu")


def test_ernie55_rejects_awq(ernie_checkpoint):
    config = AWQConfig(device="cpu", bits=4, group_size=32, sym=False, offload_to_disk=False)
    with pytest.raises(ValueError, match="disables AWQ"):
        GPTQModel.load(ernie_checkpoint, device="cpu", quantize_config=config)


def test_ernie55_cpu_budget_placement_loads_and_rejects_under_budget(ernie_checkpoint):
    reference = GPTQModel.load(ernie_checkpoint, device="cpu").model
    loaded = GPTQModel.load(ernie_checkpoint, placement=Placement.budget({"cpu": "1GiB"})).model
    for name, tensor in reference.state_dict().items():
        actual = loaded.state_dict()[name].contiguous().view(torch.uint8)
        expected = tensor.contiguous().view(torch.uint8)
        assert torch.equal(actual, expected), name
    with pytest.raises(ValueError, match="does not fit"):
        GPTQModel.load(ernie_checkpoint, placement=Placement.budget({"cpu": "1KiB"}))


def _sinkhorn_oracle(raw, eps, iterations):
    matrix = raw.softmax(dim=-1) + eps
    matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        matrix = matrix / (matrix.sum(dim=-1, keepdim=True) + eps)
        matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
    return matrix


def test_ernie55_mhc_orientation_sinkhorn_and_epsilon():
    streams, hidden = 2, 4
    connection = ErnieHyperConnection(streams, hidden, 1e-3, 1e-2, 4)
    with torch.no_grad():
        connection.fn.copy_(torch.arange(64, dtype=torch.float32).reshape(8, 8) / 200 - 0.1)
        connection.base.copy_(torch.tensor([0.1, -0.2, 0.3, -0.1, 0.05, 0.15, -0.05, 0.2]))
        connection.scale.copy_(torch.tensor([1.2, 0.7, 1.1]))
    residual = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]])
    pre, post, comb = connection.mix(residual)
    flat = residual.flatten(-2).float()
    inv_rms = 1.0 / (flat.square().mean(-1, keepdim=True).sqrt() + 1e-3)
    mixes = F.linear(flat, connection.fn) * inv_rms
    pre_ref = torch.sigmoid(mixes[..., :2] * connection.scale[0] + connection.base[:2]) + 1e-2
    post_ref = 2.0 * torch.sigmoid(mixes[..., 2:4] * connection.scale[1] + connection.base[2:4])
    raw = mixes[..., 4:].reshape(1, 2, 2) * connection.scale[2] + connection.base[4:].reshape(1, 2, 2)
    comb_ref = _sinkhorn_oracle(raw, 1e-2, 4)
    torch.testing.assert_close(pre, pre_ref, atol=0, rtol=0)
    torch.testing.assert_close(post, post_ref, atol=0, rtol=0)
    torch.testing.assert_close(comb, comb_ref, atol=0, rtol=0)
    inside_eps = torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-3)
    assert not torch.allclose(inv_rms, inside_eps)

    combined = connection.combine(residual, pre)
    torch.testing.assert_close(combined, (residual.float() * pre.unsqueeze(-1)).sum(dim=-2))
    branch = torch.tensor([[[9.0, -2.0, 4.0, 1.0]]])
    expanded = connection.expand(branch, residual, post, comb)
    expected = post.unsqueeze(-1) * branch + torch.einsum("ij,ih->jh", comb[0], residual[0])
    torch.testing.assert_close(expanded[0], expected)

    collapse = ErnieMHCCollapse(streams, hidden, 1e-3, 1e-2)
    with torch.no_grad():
        collapse.fn.copy_(torch.arange(16, dtype=torch.float32).reshape(2, 8) / 80 - 0.1)
        collapse.base.copy_(torch.tensor([0.2, -0.1]))
        collapse.scale.fill_(0.9)
    collapsed = collapse(residual)
    inv = 1.0 / (flat.square().mean(-1, keepdim=True).sqrt() + 1e-3)
    mixes = F.linear(flat, collapse.fn) * inv
    weights = torch.sigmoid(mixes * collapse.scale + collapse.base) + 1e-2
    expected_collapse = (residual.float() * weights.unsqueeze(-1)).sum(dim=-2)
    torch.testing.assert_close(collapsed, expected_collapse, atol=0, rtol=0)
    assert not torch.allclose(collapsed, (residual.float() * torch.sigmoid(
        F.linear(flat, collapse.fn) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-3)
        * collapse.scale + collapse.base,
    ).unsqueeze(-1) + 1e-2).sum(dim=-2))

    norm = ErnieRMSNorm(4, 1e-3, torch.float32)
    with torch.no_grad():
        norm.weight.fill_(1.0)
    values = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    expected_norm = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-3)
    torch.testing.assert_close(norm(values), expected_norm, atol=0, rtol=0)


def _situ_oracle(gate, up, beta=4.0, linear_beta=25.0):
    gate = gate.float()
    up = up.float()
    return beta * torch.tanh(gate / beta) * torch.sigmoid(gate) * linear_beta * torch.tanh(up / linear_beta)


def test_ernie55_situ_and_dual_router_ties():
    gate = torch.tensor([[-4.0, -1.0, 0.0, 1.0, 4.0]])
    up = torch.tensor([[-10.0, -1.0, 0.0, 1.0, 10.0]])
    torch.testing.assert_close(situ(gate, up, 4.0, 25.0), _situ_oracle(gate, up), atol=0, rtol=0)

    router = ErnieRouter(4, 3, 2, torch.float32)
    with torch.no_grad():
        router.weight.zero_()
        router.weight_1.zero_()
        router.e_score_correction_bias.zero_()
        router.routed_scaling_factor.copy_(torch.tensor([0.5, 1.5, 2.5]))
    hidden = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    indices, weights = router(hidden)
    assert indices.tolist() == [[0, 1]]
    torch.testing.assert_close(weights, torch.tensor([[0.25, 0.75]]), atol=0, rtol=0)

    with torch.no_grad():
        router.weight[1, :].fill_(10.0)
        router.weight[2, :].fill_(10.0)
        router.weight[0, :].fill_(0.0)
        router.e_score_correction_bias.copy_(torch.tensor([100.0, 0.0, 0.0]))
    indices, weights = router(hidden)
    assert indices.tolist() == [[0, 1]]
    score0 = torch.sigmoid(torch.tensor(0.0)) + torch.sigmoid(torch.tensor(0.0))
    score1 = torch.sigmoid(torch.tensor(10.0)) + torch.sigmoid(torch.tensor(0.0))
    expected = torch.tensor(
        [[score0 / (score0 + score1) * 0.5, score1 / (score0 + score1) * 1.5]],
    )
    torch.testing.assert_close(weights, expected, atol=0, rtol=0)


def _set_fp8_weight(module, diagonal_value=None):
    values = torch.zeros(module.weight.shape, dtype=torch.float32)
    if diagonal_value is not None:
        values.diagonal().fill_(diagonal_value)
    module.weight.copy_(values.to(torch.float8_e4m3fn))
    module.scale.view(torch.uint8).fill_(127)


def _set_mxfp4_identity(module):
    width = module.weight.shape[0]
    raw = module.weight.view(torch.uint8)
    raw.zero_()
    for row in range(width):
        raw[row, row // 2] = 2 if row % 2 == 0 else 0x20
    module.scale.view(torch.uint8).fill_(127)


def test_ernie55_latent_moe_situ_shared_and_expert_scales():
    config = Ernie5_5Config.from_dict(_tiny_release_config())
    layer = ErnieLatentMoE(config, torch.float32)
    layer.fc1_latent_proj.rounded_input = False
    layer.fc2_latent_proj.rounded_input = False
    for projection in (
        layer.shared_experts.gate,
        layer.shared_experts.up,
        layer.shared_experts.down,
    ):
        projection.rounded_input = False
    _set_fp8_weight(layer.fc1_latent_proj, 2.0)
    _set_fp8_weight(layer.fc2_latent_proj, 1.0)
    for projection in (
        layer.shared_experts.gate,
        layer.shared_experts.up,
        layer.shared_experts.down,
    ):
        _set_fp8_weight(projection, 1.0)
    with torch.no_grad():
        layer.latent_norm.weight.fill_(1.0)
        for expert in layer.experts:
            _set_mxfp4_identity(expert.gate)
            _set_mxfp4_identity(expert.up)
            _set_mxfp4_identity(expert.down)
        layer.router.weight.zero_()
        layer.router.weight[0, :].fill_(10.0)
        layer.router.weight[1, :].fill_(8.0)
        layer.router.weight[2, :].fill_(-10.0)
        layer.router.weight_1.zero_()
        layer.router.e_score_correction_bias.zero_()
        layer.router.routed_scaling_factor.copy_(torch.tensor([0.5, 1.25, 2.0]))
    x = torch.linspace(0.1, 1.0, 32).reshape(1, 32)
    actual = layer(x)
    latent = 2.0 * x
    total = x.sum(-1, keepdim=True)
    score0 = torch.sigmoid(10.0 * total) + 0.5
    score1 = torch.sigmoid(8.0 * total) + 0.5
    norm = score0 + score1
    weight0 = score0 / norm * 0.5
    weight1 = score1 / norm * 1.25
    expert = _situ_oracle(latent, latent)
    routed = weight0 * expert + weight1 * expert
    routed = routed * torch.rsqrt(routed.square().mean(-1, keepdim=True) + 1e-6)
    shared = _situ_oracle(x, x)
    expected = routed + shared
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def _multimax_oracle(logits, ranges, ts):
    dtype = logits.dtype

    def rounded(value):
        return value.to(dtype).float()

    values = logits.float()
    r0, r1, r2, r3 = ranges.float()
    t0, t1, t2, t3 = ts.float()
    lower = rounded(F.relu(r0 - values))
    upper = rounded(F.relu(values - r1))
    lower_sq = rounded(F.relu(r2 - values))
    upper_sq = rounded(F.relu(values - r3))
    out = rounded(values)
    out = rounded(out + rounded(t0 * lower))
    out = rounded(out + rounded(t1 * upper))
    out = rounded(out + rounded(t2 * rounded(lower_sq * lower_sq)))
    out = rounded(out + rounded(t3 * rounded(upper_sq * upper_sq)))
    return out.to(dtype)


def test_ernie55_multimax_rounds_each_operation_and_output_head_is_fp32():
    logits = torch.tensor([[-7.25, -1.1, 0.37, 2.4, 7.8]], dtype=torch.bfloat16)
    ranges = torch.tensor([-6.0, 1.3, 0.2, 6.5], dtype=torch.float32)
    ts = torch.tensor([0.333, 0.777, 0.25, 0.125], dtype=torch.float32)
    actual = multimax(logits, ranges, ts)
    expected = _multimax_oracle(logits, ranges, ts)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    unrounded = (
        logits.float()
        + ts[0] * F.relu(ranges[0] - logits.float())
        + ts[1] * F.relu(logits.float() - ranges[1])
        + ts[2] * F.relu(ranges[2] - logits.float()).square()
        + ts[3] * F.relu(logits.float() - ranges[3]).square()
    ).to(torch.bfloat16)
    assert not torch.equal(actual, unrounded)

    head = ErnieOutputHead(4, 8, torch.bfloat16)
    with torch.no_grad():
        head.weight.copy_(torch.randn(8, 4).to(torch.bfloat16))
        head.multimax_ranges.copy_(ranges)
        head.multimax_ts.copy_(ts)
    hidden = torch.randn(2, 3, 4).to(torch.bfloat16)
    raw = head.raw_logits(hidden)
    expected_raw = F.linear(hidden.float(), head.weight.float())
    assert raw.dtype == torch.float32
    torch.testing.assert_close(raw, expected_raw, atol=0, rtol=0)
    torch.testing.assert_close(head(hidden), multimax(raw, ranges, ts))


def _yarn_oracle(width, theta, positions, scaling):
    power = torch.arange(0, width, 2, dtype=torch.float32) / width
    frequency = float(theta) ** (-power)
    original = float(scaling["original_max_position_embeddings"])
    factor = float(scaling["factor"])
    log_base = width / (2.0 * math.log(theta))
    low = max(0, math.floor(log_base * math.log(original / (2.0 * math.pi * float(scaling["beta_fast"])))))
    high = min(
        width - 1,
        math.ceil(log_base * math.log(original / (2.0 * math.pi * float(scaling["beta_slow"])))),
    )
    ramp = ((power * (width / 2.0) - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
    frequency = frequency * (1.0 - ramp + ramp / factor)
    angles = positions.float()[:, None] * frequency[None, :]
    return angles.cos(), angles.sin()


def test_ernie55_rope_yarn_and_rotation_modes():
    config = Ernie5_5Config.from_dict(_tiny_release_config())
    rope = ErnieRotary(16, config.compress_rope_theta, config.compress_rope_parameters)
    positions = torch.tensor([0, 1, 65535, 65536])
    cosine, sine = rope(positions)
    expected_cos, expected_sin = _yarn_oracle(16, config.compress_rope_theta, positions, config.compress_rope_parameters)
    torch.testing.assert_close(cosine, expected_cos, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sine, expected_sin, atol=1e-6, rtol=1e-6)
    plain = ErnieRotary(16, config.compress_rope_theta)(positions)
    assert not torch.allclose(cosine, plain[0])

    mla = ErnieRotary(16, config.rope_theta)
    mla_cos, mla_sin = mla(positions)
    plain_frequency = config.rope_theta ** (-torch.arange(0, 16, 2, dtype=torch.float32) / 16)
    angles = positions.float()[:, None] * plain_frequency[None, :]
    torch.testing.assert_close(mla_cos, angles.cos(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mla_sin, angles.sin(), atol=1e-6, rtol=1e-6)

    values = torch.randn((2, 3, 8))
    small_positions = torch.tensor([0, 1])
    cos, sin = ErnieRotary(8, 10000.0)(small_positions)
    rotated = interleaved_rotate(values, cos, sin, 8)
    restored = interleaved_rotate(rotated, cos, sin, 8, inverse=True)
    torch.testing.assert_close(restored, values, atol=1e-6, rtol=1e-6)

    partial = torch.randn((2, 3, 16))
    rotated = neox_rotate(partial, cos, sin, 8)
    half = 4
    first, second = partial[..., :half], partial[..., half:8]
    expected = torch.cat(
        (first * cos[:, None, :] - second * sin[:, None, :], second * cos[:, None, :] + first * sin[:, None, :]),
        dim=-1,
    )
    torch.testing.assert_close(rotated[..., :8], expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(rotated[..., 8:], partial[..., 8:], atol=0, rtol=0)


def test_ernie55_hca_compressor_boundaries_and_rollback():
    config = Ernie5_5Config.from_dict(_tiny_release_config())
    compressor = ErnieCompressor(config, torch.float32)
    with torch.no_grad():
        compressor.norm.weight.fill_(1.0)
        compressor.ape.zero_()
    values = torch.arange(384 * 32, dtype=torch.float32).reshape(384, 32) / 100.0 - 2.0
    gates = torch.sin(torch.arange(384 * 32, dtype=torch.float32).reshape(384, 32) / 9.0)
    state = HcaState()
    offset = 0
    for count, expected_blocks in ((127, 0), (1, 1), (128, 2), (1, 2), (127, 3)):
        compressor.complete(values[offset : offset + count], gates[offset : offset + count], offset, state)
        offset += count
        state.length = offset
        assert (0 if state.compressed is None else state.compressed.shape[0]) == expected_blocks
        assert state.block_ends == [127, 255, 383][:expected_blocks]
    assert state.pending_values is None

    for block, start in enumerate((0, 128, 256)):
        block_values = values[start : start + 128]
        block_gates = gates[start : start + 128]
        weights = block_gates.softmax(dim=0)
        pooled = (block_values * weights).sum(dim=0, keepdim=True)
        normalized = pooled * torch.rsqrt(pooled.square().mean(dim=-1, keepdim=True) + config.rms_norm_eps)
        cos, sin = compressor.rope(torch.tensor([start]))
        expected = interleaved_rotate(normalized, cos, sin, compressor.rope_width)[0]
        torch.testing.assert_close(state.compressed[block], expected, atol=1e-6, rtol=1e-6)

    state.truncate(255, 128)
    assert state.length == 255
    assert state.block_ends == [127]
    assert state.pending_start == 128
    torch.testing.assert_close(state.pending_values, values[128:255])
    torch.testing.assert_close(state.pending_gates, gates[128:255])
    state.truncate(128, 128)
    assert state.pending_values is None
    assert state.block_ends == [127]
    state.truncate(1, 128)
    assert state.compressed is None
    assert state.pending_start == 0
    torch.testing.assert_close(state.pending_values, values[:1])

    unrecoverable = HcaState(
        length=128,
        compressed=state.compressed if state.compressed is not None else torch.zeros(1, 32),
        block_ends=[127],
        window=torch.ones(4, 1),
    )
    with pytest.raises(ValueError, match="cannot reconstruct"):
        unrecoverable.truncate(64, 128)
    assert unrecoverable.length == 128
    assert unrecoverable.window.shape == (4, 1)
    assert unrecoverable.compressed.shape == (1, 32)
    assert unrecoverable.block_ends == [127]


def _attention_oracle(query, raw, positions, compressed, block_ends, sink):
    width = 4
    old_len = raw.shape[0] - query.shape[0]
    outputs = []
    for index, position in enumerate(positions.tolist()):
        window = []
        for offset in range(width):
            raw_index = old_len + index - width + 1 + offset
            if 0 <= raw_index < raw.shape[0]:
                window.append(raw[raw_index])
        keys = torch.stack(window)
        scores = torch.einsum("hd,wd->hw", query[index], keys) * (query.shape[-1] ** -0.5)
        if compressed is not None:
            visible = [slot for slot, end in enumerate(block_ends) if end <= position]
            if visible:
                comp = compressed[visible]
                comp_scores = torch.einsum("hd,sd->hs", query[index], comp) * (query.shape[-1] ** -0.5)
                scores = torch.cat((scores, comp_scores), dim=-1)
        scores = torch.cat((scores, sink[:, None]), dim=-1)
        probs = scores.softmax(dim=-1)
        attended = (probs[:, : len(window)] @ keys).to(query.dtype)
        if compressed is not None:
            count = sum(end <= position for end in block_ends)
            if count:
                attended = attended + probs[:, width : width + count] @ compressed[:count]
        outputs.append(attended)
    return torch.stack(outputs)


def test_ernie55_hca_attention_visibility_and_sink():
    config = Ernie5_5Config.from_dict(_tiny_release_config())
    attention = ErnieHcaAttention(config, torch.float32)
    with torch.no_grad():
        attention.attn_sink.copy_(torch.tensor([0.5, -0.5, 0.25, -0.25]))
    generator = torch.Generator().manual_seed(91)
    query = torch.randn((4, 4, 32), generator=generator)
    raw = torch.randn((8, 32), generator=generator)
    compressed = torch.randn((1, 32), generator=generator)
    positions = torch.tensor([125, 126, 127, 128])
    actual = attention._attend(query, raw, 124, positions, compressed, torch.tensor([127]))
    expected = _attention_oracle(query, raw, positions, compressed, [127], attention.attn_sink.float())
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    short_query = torch.randn((2, 4, 32), generator=generator)
    short_raw = torch.randn((3, 32), generator=generator)
    short_positions = torch.tensor([1, 2])
    actual = attention._attend(short_query, short_raw, 0, short_positions, None, torch.tensor([], dtype=torch.long))
    expected = _attention_oracle(short_query, short_raw, short_positions, None, [], attention.attn_sink.float())
    torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)


def _hadamard_oracle(values):
    width = values.shape[-1]
    result = values.new_zeros(values.shape)
    for row in range(width):
        for column in range(width):
            sign = -1.0 if (row & column).bit_count() % 2 else 1.0
            result[..., row] += sign * values[..., column]
    return result / math.sqrt(width)


def test_ernie55_indexer_neox_hadamard_and_mla_selection():
    config_data = _tiny_release_config()
    config_data["index_head_dim"] = 32
    config_data["hybrid_mla_qk_rope_head_dim"] = 16
    config = Ernie5_5Config.from_dict(config_data)
    indexer = ErnieIndexer(config, torch.float32)
    generator = torch.Generator().manual_seed(17)
    values = torch.randn((3, 2, 32), generator=generator)
    positions = torch.tensor([0, 2, 7])
    cos, sin = indexer.rope(positions)
    rotated = neox_rotate(values, cos, sin, 16)
    expected = _hadamard_oracle(rotated)
    actual = indexer.transform(values, positions, neox=True)
    torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        _hadamard_oracle(interleaved_rotate(values, cos, sin, 16)),
        indexer.transform(values, positions, neox=False),
        atol=1e-5,
        rtol=1e-5,
    )

    attention = ErnieMlaAttention(config, torch.float32)
    attention.topk = 2
    state = MlaState(
        length=10,
        index_keys=torch.zeros((10, 32)),
    )
    query = torch.zeros((1, 2, 32))
    query[..., 0] = 1.0
    weights = torch.ones((1, 2))
    selected = attention._select(query, weights, torch.tensor([8]), state)[0]
    assert selected.tolist() == [0, 1, 5, 6, 7, 8]

    keys = torch.zeros((10, 32))
    keys[:, 0] = torch.arange(10, dtype=torch.float32)
    state.index_keys = keys
    selected = attention._select(query, weights, torch.tensor([8]), state)[0]
    assert selected.tolist() == [4, 3, 5, 6, 7, 8]
    selected = attention._select(query, weights, torch.tensor([9]), state)[0]
    assert selected.tolist() == [5, 4, 6, 7, 8, 9]
    selected = attention._select(query, weights, torch.tensor([2]), state)[0]
    assert selected.tolist() == [0, 1, 2]


def test_ernie55_cache_reorder_rollback_and_snapshot():
    cache = ErnieCache([128, -2], batch_size=2)
    row0 = cache.rows[0]
    row1 = cache.rows[1]
    row0.length = 300
    row0.layers[0].length = 300
    row0.layers[0].window = torch.arange(4).reshape(4, 1)
    row0.layers[0].compressed = torch.arange(2).reshape(2, 1)
    row0.layers[0].block_ends = [127, 255]
    row0.layers[0].pending_start = 256
    row0.layers[0].pending_values = torch.arange(44).reshape(44, 1)
    row0.layers[0].pending_gates = torch.arange(44).reshape(44, 1)
    row0.layers[1].length = 300
    row0.layers[1].latent = torch.arange(300).reshape(300, 1)
    row0.layers[1].k_pe = torch.arange(300).reshape(300, 1)
    row0.layers[1].index_keys = torch.arange(300).reshape(300, 1)
    row1.length = 5
    row1.layers[0].length = 5
    row1.layers[0].pending_values = torch.arange(5).reshape(5, 1)
    row1.layers[0].pending_gates = torch.arange(5).reshape(5, 1)
    row1.layers[1].length = 5
    row1.layers[1].latent = torch.arange(5).reshape(5, 1)
    row1.layers[1].k_pe = torch.arange(5).reshape(5, 1)
    row1.layers[1].index_keys = torch.arange(5).reshape(5, 1)

    snapshot = cache.snapshot()
    cache.rollback([128, 3])
    assert cache.rows[0].length == 128
    assert cache.rows[0].layers[0].compressed.shape == (1, 1)
    assert cache.rows[0].layers[0].window is None
    assert cache.rows[0].layers[1].latent.shape == (128, 1)
    assert cache.rows[1].length == 3
    assert cache.rows[1].layers[1].latent.shape == (3, 1)
    cache.restore(snapshot)
    assert cache.rows[0].length == 300
    assert cache.rows[1].length == 5

    cache.reorder_cache(torch.tensor([1, 0]))
    assert cache.rows[0].length == 5
    assert cache.rows[1].length == 300
    with pytest.raises(ValueError, match="outside"):
        cache.rollback([6, 300])
    with pytest.raises(ValueError, match="outside"):
        cache.rollback([-1, 300])
    with pytest.raises(ValueError, match="match"):
        cache.reorder_cache(torch.tensor([0]))

    cache.restore(snapshot)
    cache.rows[1].layers[0].pending_values = None
    cache.rows[1].layers[0].pending_gates = None
    with pytest.raises(ValueError, match="cannot reconstruct"):
        cache.rollback([128, 3])
    assert cache.rows[0].length == 300
    assert cache.rows[0].layers[0].compressed.shape == (2, 1)
    assert cache.rows[1].length == 5


def test_ernie55_mla_forward_updates_length_and_rollback(ernie_model):
    model = ernie_model.model
    model.eval()
    tokens = torch.tensor([[4, 7, 8, 9, 11, 12, 13]])
    cache = ErnieCache(model.config.compress_ratios, batch_size=1)
    with torch.no_grad():
        model(tokens, cache=cache, use_cache=True, logits_to_keep=0)
    state = cache.rows[0].layers[1]
    assert isinstance(state, MlaState)
    assert cache.rows[0].length == tokens.shape[1]
    assert state.length == tokens.shape[1]
    assert state.latent.shape[0] == tokens.shape[1]
    assert state.k_pe.shape[0] == tokens.shape[1]
    assert state.index_keys.shape[0] == tokens.shape[1]
    expected = (
        state.latent[:6].clone(),
        state.k_pe[:6].clone(),
        state.index_keys[:6].clone(),
    )
    cache.rollback([6])
    assert cache.rows[0].length == 6
    assert state.length == 6
    torch.testing.assert_close(state.latent, expected[0], atol=0, rtol=0)
    torch.testing.assert_close(state.k_pe, expected[1], atol=0, rtol=0)
    torch.testing.assert_close(state.index_keys, expected[2], atol=0, rtol=0)


def test_ernie55_cache_rejects_rollback_past_retained_attention_window(ernie_model):
    tokens = torch.tensor([[4, 7, 8, 9, 11, 12, 13]])
    cache = ernie_model(tokens).cache
    with pytest.raises(ValueError, match="cannot reconstruct the sliding attention window"):
        cache.rollback([5])
    assert cache.get_seq_length() == tokens.shape[1]
    cache.rollback([6])
    continued = ernie_model(tokens[:, 6:], cache=cache).logits
    full = ernie_model(tokens, use_cache=False).logits[:, -1:]
    torch.testing.assert_close(continued, full, atol=4e-2, rtol=4e-2)
    cache.rollback([0])
    assert cache.get_seq_length() == 0


def test_ernie55_full_chunked_decode_padding_and_features(ernie_model):
    model = ernie_model.model
    model.eval()
    tokens = torch.tensor([[4, 7, 8, 9, 11, 12, 13, 14, 15]])
    with torch.no_grad():
        full = model(tokens, use_cache=False, logits_to_keep=0)
        chunked_cache = ErnieCache(model.config.compress_ratios, batch_size=1)
        first = model(tokens[:, :3], cache=chunked_cache, use_cache=True, logits_to_keep=0)
        second = model(tokens[:, 3:], cache=chunked_cache, use_cache=True, logits_to_keep=0)
        chunked = torch.cat((first.logits, second.logits), dim=1)
        torch.testing.assert_close(chunked, full.logits, atol=2e-2, rtol=2e-2)

        token_cache = ErnieCache(model.config.compress_ratios, batch_size=1)
        decoded = []
        for index in range(tokens.shape[1]):
            output = model(tokens[:, index : index + 1], cache=token_cache, use_cache=True, logits_to_keep=0)
            decoded.append(output.logits)
        torch.testing.assert_close(torch.cat(decoded, dim=1), full.logits, atol=2e-2, rtol=2e-2)
        kept = model(tokens, logits_to_keep=1).logits
        assert kept.shape == (1, 1, model.config.vocab_size)
        torch.testing.assert_close(kept, full.logits[:, -1:], atol=1e-5, rtol=1e-5)

    left = torch.tensor([[0, 0, 4, 7, 8], [11, 12, 13, 14, 15]])
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    with torch.no_grad():
        batched = model(left, attention_mask=mask, use_cache=True, logits_to_keep=0)
        short = model(torch.tensor([[4, 7, 8]]), use_cache=False, logits_to_keep=0)
        long = model(torch.tensor([[11, 12, 13, 14, 15]]), use_cache=False, logits_to_keep=1)
        torch.testing.assert_close(batched.logits[0, 2:], short.logits[0], atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(batched.logits[1, -1:], long.logits[0], atol=2e-2, rtol=2e-2)
        assert batched.cache.get_seq_length(0) == 5
        assert batched.cache.rows[0].length == 3
        assert batched.cache.rows[1].length == 5

    with torch.no_grad():
        forward_features = model(tokens, output_mtp_features=True, use_cache=False).mtp_features
        target_layers = list(model.config.dspark_target_layer_ids)
        model.config.dspark_target_layer_ids = list(reversed(target_layers))
        reversed_features = model(tokens, output_mtp_features=True, use_cache=False).mtp_features
        model.config.dspark_target_layer_ids = target_layers
    width = model.config.hidden_size
    torch.testing.assert_close(reversed_features[..., :width], forward_features[..., width:], atol=0, rtol=0)
    torch.testing.assert_close(reversed_features[..., width:], forward_features[..., :width], atol=0, rtol=0)


def test_ernie55_compression_boundary_chunked_and_decode_parity(ernie_model):
    model = ernie_model.model
    model.eval()
    tokens = torch.arange(130, dtype=torch.long).remainder(32).reshape(1, 130)
    with torch.no_grad():
        full = model(tokens, use_cache=False, logits_to_keep=0).logits
        cache = ErnieCache(model.config.compress_ratios, batch_size=1)
        pieces = []
        for start, stop in ((0, 64), (64, 127), (127, 130)):
            pieces.append(model(tokens[:, start:stop], cache=cache, use_cache=True, logits_to_keep=0).logits)
        chunked = torch.cat(pieces, dim=1)
        torch.testing.assert_close(chunked, full, atol=4e-2, rtol=4e-2)

        prefix_cache = ErnieCache(model.config.compress_ratios, batch_size=1)
        prefix = model(tokens[:, :126], cache=prefix_cache, use_cache=True, logits_to_keep=0).logits
        decoded = [prefix]
        for index in range(126, 130):
            decoded.append(
                model(tokens[:, index : index + 1], cache=prefix_cache, use_cache=True, logits_to_keep=0).logits,
            )
        torch.testing.assert_close(torch.cat(decoded, dim=1), full, atol=4e-2, rtol=4e-2)
        assert prefix_cache.rows[0].layers[0].compressed.shape[0] == 1
        assert prefix_cache.rows[0].layers[0].block_ends == [127]


def test_ernie55_forward_failure_restores_cache(ernie_model):
    model = ernie_model.model
    cache = ErnieCache(model.config.compress_ratios, batch_size=2)
    calls = []

    def fail_second_row(*_args):
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError("injected row failure")

    handle = model.layers[0].register_forward_pre_hook(fail_second_row)
    try:
        with pytest.raises(RuntimeError, match="injected row failure"):
            with torch.no_grad():
                model(torch.tensor([[4, 7, 8], [11, 12, 13]]), cache=cache, use_cache=True)
    finally:
        handle.remove()
    assert all(row.length == 0 for row in cache.rows)
    assert all(state.length == 0 for row in cache.rows for state in row.layers)
    assert all(state.window is None for row in cache.rows for state in row.layers if isinstance(state, HcaState))


def test_ernie55_generate_uses_base_only(ernie_model):
    model = ernie_model.model
    calls = []
    handle = model.mtp.register_forward_pre_hook(lambda *_args: calls.append(True))
    try:
        with torch.no_grad():
            output = model.generate(
                torch.tensor([[4, 7, 8]]),
                max_new_tokens=2,
                do_sample=False,
                use_cache=True,
            )
    finally:
        handle.remove()
    assert not calls
    assert output.shape == (1, 5)
    assert output[0, :3].tolist() == [4, 7, 8]


def test_ernie55_kept_logits_allocate_only_requested_positions(ernie_model):
    tokens = torch.tensor([[4, 7, 8, 9], [5, 6, 0, 0]])
    mask = tokens.ne(0)
    full = ernie_model(tokens, attention_mask=mask, use_cache=False).logits
    kept = ernie_model(tokens, attention_mask=mask, use_cache=False, logits_to_keep=2).logits
    torch.testing.assert_close(kept, full[:, -2:], atol=1e-8, rtol=1e-6)
    allocated = kept.untyped_storage().nbytes()
    assert allocated == kept.numel() * kept.element_size()


def test_ernie55_packed_projection_locks_forward_dtype(ernie_model):
    projection = ernie_model.model.layers[0].self_attn.wq_a
    inputs = torch.ones(1, projection.in_features, dtype=torch.bfloat16)
    expected = projection(inputs)
    assert expected.dtype == inputs.dtype
    with pytest.raises(RuntimeError, match="forward received torch.float32"):
        projection(inputs.float())
    with pytest.raises(RuntimeError, match="after the module's first forward"):
        projection.float()
    assert projection.weight.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(projection(inputs), expected, atol=0, rtol=0)


@pytest.mark.gpu
def test_ernie55_split_placement_prefill_decode_and_draft(ernie_checkpoint):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two accelerators")
    first, second = torch.device("cuda:0"), torch.device("cuda:1")
    baseline = GPTQModel.load(ernie_checkpoint, device=first)
    split = GPTQModel.load(ernie_checkpoint, placement=Placement({
        "": first,
        "layers.1": second,
        "mhc_contract": second,
        "lm_head": second,
        "mtp.feature_projection": second,
        "mtp.layers.0": second,
        "mtp.mhc_contract": second,
        "mtp.markov_head": second,
        "mtp.confidence_head": second,
    }))
    tokens = torch.tensor([[4, 7, 8, 9, 11]], device=first)
    expected = baseline(tokens[:, :4], output_mtp_features=True)
    actual = split(tokens[:, :4], output_mtp_features=True)
    assert split.model.layers[1].input_layernorm.weight.device == second
    assert actual.cache.rows[0].layers[1].latent.device == second
    torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
    torch.testing.assert_close(actual.mtp_features, expected.mtp_features, atol=0, rtol=0)
    expected_draft = baseline.model.forward_spec(
        tokens[:, 4], expected.mtp_features, cache=ErnieDraftCache(),
    )
    actual_draft = split.model.forward_spec(tokens[:, 4], actual.mtp_features, cache=ErnieDraftCache())
    for actual_value, expected_value in zip(actual_draft, expected_draft, strict=True):
        torch.testing.assert_close(actual_value, expected_value, atol=0, rtol=0)
    torch.testing.assert_close(
        split(tokens[:, 4:], cache=actual.cache).logits,
        baseline(tokens[:, 4:], cache=expected.cache).logits,
        atol=0, rtol=0,
    )


def test_ernie55_draft_block_markov_confidence_and_cache(ernie_checkpoint, ernie_model):
    model = ernie_model.model
    model.eval()
    calls = []

    def record_draft(*_args):
        calls.append(True)

    handle = model.mtp.register_forward_pre_hook(record_draft)
    try:
        with torch.no_grad():
            model(torch.tensor([[4, 7, 8]]), use_cache=False)
    finally:
        handle.remove()
    assert not calls

    source_map = _read_json(ernie_checkpoint / "model.safetensors.index.json")["weight_map"]
    source_name = "model.mtp.markov_head.markov_w1.weight"
    with safe_open(ernie_checkpoint / source_map[source_name], framework="pt") as handle:
        source_markov = handle.get_tensor(source_name)
    torch.testing.assert_close(
        model.mtp.markov_head.markov_w1.weight,
        source_markov.t(),
        atol=0,
        rtol=0,
    )

    hidden = model.config.hidden_size
    feature_width = hidden * len(model.config.dspark_target_layer_ids)
    generator = torch.Generator().manual_seed(2026)
    features = torch.randn((1, 2, feature_width), generator=generator).to(torch.bfloat16)
    anchor = torch.tensor([7], dtype=torch.long)
    cache = ErnieDraftCache(layers=len(model.mtp.layers), window=4)
    with torch.no_grad():
        tokens_out, logits_out, confidence_out = model.forward_spec(anchor, features, cache=cache)

        projected = model.mtp.project_features(features[0])
        context_positions = torch.tensor([0, 1])
        contexts = [
            layer.self_attn.context_kv(projected, context_positions)
            for layer in model.mtp.layers
        ]
        query_tokens = torch.tensor([7, 5, 5], dtype=torch.long)
        embeds = model.token_embedding(query_tokens)
        query_positions = torch.tensor([2, 3, 4])
        collapsed, normed, _ = model.mtp.forward_block(embeds, query_positions, contexts)
        base_logits = model.lm_head.raw_logits(normed)
        previous = query_tokens[0]
        expected_tokens = []
        expected_logits = []
        expected_confidence = []
        for step in range(model.config.dspark_block_size):
            markov = model.mtp.markov_head.markov_w1(previous.reshape(1))
            bias = model.mtp.markov_head.markov_w2(
                markov.float().to(model.mtp.markov_head.markov_w2.weight.dtype),
            ).float()
            scores = multimax(
                base_logits[step : step + 1] + bias,
                model.lm_head.multimax_ranges,
                model.lm_head.multimax_ts,
            )[0]
            confidence = torch.sigmoid(
                model.mtp.confidence_head.projection(
                    torch.cat((collapsed[step].float(), markov[0].float()), dim=-1),
                ),
            )[0]
            next_token = scores.argmax()
            expected_tokens.append(next_token)
            expected_logits.append(scores)
            expected_confidence.append(confidence)
            previous = next_token

    torch.testing.assert_close(tokens_out[0], torch.stack(expected_tokens), atol=0, rtol=0)
    torch.testing.assert_close(logits_out[0], torch.stack(expected_logits), atol=0, rtol=0)
    torch.testing.assert_close(confidence_out[0], torch.stack(expected_confidence), atol=0, rtol=0)
    assert cache.rows[0].length == 2
    assert cache.rows[0].pending is not None
    assert all(context.shape[0] == 2 for context in cache.rows[0].context)
    with pytest.raises(ValueError, match="uncommitted pending"):
        model.forward_spec(anchor, features, cache=cache)

    cache.commit([2])
    assert cache.rows[0].accepted == 2
    assert cache.rows[0].pending is None
    cache.discard()
    assert cache.rows[0].accepted == 0
    cache.rollback([1])
    assert cache.rows[0].length == 1
    assert all(context.shape[0] == 1 for context in cache.rows[0].context)
    cache.rollback([0])
    assert cache.rows[0].length == 0
    assert all(context.shape[0] == 0 for context in cache.rows[0].context)

    cache.rows[0].length = 10
    cache.rows[0].context = [torch.zeros((4, 1)) for _ in cache.rows[0].context]
    with pytest.raises(ValueError, match="retained window"):
        cache.rollback([5])
    assert cache.rows[0].length == 10
    assert all(context.shape[0] == 4 for context in cache.rows[0].context)

    cache = ErnieDraftCache(layers=2, window=4)
    cache.resize(2)
    cache.rows[0].pending = [torch.zeros((3, 2)), torch.zeros((3, 2))]
    cache.rows[0].accepted = 0
    with pytest.raises(ValueError, match="no pending draft block"):
        cache.commit([1, 0])
    assert cache.rows[0].pending is not None
    assert cache.rows[0].accepted == 0
    cache.rows[0].length = 8
    cache.rows[0].context = [torch.zeros((4, 2)), torch.zeros((4, 2))]
    cache.rows[1].length = 8
    cache.rows[1].context = [torch.zeros((2, 2)), torch.zeros((2, 2))]
    with pytest.raises(ValueError, match="retained window"):
        cache.rollback([3, 8])
    assert cache.rows[0].length == 8
    cache.rows[0].context[0].fill_(1)
    cache.rows[1].context[0].fill_(2)
    cache.reorder_cache(torch.tensor([1, 0]))
    assert cache.rows[0].context[0][0, 0].item() == 2
    assert cache.rows[1].context[0][0, 0].item() == 1


def test_ernie55_single_output_group_prefill_and_draft(tmp_path):
    model = GPTQModel.load(_write_tiny_checkpoint(tmp_path, o_groups=1), device="cpu").model
    tokens = torch.tensor([[1, 4, 7, 9]])
    full = model(tokens, output_mtp_features=True)
    assert full.logits.shape == (1, 4, model.config.vocab_size)
    prefix = model(tokens[:, :-1], use_cache=True)
    step = model(tokens[:, -1:], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(step.logits, full.logits[:, -1:])
    _, logits, _ = model.forward_spec(tokens[:, -1], full.mtp_features, cache=ErnieDraftCache())
    assert logits.shape == (1, model.config.dspark_block_size, model.config.vocab_size)


def test_ernie55_draft_rollback_after_eviction(ernie_model):
    model = ernie_model.model
    tokens = torch.tensor([[1, 4, 7, 9, 6, 3]])
    features = model(tokens, output_mtp_features=True).mtp_features
    anchor = tokens[:, -1]
    cache = ErnieDraftCache(window=4)
    expected = model.forward_spec(anchor, features, cache=cache)
    with pytest.raises(ValueError, match="retained window"):
        cache.rollback([5])
    assert cache.rows[0].length == 6
    cache.commit([1])
    actual = model.forward_spec(anchor, features[:, :0], cache=cache)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # An extra retained token permits one step of rollback.
    cache = ErnieDraftCache(window=5)
    model.forward_spec(anchor, features, cache=cache)
    cache.rollback([5])
    actual = model.forward_spec(anchor, features[:, :0], cache=cache)
    expected = model.forward_spec(anchor, features[:, :5], cache=ErnieDraftCache())
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_ernie55_draft_ragged_batch_and_explicit_query_blocks(ernie_model):
    model = ernie_model.model
    model.eval()
    width = model.config.hidden_size * len(model.config.dspark_target_layer_ids)
    generator = torch.Generator().manual_seed(2027)
    features = [
        torch.randn((2, width), generator=generator).to(torch.bfloat16),
        torch.randn((1, width), generator=generator).to(torch.bfloat16),
    ]
    query_blocks = torch.tensor([[4, 5, 6], [7, 8, 9]])
    cache = ErnieDraftCache(layers=len(model.mtp.layers), window=4)
    with torch.no_grad():
        batch_tokens, batch_logits, batch_confidence = model.forward_spec(
            query_blocks,
            features,
            cache=cache,
        )
        row_results = []
        for row in range(2):
            row_cache = ErnieDraftCache(layers=len(model.mtp.layers), window=4)
            row_results.append(
                model.forward_spec(query_blocks[row : row + 1], [features[row]], cache=row_cache),
            )
    assert batch_tokens.shape == (2, model.config.dspark_block_size)
    assert batch_logits.shape == (2, model.config.dspark_block_size, model.config.vocab_size)
    assert batch_confidence.shape == (2, model.config.dspark_block_size)
    for row, (tokens, logits, confidence) in enumerate(row_results):
        torch.testing.assert_close(batch_tokens[row], tokens[0], atol=0, rtol=0)
        torch.testing.assert_close(batch_logits[row], logits[0], atol=0, rtol=0)
        torch.testing.assert_close(batch_confidence[row], confidence[0], atol=0, rtol=0)
    assert [row.length for row in cache.rows] == [2, 1]
    assert [len(row.context) for row in cache.rows] == [2, 2]

    cache.commit([2, 1])
    assert [row.accepted for row in cache.rows] == [2, 1]
    with pytest.raises(ValueError, match="start positions"):
        model.forward_spec(query_blocks, features, start_pos=[0], cache=cache)
    assert [row.length for row in cache.rows] == [2, 1]
    with pytest.raises(ValueError, match="query block width"):
        model.forward_spec(torch.tensor([[4, 5]]), features, cache=cache)


def test_ernie55_gptq_projection_save_reload_and_passthrough(ernie_checkpoint, tmp_path):
    wrapped = GPTQModel.load(
        ernie_checkpoint,
        device="cpu",
        quantize_config=QuantizeConfig(bits=4, group_size=32, desc_act=False, act_group_aware=False),
    )
    calibration = CalibrationConfig(
        dataset=[[4, 7, 8, 9, 11, 12], [21, 20, 16, 15, 10, 13]],
        min_length=0,
    )
    rejected = (
        "layers.0.self_attn.gate",
        "layers.0.self_attn.compressor.wkv",
        "layers.1.self_attn.indexer.wq_b",
        "mtp.0.self_attn.wq_a",
    )
    for path in rejected:
        with pytest.raises(ValueError, match="preserves the published weights"):
            wrapped.quantize(calibration, projections=[path])

    draft_calls = []
    handles = [
        layer.register_forward_pre_hook(lambda *_args, index=index: draft_calls.append(index))
        for index, layer in enumerate(wrapped.model.mtp.layers)
    ]
    paths = [
        "layers.0.self_attn.wq_a",
        "layers.0.self_attn.wo_a",
        "layers.1.mlp.experts.0.gate",
        "layers.1.mlp.shared_experts.gate",
    ]
    try:
        report = wrapped.quantize(calibration, projections=paths)
    finally:
        for handle in handles:
            handle.remove()
    assert not draft_calls
    assert wrapped.quantized
    assert len(report["gptq"]) == 5
    assert set(wrapped.model.config.gptqmodel_ernie_projections) == set(paths)
    for path in paths:
        replacement = wrapped.model.get_submodule(path)
        assert isinstance(replacement, ErnieGPTQLinear)
        assert replacement.node_name == path.rsplit(".", 1)[-1]
        assert not replacement.training
        assert all(not projection.training for projection in replacement.projections)
    assert len(wrapped.model.layers[0].self_attn.wo_a.projections) == 2

    tokens = torch.tensor([[4, 11, 9]])
    with torch.no_grad():
        expected_logits = wrapped(tokens).logits.clone()
    output = tmp_path / "gptq"
    wrapped.save(output, max_shard_size=11000)

    source_map = _read_json(ernie_checkpoint / "model.safetensors.index.json")["weight_map"]
    saved_map = _read_json(output / "model.safetensors.index.json")["weight_map"]
    assert "layers.0.self_attn.wq_a.weight" not in saved_map
    assert "layers.0.self_attn.wq_a.projections.0.qweight" in saved_map
    assert "layers.0.self_attn.wo_a.projections.0.qweight" in saved_map
    untouched = {
        "model.embed_tokens.weight": "token_embedding.weight",
        "model.layers.0.self_attn.core_attention.compressor.linear_wkv.weight": "layers.0.self_attn.compressor.wkv.weight",
    }
    for source_name, saved_name in untouched.items():
        with safe_open(ernie_checkpoint / source_map[source_name], framework="pt") as source, safe_open(
            output / saved_map[saved_name],
            framework="pt",
        ) as saved:
            first = source.get_tensor(source_name)
            second = saved.get_tensor(saved_name)
            assert (first.dtype, first.shape) == (second.dtype, second.shape)
            assert torch.equal(first.reshape(-1).view(torch.uint8), second.reshape(-1).view(torch.uint8))
    draft_embedding = "model.mtp.markov_head.markov_w1.weight"
    torch.testing.assert_close(
        _source_tensor(output, "mtp.markov_head.markov_w1.weight"),
        _source_tensor(ernie_checkpoint, draft_embedding).t(), atol=0, rtol=0,
    )
    assert set(saved_map) == set(wrapped.model.state_dict())

    reloaded = GPTQModel.load(output, device="cpu")
    assert reloaded.quantized
    assert set(reloaded.model.config.gptqmodel_ernie_projections) == set(paths)
    for path in paths:
        assert reloaded.model.get_submodule(path).node_path == wrapped.model.get_submodule(path).node_path
    assert reloaded.model.layers[0].self_attn.wq_a.node_path == ".text.layer.0.attention.wq_a"
    with torch.no_grad():
        torch.testing.assert_close(reloaded(tokens).logits, expected_logits, atol=0, rtol=0)
    resaved = tmp_path / "resaved"
    reloaded.save(resaved)
    assert _read_json(resaved / "model.safetensors.index.json")["weight_map"].keys() == saved_map.keys()
    torch.testing.assert_close(GPTQModel.load(resaved, device="cpu")(tokens).logits, expected_logits, atol=0, rtol=0)

    qformat = next(name for name in saved_map if name.endswith(".qzeros_format"))
    shard_path = output / saved_map[qformat]
    shard = load_file(shard_path)
    shard[qformat] = torch.tensor(1, dtype=torch.int64)
    save_file(shard, shard_path)
    with pytest.raises(ValueError, match="v2 zero-point"):
        GPTQModel.load(output, device="cpu")


def test_ernie55_quantization_targets_match_module_plan(ernie_model):
    model = ernie_model.model
    plan = ernie_model.module_plan()
    quantizable = set()
    excluded = set()
    for name, module in model.named_modules():
        if not isinstance(module, ErniePackedLinear):
            continue
        if name.startswith("layers."):
            relative = name.split(".", 2)[2]
            spec = plan.find(relative)
            assert spec is not None, name
            assert spec.quantize == quantizable_path(name), name
            (quantizable if spec.quantize else excluded).add(name)
        else:
            assert name.startswith("mtp.")
            assert not quantizable_path(name), name

    assert quantizable == _TINY_QUANTIZABLE_PATHS
    assert len(quantizable) == 46
    assert excluded == {
        "layers.0.self_attn.gate",
        "layers.1.self_attn.gate",
        "layers.1.self_attn.indexer.wq_b",
        "layers.2.self_attn.gate",
    }
    for path in (
        "self_attn.gate",
        "self_attn.compressor.wkv",
        "self_attn.compressor.wgate",
        "self_attn.indexer.wq_b",
        "self_attn.indexer.wk",
        "self_attn.indexer.weights_proj",
    ):
        spec = plan.find(path)
        assert spec is not None and not spec.quantize, path


def test_ernie55_quantization_capture_replay_and_uncovered_projection(ernie_checkpoint, monkeypatch):
    wrapped = GPTQModel.load(
        ernie_checkpoint,
        device="cpu",
        quantize_config=QuantizeConfig(bits=4, group_size=32, desc_act=False, act_group_aware=False),
    )
    paths = [
        "layers.0.self_attn.wq_a",
        "layers.0.self_attn.wo_a",
        "layers.1.self_attn.wkv_b",
        "layers.1.mlp.experts.0.gate",
        "layers.1.mlp.shared_experts.gate",
    ]
    sources = {path: wrapped.model.get_submodule(path) for path in paths}
    reference = {path: [] for path in paths}
    handles = []
    for path, module in sources.items():
        if path.endswith(".self_attn.wkv_b"):
            norm = wrapped.model.get_submodule(path.rpartition(".")[0] + ".kv_norm")

            def capture_output(_module, _args, output, path=path):
                reference[path].append(output.detach().clone())

            handles.append(norm.register_forward_hook(capture_output))
        else:

            def capture_input(_module, args, path=path):
                reference[path].append(args[0].detach().clone())

            handles.append(module.register_forward_pre_hook(capture_input))
    with torch.no_grad():
        for active in (
            torch.tensor([[4, 7, 8]]),
            torch.tensor([[11, 12, 13, 14, 15]]),
        ):
            wrapped.model(active, use_cache=False, logits_to_keep=0)
    for handle in handles:
        handle.remove()

    captured = {}
    original_quantize = ernie_gptq._quantize_projection

    def record_projection(model, path, module, inputs, config):
        captured[path] = [value.detach().clone() for value in inputs]
        return original_quantize(model, path, module, inputs, config)

    replayed = []
    original_add_batch = GPTQ.add_batch

    def record_replay(self, value, *args, **kwargs):
        replayed.append(value.detach().clone())
        return original_add_batch(self, value, *args, **kwargs)

    monkeypatch.setattr(ernie_gptq, "_quantize_projection", record_projection)
    monkeypatch.setattr(GPTQ, "add_batch", record_replay)
    rows = [
        {
            "input_ids": torch.tensor([0, 0, 4, 7, 8]),
            "attention_mask": torch.tensor([0, 0, 1, 1, 1]),
        },
        {
            "input_ids": torch.tensor([11, 12, 13, 14, 15]),
            "attention_mask": torch.ones(5, dtype=torch.long),
        },
    ]
    calibration = CalibrationConfig(dataset=rows, sort=None, batch_size=1, min_length=0)
    report = wrapped.quantize(calibration, projections=paths)

    assert set(captured) == set(paths)
    expected_replay = []
    for path in paths:
        module = sources[path]
        assert len(captured[path]) == len(reference[path]) == 2
        for actual, expected in zip(captured[path], reference[path], strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for group_index in range(module.groups):
            for value in reference[path]:
                grouped = module.groups > 1 and value.ndim >= 3 and value.shape[-2] == module.groups
                group = value[..., group_index, :] if grouped else value
                expected_replay.append(fp8_roundtrip(group) if module.rounded_input else group)
    assert len(replayed) == len(expected_replay)
    for actual, expected in zip(replayed, expected_replay, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    assert len(report["gptq"]) == 9
    assert sum(entry["samples"] for entry in report["gptq"]) == 72
    assert all(entry["samples"] > 0 and math.isfinite(entry["loss"]) for entry in report["gptq"])

    missing = GPTQModel.load(
        ernie_checkpoint,
        device="cpu",
        quantize_config=QuantizeConfig(bits=4, group_size=32, desc_act=False, act_group_aware=False),
    )
    original_expert = missing.model.get_submodule("layers.1.mlp.experts.2.gate")
    with pytest.raises(ValueError, match=r"Calibrate ERNIE 5\.5 projection layers\.1\.mlp\.experts\.2\.gate"):
        missing.quantize(calibration, projections=["layers.1.mlp.experts.2.gate"])
    assert not missing.quantized
    assert missing.model.get_submodule("layers.1.mlp.experts.2.gate") is original_expert
    assert missing.model.config.gptqmodel_ernie_projections == {}


def test_ernie55_gptq_failure_preserves_source_model(ernie_checkpoint, monkeypatch):
    wrapped = GPTQModel.load(
        ernie_checkpoint,
        device="cpu",
        quantize_config=QuantizeConfig(bits=4, group_size=32, desc_act=False, act_group_aware=False),
    )
    paths = ["layers.0.self_attn.wq_a", "layers.0.self_attn.wq_b"]
    originals = {path: wrapped.model.get_submodule(path) for path in paths}
    original_quantize = ernie_gptq._quantize_projection
    calls = []

    def fail_second(model, path, module, inputs, config):
        calls.append(path)
        if len(calls) == 2:
            raise RuntimeError("injected projection failure")
        return original_quantize(model, path, module, inputs, config)

    monkeypatch.setattr(ernie_gptq, "_quantize_projection", fail_second)
    calibration = CalibrationConfig(dataset=[[4, 7, 8, 9]], min_length=0)
    with pytest.raises(RuntimeError, match="injected projection failure"):
        wrapped.quantize(calibration, projections=paths)
    assert calls == paths
    assert not wrapped.quantized
    assert wrapped.model.config.gptqmodel_ernie_projections == {}
    for path, original in originals.items():
        assert wrapped.model.get_submodule(path) is original


def test_ernie55_gptq_full_roundtrip_forward_generate(ernie_checkpoint, tmp_path):
    wrapped = GPTQModel.load(
        ernie_checkpoint,
        device="cpu",
        quantize_config=QuantizeConfig(bits=4, group_size=32, desc_act=False, act_group_aware=False),
    )
    tokens = torch.tensor([[4, 11, 9]])
    with torch.no_grad():
        dense_logits = wrapped(tokens, use_cache=False).logits
        dense_generated = wrapped.generate(tokens, max_new_tokens=2, do_sample=False, use_cache=True)
    assert torch.isfinite(dense_logits).all()
    assert dense_generated.shape[0] == 1
    assert tokens.shape[1] < dense_generated.shape[1] <= tokens.shape[1] + 2
    assert torch.equal(dense_generated[:, : tokens.shape[1]], tokens)

    selected = sorted(_TINY_QUANTIZABLE_PATHS - _TINY_UNROUTED_EXPERT_PATHS)
    calibration = CalibrationConfig(
        dataset=[[4, 7, 8, 9, 11, 12], [21, 20, 16, 15, 10, 13]],
        min_length=0,
    )
    report = wrapped.quantize(calibration, projections=selected)
    assert len(report["gptq"]) == 45
    model = wrapped.model
    actual = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, ErnieGPTQLinear)
    }
    assert set(actual) == set(selected)
    assert len(actual) == 40
    assert sum(len(module.projections) for module in actual.values()) == 45
    for name, module in actual.items():
        assert module.projections, name
        for projection in module.projections:
            assert isinstance(projection, TorchLinear)
            assert not projection.training
            state = projection.state_dict()
            assert {"qweight", "qzeros", "scales", "g_idx", "qzeros_format"} <= set(state)
            assert state["qzeros_format"].item() == 2
    for path in sorted(_TINY_UNROUTED_EXPERT_PATHS):
        assert isinstance(model.get_submodule(path), ErniePackedLinear)
    for path in (
        "layers.0.self_attn.gate",
        "layers.1.self_attn.gate",
        "layers.1.self_attn.indexer.wq_b",
        "layers.2.self_attn.gate",
        "mtp.feature_projection",
        "mtp.layers.0.self_attn.wq_a",
    ):
        assert isinstance(model.get_submodule(path), ErniePackedLinear)
        assert path not in model.config.gptqmodel_ernie_projections
    assert set(model.config.gptqmodel_ernie_projections) == set(selected)

    with torch.no_grad():
        quantized_logits = wrapped(tokens).logits
    torch.testing.assert_close(quantized_logits, dense_logits, atol=2e-2, rtol=2e-2)

    output = tmp_path / "ernie_full_gptq"
    wrapped.save(output, max_shard_size=1_000_000)
    filenames = {path.name for path in output.iterdir()}
    assert "config.json" in filenames
    assert "model.safetensors.index.json" in filenames
    assert not any(name.endswith((".bin", ".pt", ".pth")) for name in filenames)
    assert all(
        name.endswith((".safetensors", ".json"))
        or name in {"config.json", "generation_config.json"}
        for name in filenames
    )
    saved_map = _read_json(output / "model.safetensors.index.json")["weight_map"]
    for path in selected:
        module = model.get_submodule(path)
        assert f"{path}.weight" not in saved_map
        for index in range(len(module.projections)):
            assert f"{path}.projections.{index}.qweight" in saved_map
    for source in (
        "layers.1.mlp.experts.2.gate.weight",
        "layers.1.mlp.experts.2.gate.scale",
        "mtp.feature_projection.weight",
    ):
        assert source in saved_map

    reloaded = GPTQModel.load(output, device="cpu")
    assert reloaded.quantized
    assert reloaded.model.config.gptqmodel_ernie_projections == model.config.gptqmodel_ernie_projections
    reloaded_modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, ErnieGPTQLinear)
    }
    assert set(reloaded_modules) == set(selected)
    assert len(reloaded_modules) == 40
    assert sum(len(module.projections) for module in reloaded_modules.values()) == 45
    with torch.no_grad():
        reloaded_logits = reloaded(tokens).logits
        generated = reloaded.generate(tokens, max_new_tokens=2, do_sample=False, use_cache=True)
    torch.testing.assert_close(reloaded_logits, quantized_logits, atol=0, rtol=0)
    assert torch.isfinite(reloaded_logits).all()
    assert generated.shape[0] == 1
    assert tokens.shape[1] < generated.shape[1] <= tokens.shape[1] + 2
    assert torch.equal(generated[:, : tokens.shape[1]], tokens)


def _exercise_tiny_gptq_accelerator(ernie_checkpoint):
    wrapped = GPTQModel.load(
        ernie_checkpoint,
        device="cuda:0",
        quantize_config=QuantizeConfig(bits=4, group_size=32, desc_act=False, act_group_aware=False),
    )
    paths = [
        "layers.0.self_attn.wq_a",
        "layers.0.self_attn.wo_a",
        "layers.1.self_attn.wkv_b",
        "layers.1.mlp.experts.0.gate",
    ]
    calibration = CalibrationConfig(
        dataset=[[4, 7, 8, 9, 11, 12], [21, 20, 16, 15, 10, 13]],
        min_length=0,
    )
    report = wrapped.quantize(calibration, projections=paths)
    assert len(report["gptq"]) == 8
    for path in paths:
        module = wrapped.model.get_submodule(path)
        assert isinstance(module, ErnieGPTQLinear)
        assert all(projection.qweight.device.type == "cuda" for projection in module.projections)
    tokens = torch.tensor([[4, 11, 9]], device="cuda:0")
    with torch.no_grad():
        logits = wrapped(tokens).logits
        generated = wrapped.generate(tokens, max_new_tokens=2, do_sample=False, use_cache=True)
    assert logits.device.type == "cuda"
    assert torch.isfinite(logits).all()
    assert generated.device.type == "cuda"
    assert generated.shape[0] == 1
    assert tokens.shape[1] < generated.shape[1] <= tokens.shape[1] + 2
    assert torch.equal(generated[:, : tokens.shape[1]], tokens)


@pytest.mark.cuda
def test_ernie55_cuda_gptq_forward_generate(ernie_checkpoint):
    if not requires_nvidia_cuda():
        pytest.skip("requires NVIDIA CUDA")
    _exercise_tiny_gptq_accelerator(ernie_checkpoint)


@pytest.mark.gpu
def test_ernie55_rocm_gptq_forward_generate(ernie_checkpoint):
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("requires ROCm")
    _exercise_tiny_gptq_accelerator(ernie_checkpoint)
