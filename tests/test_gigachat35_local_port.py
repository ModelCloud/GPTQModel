# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy
import json

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from gptqmodel import OffloadConfig
from gptqmodel.models.definitions.gigachat35 import GigaChat35QModel
from gptqmodel.models.ports.gigachat35 import (
    GigaChat35Config,
    GigaChat35ForCausalLM,
)
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.models.ports.runtime.cache import Cache
from gptqmodel.utils.loading import build_shell_model, load_model_config


def tiny_values(**kwargs):
    values = {
        "model_type": "gigachat3_5",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 1,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "full_attention_layers": [1, 3],
        "max_position_embeddings": 128,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "rope_scaling": {
            "type": "yarn",
            "factor": 2.0,
            "original_max_position_embeddings": 64,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        },
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "swiglu_limit": 10.0,
    }
    values.update(kwargs)
    return values


def tiny_model(**kwargs):
    torch.manual_seed(271)
    return GigaChat35ForCausalLM(GigaChat35Config(**tiny_values(**kwargs))).eval()


def write_tokenizer(path):
    tokenizer = Tokenizer(
        WordLevel(
            {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **{f"w{i}": i for i in range(4, 64)}},
            unk_token="<unk>",
        )
    )
    TokenizersBackend(
        tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>"
    ).save(dst=path)


def expected_quantized_modules(config):
    modules = set()
    for index in range(config.num_hidden_layers):
        prefix = f"model.layers.{index}"
        if config.layer_types[index] == "full_attention":
            names = ["q"] if config.q_lora_rank is None else ["q_a_proj", "q_b_proj"]
            names += ["kv_a_proj_with_mqa", "kv_b_proj", "out"]
            if config.gated_attention:
                names.append("gate")
        else:
            names = ["in_proj_qkvz", "out"]
        modules.update(f"{prefix}.self_attn.{name}" for name in names)
        if index >= config.first_k_dense_replace:
            for expert in range(config.n_routed_experts):
                modules.update(
                    f"{prefix}.mlp.experts.{expert}.{name}"
                    for name in ("gate", "up", "down")
                )
            modules.update(
                f"{prefix}.mlp.shared_experts.{name}"
                for name in ("gate", "up", "down")
            )
        else:
            modules.update(
                f"{prefix}.mlp.{name}" for name in ("gate", "up", "down")
            )
    return modules
























@pytest.mark.parametrize("trust,bypass", [(False, None), (True, "1")])
def test_package_selection_ignores_checkpoint_python(tmp_path, monkeypatch, trust, bypass):
    if bypass is None:
        monkeypatch.delenv("GPTQ_BYPASS_SAFETY_CHECKS", raising=False)
    else:
        monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", bypass)
    values = tiny_values(
        auto_map={"AutoConfig": "hostile.EvilConfig", "AutoModelForCausalLM": "hostile.EvilModel"}
    )
    (tmp_path / "config.json").write_text(json.dumps(values))
    (tmp_path / "hostile.py").write_text("raise AssertionError('checkpoint Python executed')\n")
    config = load_model_config(tmp_path, trust_remote_code=trust)
    shell = build_shell_model(
        GigaChat35QModel.loader, config=config, trust_remote_code=trust, _fast_init=True
    )
    model = GigaChat35QModel.loader.build(config, trust_remote_code=trust)
    assert type(config).__module__.startswith("gptqmodel.models.ports.gigachat35.")
    assert type(model).__module__.startswith("gptqmodel.models.ports.gigachat35.")
    assert type(shell) is type(model)
    with torch.inference_mode():
        assert model(torch.tensor([[1, 7, 9]]), use_cache=False).logits.shape == (1, 3, 64)


def test_config_normalization_and_validation():
    config = GigaChat35Config(**tiny_values())
    assert config.layer_types == ["linear_attention", "full_attention", "linear_attention", "full_attention"]
    assert config.full_attention_layers == [1, 3]
    assert config.head_dim == 8
    assert config.rope_parameters["rope_type"] == "yarn"
    assert config.rope_parameters["rope_theta"] == 100000.0
    assert config.num_nextn_predict_layers == 0
    assert config.experts_per_token == 2
    with pytest.raises(ValueError, match="layernorm_type"):
        GigaChat35Config(**tiny_values(layernorm_type="middle"))
    with pytest.raises(ValueError, match="linear_gating_type"):
        GigaChat35Config(**tiny_values(linear_gating_type="unknown"))
    with pytest.raises(ValueError, match="linear_num_value_heads"):
        GigaChat35Config(**tiny_values(linear_num_value_heads=3))
    with pytest.raises(ValueError, match="n_group"):
        GigaChat35Config(**tiny_values(n_group=3))
    with pytest.raises(ValueError, match="full_attention_layers"):
        GigaChat35Config(**tiny_values(full_attention_layers=[4]))
    with pytest.raises(ValueError, match="num_key_value_heads"):
        GigaChat35Config(**tiny_values(num_key_value_heads=2))
    with pytest.raises(ValueError, match="kv_lora_rank"):
        GigaChat35Config(**tiny_values(kv_lora_rank=None))


@pytest.mark.parametrize(
    "field,value",
    [
        ("qk_rope_head_dim", 0),
        ("qk_rope_head_dim", 3),
        ("partial_rotary_factor", 1.5),
        ("qk_nope_head_dim", -1),
        ("v_head_dim", 0),
        ("linear_key_head_dim", 0),
        ("linear_value_head_dim", 0),
    ],
)
def test_invalid_attention_widths_fail_at_config_load(field, value):
    with pytest.raises(ValueError, match=field):
        GigaChat35Config.from_dict(tiny_values(**{field: value}))


@pytest.mark.parametrize(
    "options",
    [
        {"linear_attention_type": None, "linear_value_head_dim": 0},
        {"full_attention_layers": [], "v_head_dim": 0},
        {"qk_nope_head_dim": 0, "partial_rotary_factor": 0.5},
    ],
)
def test_valid_attention_widths_allow_forward(options):
    model = tiny_model(**options)
    with torch.inference_mode():
        assert torch.isfinite(model(torch.tensor([[1, 5, 7]])).logits).all()








def test_cache_continuation_chunked_generation_and_causality():
    model = tiny_model(first_k_dense_replace=1)
    ids = torch.tensor([[1, 5, 7, 8, 9, 10], [1, 6, 4, 3, 10, 11]])
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits
        part = model(ids[:, :1], use_cache=True)
        assert isinstance(part.cache, Cache)
        assert part.cache.get_seq_length() == 1
        part = model(ids[:, 1:5], cache=part.cache)
        assert part.cache.get_seq_length() == 5
        part = model(ids[:, 5:], cache=part.cache)
        assert part.cache.get_seq_length() == ids.shape[1]
        torch.testing.assert_close(part.logits, expected[:, -1:], atol=1e-4, rtol=1e-4)
        changed = ids.clone()
        changed[:, -1] = 17
        # Changing only the final token must not alter earlier outputs; allow
        # FP32 matmul/triangular-solve rounding noise without hiding a leak.
        torch.testing.assert_close(
            model(changed, use_cache=False).logits[:, :-1],
            expected[:, :-1],
            atol=1e-6,
            rtol=1e-5,
        )
        greedy = model.generate(ids[:, :3], max_new_tokens=3, do_sample=False, eos_token_id=None)
        replay = ids[:, :3].clone()
        for _ in range(3):
            next_token = model(replay, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            replay = torch.cat((replay, next_token), -1)
        assert torch.equal(greedy, replay)
        beams_cached = model.generate(ids[:, :3], max_new_tokens=3, num_beams=3, do_sample=False, eos_token_id=None)
        beams_uncached = model.generate(
            ids[:, :3], max_new_tokens=3, num_beams=3, do_sample=False, eos_token_id=None, use_cache=False
        )
        assert torch.equal(beams_cached, beams_uncached)
        part.cache.reset()
        assert part.cache.get_seq_length() == 0
        restarted = model(ids, cache=part.cache).logits
        torch.testing.assert_close(restarted, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("full_attention_layers", [[], [1, 3]], ids=["linear", "hybrid"])
def test_cached_prefill_with_single_left_padding_token(full_attention_layers):
    model = tiny_model(full_attention_layers=full_attention_layers)
    generator = torch.Generator().manual_seed(18)
    ids = torch.tensor([[1, 5, 7], [11, 6, 4]])
    mask = torch.tensor([[1, 1, 1], [0, 1, 1]])
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim == 2:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.19)
        expected = model(ids, attention_mask=mask, use_cache=False).logits[:, 1:]
        prefix = model(ids[:, :1], attention_mask=mask[:, :1], use_cache=True)
        continued = model(ids[:, 1:], attention_mask=mask, cache=prefix.cache)

    assert continued.cache.get_seq_length() == ids.shape[1]
    torch.testing.assert_close(continued.logits, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "child_path",
    [
        "input_layernorm.gate_up_projection",
        "input_layernorm.gate_down_projection",
        "self_attn.conv1d",
    ],
)
def test_offloaded_leaf_matches_resident_prefill_and_decode(tmp_path, child_path):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.weight_loader import Placement

    source = tiny_model(attn_implementation="eager")
    path = tmp_path / "source"
    leaf = f"model.layers.0.{child_path}"
    with torch.no_grad():
        torch.manual_seed(5123)
        for parameter in source.parameters():
            if parameter.ndim > 1:
                parameter.copy_(torch.randn_like(parameter) * 0.15)
    source.save(path)
    write_tokenizer(path)
    loaded = GPTQModel.load(
        str(path),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float32),
        placement=PlacementConfig(plan=Placement({"": "cpu", leaf: "disk>cpu"}, offload_dir=tmp_path / "offload")),
    ).model
    ids = torch.tensor([[1, 5, 7], [11, 6, 4]])
    assert loaded.get_submodule(leaf).weight.is_meta
    with torch.inference_mode():
        expected = source(ids, use_cache=False).logits
        prefill = loaded(ids[:, :2], use_cache=True)
        decoded = loaded(ids[:, 2:], cache=prefill.cache)
    torch.testing.assert_close(prefill.logits, expected[:, :2], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(decoded.logits, expected[:, 2:], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("module_name", ["model.layers.0.input_layernorm", "model.layers.1.mlp.router"])
def test_norm_gate_and_router_keep_fp32_arithmetic_under_autocast(module_name):
    model = tiny_model()
    module = model.get_submodule(module_name)
    with torch.no_grad():
        generator = torch.Generator().manual_seed(29)
        for parameter in module.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.3)
        states = torch.randn((2, 3, model.config.hidden_size), generator=generator)
        expected = module(states)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = module(states)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_tied_embedding_checkpoint_reloads_with_one_weight(tmp_path):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.weight_loader import safe_open

    model = tiny_model(tie_word_embeddings=True)
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert {"lm_head.weight", "model.token_embedding.weight"} <= set(model.state_dict())

    path = tmp_path / "tied"
    model.save(path)
    write_tokenizer(path)
    with safe_open(path / "model.safetensors", framework="pt") as tensors:
        assert "model.token_embedding.weight" in tensors.keys()
        assert "lm_head.weight" not in tensors.keys()
    loaded = GPTQModel.load(str(path), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32)).model
    assert loaded.get_input_embeddings().weight is loaded.get_output_embeddings().weight
    ids = torch.tensor([[1, 5, 7]])
    with torch.inference_mode():
        torch.testing.assert_close(loaded(ids).logits, model(ids).logits)


def test_embedding_replacement_keeps_module_identity_and_serves_token_ids():
    model = tiny_model()
    original = model.get_input_embeddings()
    assert model.get_output_embeddings().weight is not original.weight
    assert original.node_name == "token_embedding"
    assert original.node_path == ".text.token_embedding"
    assert model.model.layers[0].self_attn.conv1d.node_path == ".text.layer.0.self_attn.conv1d"

    replacement = torch.nn.Embedding.from_pretrained(torch.ones_like(original.weight))
    model.set_input_embeddings(replacement)
    calls = []
    hooks = [
        table.register_forward_hook(lambda module, args, output: calls.append(module))
        for table in (original, replacement)
    ]
    try:
        with torch.inference_mode():
            model(torch.tensor([[1, 5, 7]]), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    assert calls == [replacement]
    assert replacement.node_name == original.node_name
    assert replacement.node_path == original.node_path


def test_flex_attention_backend_matches_eager():
    from gptqmodel.models.ports.runtime.import_utils import is_torch_flex_attn_available

    if not is_torch_flex_attn_available():
        pytest.skip("PyTorch flex attention is unavailable")
    eager = tiny_model(attn_implementation="eager")
    flex = tiny_model(attn_implementation="flex_attention")
    ids = torch.tensor([[1, 7, 9, 5]])
    with torch.no_grad():
        expected = eager(ids, use_cache=False).logits
        actual = flex(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def test_released_meta_model_matches_pinned_inventory_and_ignores_mtp():
    from pathlib import Path

    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key
    from tests.port_assets import read_port_json

    port = Path(__file__).resolve().parents[1] / "gptqmodel/models/ports/gigachat35"
    fixtures = port / "fixtures"
    config = GigaChat35Config.from_dict(read_port_json(fixtures / "released_config.json"))
    assert config.layer_types[3] == "full_attention"
    assert config.layer_types.count("full_attention") == 10
    assert config.num_nextn_predict_layers == 2
    with torch.device("meta"):
        model = GigaChat35ForCausalLM(config)
    released = read_port_json(fixtures / "released_shapes.json")
    expected = {
        canonicalize_checkpoint_key(key): value["shape"]
        for key, value in released.items()
    }
    actual = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert actual == expected
    assert len(actual) == 29425
    assert not any("weight_scale_inv" in key for key in actual)
    assert all(not key.startswith(("model.layers.40.", "model.layers.41.")) for key in actual)
    del model


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_load_keeps_router_fp32(tmp_path, dtype):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig

    source = tiny_model()
    router = source.model.layers[1].mlp.router
    with torch.no_grad():
        router.weight.fill_(1 + 2**-12)
        router.e_score_correction_bias.fill_(1 - 2**-14)
    path = tmp_path / "source"
    source.save(path)
    write_tokenizer(path)
    wrapper = GPTQModel.load(str(path), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=dtype))
    for index in range(1, source.config.layers_hidden):
        layer = wrapper.model.model.layers[index]
        expected = source.model.layers[index].mlp.router
        assert layer.self_attn.out.weight.dtype == dtype
        torch.testing.assert_close(layer.mlp.router.weight, expected.weight, rtol=0, atol=0)
        torch.testing.assert_close(
            layer.mlp.router.e_score_correction_bias, expected.e_score_correction_bias, rtol=0, atol=0
        )


def test_public_gptq_and_plain_awq_roundtrip(tmp_path):
    from safetensors.torch import load_file

    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig, GPTQConfig

    path = tmp_path / "source"
    source = tiny_model(first_k_dense_replace=1)
    for layer in source.model.layers:
        if hasattr(layer.mlp, "router"):
            layer.mlp.router.e_score_correction_bias.copy_(
                torch.tensor([0.000300013, -0.000500017, 0.000700019, -0.000900023])
            )
    source.save(path)
    write_tokenizer(path)
    original = {k: v.clone() for k, v in source.state_dict().items()}
    generator = torch.Generator().manual_seed(27)
    calibration_rows = torch.randint(4, source.config.vocab, (4, 1, 16), generator=generator)
    samples = [{"input_ids": row, "attention_mask": torch.ones_like(row)} for row in calibration_rows]
    ids = samples[0]["input_ids"]
    with torch.inference_mode():
        dense_logits = source(ids, use_cache=False).logits
        dense_tokens = source.generate(ids, max_new_tokens=4, do_sample=False, eos_token_id=None)
    assert torch.isfinite(dense_logits).all()
    assert dense_tokens.shape == (1, ids.shape[1] + 4)
    expected_modules = expected_quantized_modules(source.config)
    assert len(expected_modules) == 64
    for qcfg, folds, packed_type, method in [
        (
            GPTQConfig(
                bits=4,
                group_size=16,
                placement=PlacementConfig(device="cpu"),
                offload=OffloadConfig(path=str(tmp_path / 'offload-gptq')),
            ),
            None,
            TorchLinear,
            "gptq",
        ),
        (
            AWQConfig(
                bits=4,
                group_size=16,
                placement=PlacementConfig(device="cpu"),
                fallback=None,
                offload=OffloadConfig(path=str(tmp_path / 'offload-awq')),
            ),
            [],
            AwqTorchLinear,
            "awq",
        ),
    ]:
        wrapper = GPTQModel.load(str(path), quantization=qcfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16))
        if folds is not None:
            for layer in wrapper.model.model.layers:
                assert wrapper.awq_fold_declarations(layer) == folds
        wrapper.quantize(CalibrationConfig(dataset=samples, batch_size=1, min_length=1), backend=BACKEND.TORCH)
        packed = {
            name: module
            for name, module in wrapper.model.named_modules()
            if isinstance(module, BaseQuantLinear)
        }
        assert set(packed) == expected_modules
        assert len(packed) == 64
        assert all(type(module) is packed_type for module in packed.values())
        if folds is not None:
            for key, value in wrapper.model.state_dict().items():
                if "gate_up_projection" in key or "gate_down_projection" in key or ".router." in key:
                    if key in original:
                        torch.testing.assert_close(value, original[key].to(value.dtype), rtol=0, atol=0)
        with torch.inference_mode():
            logits = wrapper.model(ids, use_cache=False).logits
            tokens = wrapper.model.generate(ids, max_new_tokens=4, do_sample=False, eos_token_id=None)
            assert torch.isfinite(logits).all()
            assert logits.shape == dense_logits.shape
            assert tokens.shape == dense_tokens.shape
            assert tokens.min() >= 0 and tokens.max() < source.config.vocab
        target = tmp_path / f"saved-{method}"
        wrapper.save(str(target))
        assert (target / "config.json").is_file()
        payloads = list(target.glob("*.safetensors"))
        assert payloads
        assert not list(target.rglob("*.bin"))
        assert not list(target.rglob("*.pt"))
        assert not list(target.rglob("*.pth"))
        saved_keys = set(load_file(str(payloads[0])))
        assert {f"{name}.qweight" for name in expected_modules} <= saved_keys
        for dense_owner in (
            "model.layers.0.input_layernorm.gate_up_projection",
            "model.layers.0.input_layernorm.gate_down_projection",
            "model.layers.0.self_attn.conv1d",
            "model.layers.0.self_attn.in_proj_ba",
            "model.layers.1.mlp.router",
        ):
            assert f"{dense_owner}.weight" in saved_keys
            assert f"{dense_owner}.qweight" not in saved_keys
        reloaded = GPTQModel.load(
            str(target), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16), placement=PlacementConfig(device="cpu"),
        )
        reloaded_packed = {
            name: module
            for name, module in reloaded.model.named_modules()
            if isinstance(module, BaseQuantLinear)
        }
        assert set(reloaded_packed) == expected_modules
        assert len(reloaded_packed) == 64
        assert all(type(module) is packed_type for module in reloaded_packed.values())
        with torch.inference_mode():
            reloaded_logits = reloaded.model(ids, use_cache=False).logits
            reloaded_tokens = reloaded.model.generate(
                ids, max_new_tokens=4, do_sample=False, eos_token_id=None
            )
            torch.testing.assert_close(reloaded_logits, logits, rtol=0, atol=0)
            assert torch.equal(reloaded_tokens, tokens)


@pytest.mark.parametrize("method", ["gptq", "awq"])
def test_direct_query_branch_quantization_roundtrip(tmp_path, method):
    from safetensors.torch import load_file

    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig, GPTQConfig

    options = {
        "num_hidden_layers": 2,
        "full_attention_layers": [1],
        "first_k_dense_replace": 1,
        "q_lora_rank": None,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "n_group": 1,
        "topk_group": 1,
    }
    source = tiny_model(**options)
    attn = source.model.layers[1].self_attn
    assert hasattr(attn, "q")
    assert not hasattr(attn, "q_a_proj")
    path = tmp_path / "source"
    source.save(path)
    write_tokenizer(path)
    ids = torch.tensor([[1, 7, 9, 5, 12, 17, 21, 32, 15, 24, 36, 42, 51, 61, 11, 8]])
    samples = [{"input_ids": ids, "attention_mask": torch.ones_like(ids)}]
    with torch.inference_mode():
        dense_logits = source(ids, use_cache=False).logits
        dense_tokens = source.generate(ids, max_new_tokens=4, do_sample=False, eos_token_id=None)
    assert torch.isfinite(dense_logits).all()
    expected = expected_quantized_modules(source.config)
    assert len(expected) == 19
    if method == "gptq":
        qcfg = GPTQConfig(
            bits=4, group_size=16, placement=PlacementConfig(device="cpu"),
            offload=OffloadConfig(path=str(tmp_path / 'offload')),
        )
        packed_type = TorchLinear
    else:
        qcfg = AWQConfig(
            bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None,
            offload=OffloadConfig(path=str(tmp_path / 'offload')),
        )
        packed_type = AwqTorchLinear
    wrapper = GPTQModel.load(str(path), quantization=qcfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16))
    if method == "awq":
        for layer in wrapper.model.model.layers:
            assert wrapper.awq_fold_declarations(layer) == []
    wrapper.quantize(CalibrationConfig(dataset=samples, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = {
        name: module
        for name, module in wrapper.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(packed) == expected
    assert len(packed) == 19
    assert all(type(module) is packed_type for module in packed.values())
    with torch.inference_mode():
        logits = wrapper.model(ids, use_cache=False).logits
        tokens = wrapper.model.generate(ids, max_new_tokens=4, do_sample=False, eos_token_id=None)
    assert torch.isfinite(logits).all()
    assert logits.shape == dense_logits.shape
    assert tokens.shape == dense_tokens.shape
    assert tokens.min() >= 0 and tokens.max() < source.config.vocab
    saved = tmp_path / "saved"
    wrapper.save(str(saved))
    payloads = list(saved.glob("*.safetensors"))
    assert payloads
    saved_keys = set(load_file(str(payloads[0])))
    assert {f"{name}.qweight" for name in expected} <= saved_keys
    assert "model.layers.1.self_attn.q.qweight" in saved_keys
    assert "model.layers.1.self_attn.q_a_proj.weight" not in saved_keys
    reloaded = GPTQModel.load(
        str(saved), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16), placement=PlacementConfig(device="cpu"),
    )
    reloaded_packed = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, BaseQuantLinear)
    }
    assert set(reloaded_packed) == expected
    assert len(reloaded_packed) == 19
    assert all(type(module) is packed_type for module in reloaded_packed.values())
    with torch.inference_mode():
        reloaded_logits = reloaded.model(ids, use_cache=False).logits
        reloaded_tokens = reloaded.model.generate(
            ids, max_new_tokens=4, do_sample=False, eos_token_id=None
        )
        torch.testing.assert_close(reloaded_logits, logits, rtol=0, atol=0)
        assert torch.equal(reloaded_tokens, tokens)










def test_input_config_is_not_mutated_and_legacy_rope_is_converted():
    values = tiny_values()
    config = GigaChat35Config(**values)
    assert "rope_scaling" not in config.to_dict()
    assert config.rope_parameters["rope_type"] == "yarn"
    assert config.rope_parameters["partial_rotary_factor"] == 1.0
    copied = copy.deepcopy(values)
    GigaChat35Config(**copied)
    assert copied == values
    # Older exports may keep the original spelling beside the live parameters.
    exported = config.to_dict()
    exported["rope_scaling"] = {**values["rope_scaling"], "factor": 8.0}
    assert GigaChat35Config.from_dict(exported).rope_parameters == config.rope_parameters
