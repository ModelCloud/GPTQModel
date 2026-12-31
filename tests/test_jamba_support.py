# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPU coverage for the Jamba hybrid (Mamba + attention) quantization path.

The real `AI21-Jamba2-3B` checkpoint is GPU-evaluated by
`tests/models/test_jamba.py`. These tests keep the cheap contract checks on
CPU: the registry wiring, the module tree shape, the attention-layer replay
mask rebuild, and a tiny end-to-end GPTQ quantize/save/reload smoke run.
"""

import copy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from transformers import JambaConfig, JambaForCausalLM, PreTrainedTokenizerFast
from transformers.masking_utils import create_causal_mask

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, PlacementConfig, QuantizeConfig
from gptqmodel.models import auto
from gptqmodel.models.definitions.jamba import JambaQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.nn_modules.qlinear.torch import TorchLinear


@pytest.fixture(autouse=True)
def _pin_eager_torch_ssm_kernels():
    """Run this module's CPU forwards on the Torch SSM/DeltaNet reference.

    ``transformers`` binds ``causal_conv1d``/``mamba_ssm``/``fla`` at import time
    when the distribution is installed, and those implementations are CUDA-only.
    The invariants here feed CPU tensors, so pin the reference kept on
    ``__wrapped__`` (upstream precedent #5537) instead of failing on the device.
    """

    with eager_torch_ssm_kernels():
        yield

class _JambaReplayProbe(JambaQModel):
    """Minimal instance stand-in: the replay hook only needs `model.config`."""

    def __init__(self, model):
        object.__setattr__(self, "model", model)


_CALIBRATION_TEXTS = [
    "tiny jamba calibration sample one with enough tokens to survive minimum length filtering",
    "tiny jamba calibration sample two with repeated words to exercise the hybrid quant path",
    "another synthetic calibration example that is intentionally verbose so token filtering keeps it",
] * 2


def _tiny_jamba_config() -> JambaConfig:
    return JambaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_layer_offset=1,
        attn_layer_period=2,
        expert_layer_period=2,
        expert_layer_offset=1,
        # `JambaAttentionDecoderLayer` builds `JambaMLP` when the scheduled
        # expert count is 1, so a sparse layer needs at least two experts.
        num_experts=2,
        num_experts_per_tok=1,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_dt_rank=8,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


def _build_local_tokenizer(model_dir: Path) -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"])
    tokenizer.train_from_iterator(_CALIBRATION_TEXTS, trainer=trainer)
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    fast_tokenizer.save_pretrained(model_dir)
    return fast_tokenizer


def _build_tiny_jamba_fixture(model_dir: Path) -> PreTrainedTokenizerFast:
    model = JambaForCausalLM(_tiny_jamba_config())
    model.save_pretrained(model_dir)
    return _build_local_tokenizer(model_dir)


def _build_calibration_dataset(tokenizer: PreTrainedTokenizerFast, pad_tail: int = 0):
    dataset = []
    for text in _CALIBRATION_TEXTS:
        encoded = tokenizer(text, return_tensors="pt")
        attention_mask = encoded["attention_mask"].clone()
        if pad_tail > 0:
            attention_mask[0, -pad_tail:] = 0
        dataset.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": attention_mask,
            }
        )
    return dataset


def test_jamba_registry_selects_definition(tmp_path):
    from gptqmodel.models.ports.native.auto import CONFIG_MAPPING

    CONFIG_MAPPING["jamba"]().save(tmp_path)

    assert auto.MODEL_MAP["jamba"] is JambaQModel
    assert auto.check_and_get_model_definition(str(tmp_path), trust_remote_code=False) is JambaQModel


def test_jamba_definition_contract_and_module_tree():
    assert JambaQModel.layer_modules_strict is False
    assert JambaQModel.pre_lm_head_norm_module == "model.final_layernorm"
    assert JambaQModel.extract_layers_node() == ["model.layers"]
    assert JambaQModel.dynamic_expert_index == "num_experts"
    assert JambaQModel.moe_lifecycle_hooks is not None

    quantize_config = SimpleNamespace(dynamic=None)
    simple = JambaQModel.simple_layer_modules(_tiny_jamba_config(), quantize_config)
    full = JambaQModel.full_layer_modules(_tiny_jamba_config())

    assert simple == [
        ["self_attn.q", "self_attn.k", "self_attn.v"],
        ["self_attn.out"],
        ["mamba.in_proj"],
        ["mamba.x_proj"],
        ["mamba.out_proj"],
        [
            "mlp.experts.0.gate",
            "mlp.experts.1.gate",
            "mlp.experts.0.up",
            "mlp.experts.1.up",
        ],
        ["mlp.experts.0.down", "mlp.experts.1.down"],
        ["mlp.gate", "mlp.up"],
        ["mlp.down"],
    ]

    full_names = {name for block in full for name in block}
    assert "input_layernorm:!" in full_names
    assert "pre_ff_layernorm:!" in full_names
    assert "mlp.router:!" in full_names
    assert "mlp.experts.0.gate" in full_names
    assert "mlp.experts.0.down" in full_names
    # ``x_proj`` was declared as a quantizable mixer projection (#4245); the
    # mixer still consumes ``conv1d``/``dt_proj`` directly, so those stay dense.
    assert "mamba.x_proj" in full_names
    assert "mamba.conv1d:!" in full_names
    assert "mamba.dt_proj:!" in full_names


def test_jamba_moe_hooks_replay_every_routed_expert():
    """The declared MoE hooks must forward every routed expert during calibration."""

    from gptqmodel.models.ports.native.jamba.configuration_jamba import JambaConfig as LocalConfig
    from gptqmodel.models.ports.native.jamba.modeling_jamba import (
        JambaForCausalLM as NativeJambaForCausalLM,
    )
    from gptqmodel_torch.defusing import convert_model

    config = _tiny_jamba_config()
    # The definition tree describes the vendored runtime (`mlp`); the stock
    # Transformers class still names its FFN `feed_forward`.
    model = NativeJambaForCausalLM(LocalConfig.from_dict(config.to_dict())).eval()
    layer = model.model.layers[1]
    convert_model(model, cleanup_original=False)

    hooks = copy.copy(JambaQModel.moe_lifecycle_hooks)
    hooks.module_plan = ModulePlan.from_tree(JambaQModel.module_tree)
    moe_block = hooks.get_moe_block(layer, JambaQModel)
    assert moe_block is not None
    assert hooks.get_experts_module_name(moe_block) == "experts"

    names = [
        f"mlp.experts.{index}.{projection}"
        for index in range(config.num_experts)
        for projection in ("gate", "up", "down")
    ]
    subset = {name: layer.get_submodule(name) for name in names}

    class _Processor:
        def record_moe_root_input_feature(self, *args, **kwargs):
            return None

    class _Looper:
        def _set_processor_hooks_paused(self, *args, **kwargs):
            return None

    hidden = torch.randn(2, 3, config.hidden_size)
    output = hooks.forward_to_all_experts(
        moe_block,
        hidden,
        _Processor(),
        subset,
        names,
        moe_block.forward,
        JambaQModel,
        _Looper(),
    )
    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()


def test_jamba_replay_rebuilds_causal_mask_for_attention_layers():
    config = _tiny_jamba_config()
    model = JambaForCausalLM(config)
    qmodel = _JambaReplayProbe(model)

    hidden_states = torch.randn(1, 6, config.hidden_size)
    padding_mask = torch.ones(1, 6, dtype=torch.bool)
    padding_mask[0, -2:] = False
    position_ids = torch.arange(6).unsqueeze(0)

    attention_layer = model.model.layers[1]
    mamba_layer = model.model.layers[0]

    attn_inputs = JambaQModel.prepare_layer_replay_kwargs(
        qmodel,
        layer=attention_layer,
        layer_input=[hidden_states],
        additional_inputs={"attention_mask": padding_mask, "position_ids": position_ids},
        target_device=torch.device("cpu"),
    )
    expected = create_causal_mask(
        config=config,
        inputs_embeds=hidden_states,
        attention_mask=padding_mask,
        cache=None,
        position_ids=position_ids,
    )
    assert attn_inputs["attention_mask"].dtype == torch.bool
    assert attn_inputs["attention_mask"].shape == expected.shape
    assert torch.equal(attn_inputs["attention_mask"], expected)

    mamba_inputs = JambaQModel.prepare_layer_replay_kwargs(
        qmodel,
        layer=mamba_layer,
        layer_input=[hidden_states],
        additional_inputs={"attention_mask": padding_mask, "position_ids": position_ids},
        target_device=torch.device("cpu"),
    )
    assert torch.equal(mamba_inputs["attention_mask"], padding_mask)


def test_jamba_replay_mask_is_causal_not_bidirectional():
    """Guard the bug the replay override fixes: a raw 2D padding mask is not a causal mask."""

    config = _tiny_jamba_config()
    model = JambaForCausalLM(config).eval()
    attention_layer = model.model.layers[1]
    qmodel = _JambaReplayProbe(model)

    hidden_states = torch.randn(1, 6, config.hidden_size)
    padding_mask = torch.ones(1, 6, dtype=torch.bool)

    with torch.no_grad():
        rebuilt = JambaQModel.prepare_layer_replay_kwargs(
            qmodel,
            layer=attention_layer,
            layer_input=[hidden_states],
            additional_inputs={"attention_mask": padding_mask, "position_ids": None},
            target_device=torch.device("cpu"),
        )["attention_mask"]
        causal_output = attention_layer(
            hidden_states,
            attention_mask=rebuilt,
            position_ids=None,
            cache=None,
            use_cache=False,
        )
        bidirectional_output = attention_layer(
            hidden_states,
            attention_mask=padding_mask,
            position_ids=None,
            cache=None,
            use_cache=False,
        )

    assert not torch.allclose(causal_output, bidirectional_output)


def test_tiny_jamba_gptq_quantization_smoke(tmp_path: Path):
    # GPTQModel.load() validates the definition's `mamba-ssm` requirement and
    # raises PackageNotFoundError when its metadata is absent. Only this smoke
    # run loads a model; the CPU contract tests above do not need the package.
    pytest.importorskip("mamba_ssm")

    model_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"
    tokenizer = _build_tiny_jamba_fixture(model_dir)
    # Right-padded rows keep the attention replay mask rebuild on the hot path.
    calibration = _build_calibration_dataset(tokenizer, pad_tail=3)

    native = JambaForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    native.eval()

    model = GPTQModel.load(
        str(model_dir),
        quantization=QuantizeConfig(bits=4, group_size=32, desc_act=False, placement=PlacementConfig(device="cpu")),
        backend=BACKEND.TORCH,
    )
    model.quantize(
        CalibrationConfig(
            dataset=calibration,
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )
    model.save(quantized_dir)

    quantized = GPTQModel.load(str(quantized_dir), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
    modules = dict(quantized.model.named_modules())

    for name in (
        "model.layers.0.mamba.in_proj",
        "model.layers.0.mamba.out_proj",
        "model.layers.0.mlp.gate",
        "model.layers.0.mlp.down",
        "model.layers.1.self_attn.q",
        "model.layers.1.self_attn.k",
        "model.layers.1.self_attn.v",
        "model.layers.1.self_attn.out",
    ):
        assert isinstance(modules[name], TorchLinear), name

    for expert_index in range(_tiny_jamba_config().num_experts):
        for projection in ("gate", "up", "down"):
            name = f"model.layers.1.mlp.experts.{expert_index}.{projection}"
            assert isinstance(modules[name], TorchLinear), name

    # The top-k router is checkpoint-owned but intentionally stays unquantized.
    assert not isinstance(modules["model.layers.1.mlp.router"], TorchLinear)

    # ``x_proj`` is a declared quantizable mixer projection (#4245); the mixer
    # still consumes ``conv1d``/``dt_proj`` as dense weights, so those stay dense.
    assert isinstance(modules["model.layers.0.mamba.x_proj"], TorchLinear)
    assert isinstance(modules["model.layers.0.mamba.dt_proj"], torch.nn.Linear)
    assert isinstance(modules["model.layers.0.mamba.conv1d"], torch.nn.Conv1d)

    input_ids = tokenizer("tiny jamba calibration sample one", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        native_logits = native(input_ids=input_ids).logits
        quantized_logits = quantized.model(input_ids=input_ids).logits

    diff = (native_logits - quantized_logits).abs().mean().item()
    scale = native_logits.abs().mean().item()
    assert diff < 0.5 * scale, (diff, scale)

    # Cached decode must agree with the non-cached prefill path for the hybrid layers.
    cached = quantized.generate(input_ids=input_ids, max_new_tokens=6, do_sample=False, use_cache=True)
    uncached = quantized.generate(input_ids=input_ids, max_new_tokens=6, do_sample=False, use_cache=False)
    assert torch.equal(cached, uncached)


def test_recurrent_geometry_preserves_ffn_width_and_rank_checkpoint(tmp_path):
    from gptqmodel.models.ports.native.jamba.configuration_jamba import JambaConfig as LocalConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions
    from gptqmodel_torch.hybrid_config import jamba_config

    source = {
        "model_type": "jamba", "hidden_size": 48, "num_attention_heads": 4,
        "intermediate_size": 192, "mamba_expand": 3, "mamba_dt_rank": "auto",
    }
    cfg = LocalConfig(**source)
    assert cfg.mixer.time_step_rank == 3 and cfg.intermediate_size == 192
    cfg.mamba_expand = 4
    cfg.mamba_d_state = 12
    cfg.save(tmp_path)
    restored = LocalConfig.load(tmp_path, mixer={"conv_kernel": 7})
    assert restored.mixer.expand == 4 and restored.mixer.state_size == 12 and restored.mixer.conv_kernel == 7
    assert restored.to_dict()["mamba_d_conv"] == 7 and "mixer" not in restored.to_dict()
    runtime = model_dimensions(source)
    assert checkpoint_dimensions(runtime, source=source) == source
    settings = jamba_config(runtime)
    assert settings["intermediate_size"] == 192
    assert settings["mamba_settings"]["intermediate_size"] == 144
    assert "n_mamba_heads" not in cfg.mixer.to_checkpoint()


@pytest.mark.parametrize(("family", "model_name"), [("jamba", "JambaForCausalLM"), ("zamba", "ZambaForCausalLM")])
def test_shared_mamba_scan_uses_associative_cuda_prefill(family, model_name):
    from transformers.cache_utils import LinearAttentionCacheLayerMixin

    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    root = f"gptqmodel.models.ports.native.{family}"
    fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / f"{family}.json"
    spec = json.loads(fixture.read_text())
    config_class = getattr(importlib.import_module(f"{root}.{spec['config_module']}"), spec["config_class"])
    model_class = getattr(importlib.import_module(f"{root}.modeling_{family}"), model_name)
    sequential, parallel = (
        model_class(config_class.from_dict({**spec["config"], "use_associative_scan": enabled})).cuda().eval()
        for enabled in (False, True)
    )
    parallel.load_state_dict(sequential.state_dict(), strict=True)
    ids = torch.randint(3, 96, (2, 230), device="cuda", generator=torch.Generator(device="cuda").manual_seed(9))

    def prefill(model):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            out = model(ids[:, :101], use_cache=True)
        contractions = sum(event.count for event in profile.key_averages() if event.key == "aten::bmm")
        return out, contractions

    with torch.inference_mode():
        expected, old_contractions = prefill(sequential)
        before, new_contractions = prefill(parallel)
        torch.testing.assert_close(before.logits, expected.logits, atol=2e-6, rtol=1e-5)
        assert old_contractions - new_contractions >= 101
        for start, stop in ((101, 229), (229, 230)):
            run = {"use_cache": True}
            expected = sequential(ids[:, start:stop], cache=expected.cache, **run)
            actual = parallel(ids[:, start:stop], cache=before.cache, **run)
            torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=1e-5)
            for layer_index, layer in enumerate(actual.cache.layers):
                if isinstance(layer, LinearAttentionCacheLayerMixin):
                    torch.testing.assert_close(
                        actual.cache.get_recurrent_state(layer_index), expected.cache.get_recurrent_state(layer_index),
                        atol=2e-6, rtol=1e-5,
                    )
