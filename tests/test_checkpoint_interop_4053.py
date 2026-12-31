# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-interop regressions for issue #4053 (items 1-3).

Every case failed on the parent commit:

* an AutoAWQ checkpoint that declares ``modules_to_not_convert: ["down_proj"]``
  was loaded with a zero-filled AWQ placeholder (NaN output) because the loader
  ignored the key;
* re-saving a loaded v1 checkpoint after setting ``format = gptq_v2`` copied the
  old v1 qzeros under the v2 label;
* ``save_pretrained()`` on a loaded model wrote the kernel's converted v2
  qzeros while ``checkpoint_format`` still said v1.

The synthetic fixtures are CPU-only and use an independent dense oracle for the
AWQ case; the GPTQ cases compare logits before and after the round trip.
"""

import json
import os
import shutil
import types

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    GraniteConfig,
    GraniteForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
)

from gptqmodel import (
    BACKEND,
    CalibrationConfig,
    DtypeConfig,
    GPTQModel,
    HubConfig,
    KVCacheConfig,
    PlacementConfig,
    RadixConfig,
)
from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import pack_intweight
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT, QuantizeConfig
from gptqmodel.quantization.awq.utils.packing_utils import pack_awq
from gptqmodel.utils.gemv import calculate_zeros_width
from gptqmodel.utils.model import convert_gptq_v2_to_v1_format
from gptqmodel.utils.python import has_gil_disabled
from gptqmodel_torch import BatchingConfig
from tests.tiny_tokenizer import write_tiny_tokenizer


HIDDEN = 32
INTERMEDIATE = 64
VOCAB = 32
GROUP = 32
BITS = 4
# GEMV_FAST only supports the 128-wide group layout.
GEMV_FAST_GROUP = 128


def _save_tokenizer(directory):
    # #6386 rejects a tokenizer that cannot encode text; a three-token
    # `WordLevel` vocabulary is all-special and therefore unusable.
    write_tiny_tokenizer(directory, vocab_size=VOCAB)


def _tiny_llama(seed=0):
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(seed)
    return config, LlamaForCausalLM(config).half()


def _tiny_llama_gemv_fast(seed=0):
    """A tiny Llama whose linear shapes satisfy the GEMV_FAST 64/128 alignment."""

    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(seed)
    return config, LlamaForCausalLM(config).half()


def _model_device(model):
    """Device a direct forward must use.

    ``#4871`` stopped installing the per-module ``AlignDevicesHook`` for a
    single-device placement (the hooks pinned the model in a reference cycle),
    so nothing moves inputs to the accelerator any more; a direct forward has to
    pass them on the model's own device, as transformers and accelerate require
    (#4908). ``generate()`` is unaffected because transformers moves its inputs.
    """

    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _logits(model):
    input_ids = torch.tensor([[1, 3, 4, 5]], device=_model_device(model))
    with torch.inference_mode():
        return model(input_ids=input_ids, use_cache=False).logits.float()


def _relative_error(reference, actual):
    return (reference - actual).abs().max().item() / reference.abs().max().item()


def _build_awq_checkpoint(path):
    """Write an AWQ checkpoint whose ``down_proj`` is deliberately dense."""

    os.makedirs(path, exist_ok=True)
    config, dense = _tiny_llama()
    state = {name: value.clone() for name, value in dense.state_dict().items()}
    oracle = LlamaForCausalLM(config).half()
    oracle.load_state_dict(dense.state_dict())

    for name, linear in list(dense.named_modules()):
        if not isinstance(linear, torch.nn.Linear) or name == "lm_head":
            continue
        if name.endswith("mlp.down_proj"):
            # The producer left this module unquantized; its dense weight must
            # survive the load instead of becoming a zero-filled AWQ placeholder.
            continue
        out_features, in_features = linear.out_features, linear.in_features
        groups = in_features // GROUP
        codes = torch.randint(0, 1 << BITS, (in_features, out_features), dtype=torch.int32)
        zeros = torch.randint(0, 1 << BITS, (groups, out_features), dtype=torch.int32)
        scales = (torch.rand(groups, out_features) * 0.02 + 0.001).half()
        qweight, qzeros = pack_awq(codes, zeros, BITS)
        state[f"{name}.qweight"] = qweight
        state[f"{name}.qzeros"] = qzeros
        state[f"{name}.scales"] = scales
        state.pop(f"{name}.weight", None)

        # Independent dense oracle: (code - zero) * scale, expanded per group.
        expanded_zeros = zeros.repeat_interleave(GROUP, dim=0).to(torch.float32)
        expanded_scales = scales.repeat_interleave(GROUP, dim=0).to(torch.float32)
        weight = (codes.to(torch.float32) - expanded_zeros) * expanded_scales
        oracle.get_submodule(name).weight.data.copy_(weight.t().to(torch.float16))

    save_file(
        {name: value.contiguous() for name, value in state.items()},
        os.path.join(path, "model.safetensors"),
        metadata={"format": "pt"},
    )
    config.architectures = ["LlamaForCausalLM"]
    config.quantization_config = {
        "quant_method": "awq",
        "bits": BITS,
        "group_size": GROUP,
        "zero_point": True,
        "version": "gemm",
        "modules_to_not_convert": ["down_proj"],
    }
    config.save_pretrained(path)
    _save_tokenizer(path)
    return oracle


def _build_awq_gemv_fast_checkpoint(path):
    """Write an AutoAWQ ``version: gemv_fast`` checkpoint with no ``pack_dtype``."""

    os.makedirs(path, exist_ok=True)
    config, dense = _tiny_llama_gemv_fast()
    state = {name: value.clone() for name, value in dense.state_dict().items()}
    oracle = LlamaForCausalLM(config).half()
    oracle.load_state_dict(dense.state_dict())

    for name, linear in list(dense.named_modules()):
        if not isinstance(linear, torch.nn.Linear) or name == "lm_head":
            continue
        out_features, in_features = linear.out_features, linear.in_features
        groups = in_features // GEMV_FAST_GROUP
        codes = torch.randint(0, 1 << BITS, (out_features, in_features), dtype=torch.int32)
        zeros = torch.randint(0, 1 << BITS, (groups, out_features), dtype=torch.int32)
        # Powers of two are exact in FP16, so the stored scale never rounds the
        # independent dense oracle.
        scales = torch.full((groups, out_features), 2.0**-9, dtype=torch.float16)
        padded_groups = calculate_zeros_width(in_features, GEMV_FAST_GROUP) * (32 // BITS)
        scales_buf = torch.zeros((padded_groups, out_features), dtype=torch.float16)
        offsets_buf = torch.zeros_like(scales_buf)
        scales_buf[:groups] = scales
        offsets_buf[:groups] = (-scales.float() * zeros.float()).to(torch.float16)

        state[f"{name}.qweight"] = pack_intweight(codes, interleave=4, kstride=64)
        state[f"{name}.scales"] = scales_buf
        state[f"{name}.qzeros"] = offsets_buf
        state.pop(f"{name}.weight", None)

        group_index = torch.arange(in_features) // GEMV_FAST_GROUP
        weight = (
            codes.float() - zeros.float().index_select(0, group_index).t()
        ) * scales.float().index_select(0, group_index).t()
        oracle.get_submodule(name).weight.data.copy_(weight.to(torch.float16))

    save_file(
        {name: value.contiguous() for name, value in state.items()},
        os.path.join(path, "model.safetensors"),
        metadata={"format": "pt"},
    )
    config.architectures = ["LlamaForCausalLM"]
    config.quantization_config = {
        "quant_method": "awq",
        "bits": BITS,
        "group_size": GEMV_FAST_GROUP,
        "zero_point": True,
        "version": "gemv_fast",
    }
    config.save_pretrained(path)
    _save_tokenizer(path)
    return oracle


def _build_gptq_v1_checkpoint(path, tiny_model=None):
    """Write a v1 GPTQ checkpoint and return its qzeros for byte assertions."""

    os.makedirs(path, exist_ok=True)
    config, model = tiny_model or _tiny_llama()
    qcfg = QuantizeConfig(bits=BITS, group_size=GROUP, desc_act=False, sym=True, format=FORMAT.GPTQ)
    for name, linear in list(model.named_modules()):
        if not isinstance(linear, torch.nn.Linear) or name == "lm_head":
            continue
        quant = TorchLinear(
            bits=BITS,
            group_size=GROUP,
            desc_act=False,
            sym=True,
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=False,
            format=FORMAT.GPTQ_V2,
        )
        scales = torch.full((linear.out_features, linear.in_features // GROUP), 0.01)
        zeros = torch.full_like(scales, 8)
        quant.pack_original(linear, scales, zeros)
        model.set_submodule(name, quant)
    convert_gptq_v2_to_v1_format(model)
    # The module was constructed for the v2 export format; after the explicit
    # conversion it holds v1 words and must emit them under the v1 label.
    for module in model.modules():
        if isinstance(module, TorchLinear):
            module._checkpoint_format_on_disk = FORMAT.GPTQ

    state = {name: value.clone() for name, value in model.state_dict().items()}
    save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    config.architectures = [type(model).__name__]
    config.save_pretrained(path)
    qcfg.save(path)
    _save_tokenizer(path)
    return state


def _load(path, backend=BACKEND.GPTQ_TORCH, device="cpu"):
    return GPTQModel.load(
        path,
        backend=backend,
        placement=PlacementConfig(device=device),
        dtypes=DtypeConfig(compute=torch.float16),
        hub=HubConfig(offline=True),
    )


def test_awq_modules_to_not_convert_keeps_dense_module(tmp_path):
    source = tmp_path / "awq"
    oracle = _build_awq_checkpoint(str(source))

    model = _load(str(source), backend=BACKEND.AWQ_TORCH)
    down_proj = model.model.model.layers[0].mlp.down

    assert type(down_proj) is torch.nn.Linear
    torch.testing.assert_close(down_proj.weight, oracle.model.layers[0].mlp.down_proj.weight, rtol=0, atol=0)
    logits = _logits(model.model)
    assert torch.isfinite(logits).all()
    assert _relative_error(_logits(oracle), logits) < 2e-3


    target = tmp_path / "awq-resaved"
    model.save(str(target))
    reloaded = _load(str(target), backend=BACKEND.AWQ_TORCH)
    assert type(reloaded.model.model.layers[0].mlp.down) is torch.nn.Linear
    torch.testing.assert_close(_logits(reloaded.model), logits, rtol=0, atol=0)


def test_autoawq_gemv_fast_version_loads_without_pack_dtype(tmp_path):
    """#6181: AutoAWQ ``version: gemv_fast`` must default to int16-packed words."""

    source = tmp_path / "awq_gemv_fast"
    oracle = _build_awq_gemv_fast_checkpoint(str(source))

    model = _load(str(source), backend=BACKEND.AUTO)

    assert model.quantize_config.format == FORMAT.GEMV_FAST
    assert model.quantize_config.pack_dtype == torch.int16
    query = model.model.model.layers[0].self_attn.q
    assert type(query).__name__ == "AwqGEMVFastTorchLinear"
    assert query.qweight.dtype == torch.int16

    logits = _logits(model.model)
    assert torch.isfinite(logits).all()
    assert _relative_error(_logits(oracle), logits) < 2e-3


def test_optimum_inclusion_list_restricts_quantization():
    config = QuantizeConfig.from_quant_config(
        {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": 128,
            "sym": True,
            "desc_act": False,
            "modules_in_block_to_quantize": [["self_attn.q_proj"], ["mlp.down_proj"]],
        }
    )

    assert config.external_module_inclusions() == ("self_attn.q_proj", "mlp.down_proj")


def test_optimum_released_inclusion_selects_actual_canonical_module(tmp_path):
    source = tmp_path / "gptq"
    config, base = _tiny_llama()
    dense = {name: value.clone() for name, value in base.state_dict().items()}
    packed = _build_gptq_v1_checkpoint(str(source), tiny_model=(config, base))
    query = "model.layers.0.self_attn.q_proj"
    dense.pop(query + ".weight")
    state = {**dense, **{name: value for name, value in packed.items() if name.startswith(query + ".")}}
    save_file(state, source / "model.safetensors", metadata={"format": "pt"})
    config_file = source / "quantize_config.json"
    payload = json.loads(config_file.read_text(encoding="utf-8"))
    payload["modules_in_block_to_quantize"] = [["self_attn.q_proj"]]
    config_file.write_text(json.dumps(payload), encoding="utf-8")

    model = _load(str(source))
    live_query = model.model.model.layers[0].self_attn.q
    live_up = model.model.model.layers[0].mlp.up
    assert isinstance(live_query, TorchLinear)
    torch.testing.assert_close(live_query.qweight, state[query + ".qweight"], rtol=0, atol=0)
    assert type(live_up) is torch.nn.Linear
    torch.testing.assert_close(live_up.weight, dense["model.layers.0.mlp.up_proj.weight"], rtol=0, atol=0)
    logits = _logits(model.model)
    assert logits.isfinite().all()

    target = tmp_path / "gptq-resaved"
    model.save(str(target))
    reloaded = _load(str(target))
    assert isinstance(reloaded.model.model.layers[0].self_attn.q, TorchLinear)
    assert type(reloaded.model.model.layers[0].mlp.up) is torch.nn.Linear
    torch.testing.assert_close(_logits(reloaded.model), logits, rtol=0, atol=0)


def test_awq_missing_qweight_is_rejected(tmp_path):
    source = tmp_path / "awq_missing"
    _build_awq_checkpoint(str(source))
    state = load_file(str(source / "model.safetensors"))
    state.pop("model.layers.0.self_attn.q_proj.qweight")
    save_file(state, str(source / "model.safetensors"), metadata={"format": "pt"})

    with pytest.raises(ValueError, match="Missing required quantized weights"):
        _load(str(source), backend=BACKEND.AWQ_TORCH)


def test_resave_v1_to_v2_converts_qzeros(tmp_path):
    source = tmp_path / "v1"
    _build_gptq_v1_checkpoint(str(source))
    model = _load(str(source))
    reference = _logits(model.model)

    model.quantize_config.format = FORMAT.GPTQ_V2
    target = tmp_path / "v2"
    model.save(str(target))

    # The fixture is a released checkpoint (q_proj); GPT-QModel exports the
    # canonical runtime spelling (q).
    source_qzeros = load_file(str(source / "model.safetensors"))[
        "model.layers.0.self_attn.q_proj.qzeros"
    ]
    saved_qzeros = load_file(str(target / "model.safetensors"))[
        "model.layers.0.self_attn.q.qzeros"
    ]
    # v1 stores (zero_point - 1); v2 stores the logical zero point.
    assert not torch.equal(source_qzeros, saved_qzeros)

    reloaded = _load(str(target))
    assert _relative_error(reference, _logits(reloaded.model)) < 1e-5


def test_resave_refuses_unconvertible_format_change(tmp_path):
    source = tmp_path / "v1"
    _build_gptq_v1_checkpoint(str(source))
    model = _load(str(source))
    model.quantize_config.format = FORMAT.MARLIN

    with pytest.raises(ValueError, match="requires re-quantization"):
        model.save(str(tmp_path / "marlin"))


def test_save_pretrained_emits_checkpoint_qzeros(tmp_path):
    source = tmp_path / "v1"
    state = _build_gptq_v1_checkpoint(str(source))
    model = _load(str(source))
    reference = _logits(model.model)

    target = tmp_path / "hf"
    model.model.save(str(target))
    shutil.copy(source / "quantize_config.json", target / "quantize_config.json")
    _save_tokenizer(str(target))

    saved_qzeros = load_file(str(target / "model.safetensors"))[
        "model.layers.0.self_attn.q.qzeros"
    ]
    # The in-memory kernel converted v1 -> v2; the serialized checkpoint must
    # still carry the v1 words named by `checkpoint_format: gptq`. The fixture
    # uses the released q_proj key while the export uses the canonical q key.
    assert torch.equal(saved_qzeros, state["model.layers.0.self_attn.q_proj.qzeros"])

    reloaded = _load(str(target))
    assert _relative_error(reference, _logits(reloaded.model)) < 1e-5


def _hf_bridge_checkpoint(path, *, backend=None):
    """A tiny GPTQ checkpoint the Transformers GPTQ bridge can load."""

    _build_gptq_v1_checkpoint(path)
    config_path = os.path.join(path, "config.json")
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    quantization_config = {
        "quant_method": "gptq",
        "bits": BITS,
        "group_size": GROUP,
        "desc_act": False,
        "sym": True,
        "checkpoint_format": "gptq",
    }
    if backend is not None:
        quantization_config["backend"] = backend
    config["quantization_config"] = quantization_config
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    return str(path)


def _hf_bridge_load(path, device):
    from transformers import AutoModelForCausalLM

    if torch.device(device).type == "cpu":
        return AutoModelForCausalLM.from_pretrained(
            str(path),
            dtype=torch.float16,
            local_files_only=True,
        )

    # The HF bridge picks the kernel for the device the load targets. A plain
    # ``from_pretrained`` loads on CPU, where a pinned Marlin/ExLlamaV2 backend
    # is rejected, and ``.to()`` only moves modules afterwards. Accelerator
    # loads therefore need Transformers' ``device_map``, which requires the
    # optional ``accelerate`` package since #6473 (see #6527).
    pytest.importorskip("accelerate")
    return AutoModelForCausalLM.from_pretrained(
        str(path),
        dtype=torch.float16,
        local_files_only=True,
        device_map={"": device},
    )


def _tiny_llama_non_aligned_intermediate():
    """A tiny Llama whose gate/up projections are 48 wide (not 32-aligned)."""

    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(0)
    return config, LlamaForCausalLM(config).half()


def _legacy_quantize_config():
    """A ``quantize_config.json`` shaped like a pre-#2983 GPT-QModel 5.x save."""

    return {
        "bits": BITS,
        "group_size": GROUP,
        "desc_act": False,
        "sym": True,
        "quant_method": "gptq",
        "checkpoint_format": "gptq",
        "meta": {
            "quantizer": ["gptqmodel:5.1.0-dev"],
            "uri": "https://github.com/modelcloud/gptqmodel",
            "damp_percent": 0.05,
            "damp_auto_increment": 0.01,
            "static_groups": False,
            "true_sequential": True,
            "mse": 0.0,
            "v2": False,
            "v2_alpha": 0.25,
            "act_group_aware": True,
            "pack_impl": "cpu",
        },
    }


def _build_legacy_qzeros_checkpoint(tmp_path):
    """Write current-format and pre-#2983 floor-width copies of one checkpoint."""

    current_dir = tmp_path / "current"
    legacy_dir = tmp_path / "legacy"
    _, model = _tiny_llama_non_aligned_intermediate()
    model.save_pretrained(current_dir)
    _save_tokenizer(current_dir)

    wrapped = GPTQModel.load(
        str(current_dir),
        quant=QuantizeConfig(
            bits=BITS, group_size=GROUP, desc_act=False, sym=True, placement=PlacementConfig(device="cpu"),
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    wrapped.quantize(
        CalibrationConfig(
            dataset=[
                {
                    "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]),
                    "attention_mask": torch.ones((1, 8), dtype=torch.long),
                }
            ],
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    wrapped.save(current_dir)

    shutil.copytree(current_dir, legacy_dir)
    checkpoint_path = os.path.join(legacy_dir, "model.safetensors")
    state = load_file(checkpoint_path)
    legacy_state = {}
    for name, tensor in state.items():
        if name.endswith(".qzeros"):
            out_features = state[name[: -len(".qzeros")] + ".scales"].shape[1]
            legacy_cols = out_features // 32 * BITS
            if legacy_cols < tensor.shape[1]:
                # Symmetric GPTQ stores the same zero word in every lane; the
                # pre-#2983 writer simply omitted the final partial word group.
                assert torch.equal(
                    tensor, torch.full_like(tensor, 0x77777777)
                ), name
                tensor = tensor[:, :legacy_cols].contiguous()
        legacy_state[name] = tensor
    save_file(legacy_state, checkpoint_path, metadata={"format": "pt"})

    legacy_payload = _legacy_quantize_config()
    with open(os.path.join(legacy_dir, "quantize_config.json"), "w", encoding="utf-8") as handle:
        json.dump(legacy_payload, handle, indent=2)
    config_path = os.path.join(legacy_dir, "config.json")
    with open(config_path, encoding="utf-8") as handle:
        legacy_config = json.load(handle)
    legacy_config["quantization_config"] = {
        **legacy_payload,
        # The HF bridge needs an explicit CPU kernel: AUTO would select the
        # AVX512 kernel, which rejects 48-wide out_features.
        "backend": "gptq_torch",
    }
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(legacy_config, handle, indent=2)

    # The current copy also needs the CPU kernel for the HF comparison.
    current_config_path = os.path.join(current_dir, "config.json")
    with open(current_config_path, encoding="utf-8") as handle:
        current_config = json.load(handle)
    current_config["quantization_config"]["backend"] = "gptq_torch"
    with open(current_config_path, "w", encoding="utf-8") as handle:
        json.dump(current_config, handle, indent=2)
    return current_dir, legacy_dir


def _quant_module(model):
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear

    modules = [module for module in model.modules() if isinstance(module, BaseQuantLinear)]
    assert modules, "the bridge did not install a GPT-QModel kernel"
    return modules[0]


def test_legacy_floor_width_qzeros_loads_and_pads(tmp_path):
    """Issue #6178: GPTQModel.load must restore the dropped symmetric tail."""

    current_dir, legacy_dir = _build_legacy_qzeros_checkpoint(tmp_path)
    legacy = _load(str(legacy_dir))
    current = _load(str(current_dir))

    gate = legacy.model.model.layers[0].mlp.gate
    # gate (released gate_proj) out_features=48: 4 legacy words -> 6 current words.
    assert tuple(gate.qzeros.shape) == (1, 6)
    assert torch.equal(
        gate.qzeros,
        torch.full((1, 6), -2004318072, dtype=torch.int32),
    )
    # The checkpoint layout stays v1 (zero_point - 1) and current width.
    saved = legacy.model.state_dict()["model.layers.0.mlp.gate.qzeros"]
    assert tuple(saved.shape) == (1, 6)
    assert torch.equal(saved, torch.full((1, 6), 0x77777777, dtype=torch.int32))

    assert torch.equal(_logits(legacy.model), _logits(current.model))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_legacy_floor_width_qzeros_loads_through_hf_bridge(tmp_path, device):
    """Issue #6178: Transformers' bridge must accept the legacy width too."""

    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    current_dir, legacy_dir = _build_legacy_qzeros_checkpoint(tmp_path)
    released = {
        "token_embedding": "embed_tokens",
        "q": "q_proj", "k": "k_proj", "v": "v_proj", "out": "o_proj",
        "gate": "gate_proj", "up": "up_proj", "down": "down_proj",
    }
    legacy_path = legacy_dir / "model.safetensors"
    legacy_state = load_file(legacy_path)
    save_file(
        {".".join(released.get(part, part) for part in name.split(".")): tensor
         for name, tensor in legacy_state.items()},
        legacy_path,
        metadata={"format": "pt"},
    )
    legacy = _hf_bridge_load(legacy_dir, device)
    current = _hf_bridge_load(current_dir, device)

    native = _load(str(current_dir), device=device)
    expected = load_file(current_dir / "model.safetensors")["model.layers.0.self_attn.q.qweight"]
    assert torch.equal(current.model.layers[0].self_attn.q_proj.qweight.cpu(), expected)
    native_logits = _logits(native.model)
    assert torch.isfinite(_logits(current)).all()
    torch.testing.assert_close(_logits(current), native_logits, rtol=0, atol=0)

    gate = legacy.model.layers[0].mlp.gate_proj
    assert tuple(gate.qzeros.shape) == (1, 6)
    assert torch.equal(
        gate.qzeros.cpu(),
        torch.full((1, 6), -2004318072, dtype=torch.int32),
    )
    assert torch.equal(_logits(legacy), _logits(current))


    config_path = current_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["quantization_config"]["meta"]["gptqmodel_export_id"] = "different-export"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(RuntimeError, match="different GPT-QModel export"):
        _hf_bridge_load(current_dir, device)


@pytest.mark.parametrize("shard_id", [True, False])
def test_canonical_bridge_without_config_export_id(tmp_path, shard_id):
    """Only exports without an identifier on either side qualify as legacy."""

    current_dir, _ = _build_legacy_qzeros_checkpoint(tmp_path)
    config_path = current_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["quantization_config"]["meta"].pop("gptqmodel_export_id")
    config_path.write_text(json.dumps(config), encoding="utf-8")

    if shard_id:
        with pytest.raises(RuntimeError, match="missing from the loaded config"):
            _hf_bridge_load(current_dir, "cpu")
        return

    # Without either identifier the canonical keys still need restoration.
    path = current_dir / "model.safetensors"
    state = load_file(path)
    path.unlink()
    save_file(state, path, metadata={"format": "pt"})
    restored = _hf_bridge_load(current_dir, "cpu")
    expected = state["model.layers.0.self_attn.q.qweight"]
    assert torch.equal(restored.model.layers[0].self_attn.q_proj.qweight, expected)
    torch.testing.assert_close(_logits(restored), _logits(_load(str(current_dir)).model), rtol=0, atol=0)


def test_legacy_floor_width_asymmetric_qzeros_rejected(tmp_path):
    """The truncated tail is unrecoverable when ``sym=False``."""

    _, legacy_dir = _build_legacy_qzeros_checkpoint(tmp_path)
    quant_config_path = os.path.join(legacy_dir, "quantize_config.json")
    with open(quant_config_path, encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["sym"] = False
    with open(quant_config_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    config_path = os.path.join(legacy_dir, "config.json")
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    config["quantization_config"]["sym"] = False
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    with pytest.raises(ValueError, match="legacy pre-#2983 GPTQ qzeros layout"):
        _load(str(legacy_dir))
    with pytest.raises(ValueError, match="legacy pre-#2983 GPTQ qzeros layout"):
        _hf_bridge_load(legacy_dir, "cpu")


def test_hf_bridge_save_pretrained_writes_reloadable_checkpoint(tmp_path):
    """Issue #6137: the bridge writer must emit an ordinary checkpoint payload.

    A checkpoint-layout kernel can rebuild the on-disk words, so the bridge's
    instance guard only changes the writer's scope: the payload keeps the
    source qweight/qzeros shapes and drops the runtime ``qzeros_format`` marker
    (#4155). Both loaders must then read it back.
    """

    from gptqmodel.utils.checkpoint_state import is_checkpoint_serialization

    source = _hf_bridge_checkpoint(tmp_path / "source", backend="torch")
    model = _hf_bridge_load(source, "cpu")
    module = _quant_module(model)
    assert type(module).__name__ == "TorchLinear", (
        f"expected the checkpoint-layout Torch kernel, got {type(module).__name__}"
    )
    reference = _logits(model)

    target = tmp_path / "saved"
    model.save_pretrained(str(target))
    assert is_checkpoint_serialization() is False

    source_state = load_file(os.path.join(source, "model.safetensors"))
    saved_state = load_file(str(target / "model.safetensors"))
    for key, tensor in source_state.items():
        if "layers.0.self_attn.q_proj." not in key or key.endswith("qzeros_format"):
            continue
        assert key in saved_state, f"save_pretrained dropped {key}"
        assert torch.equal(saved_state[key], tensor), (
            f"save_pretrained rewrote {key}: {tuple(saved_state[key].shape)} "
            f"!= {tuple(tensor.shape)}"
        )
    assert not any(key.endswith("qzeros_format") for key in saved_state), (
        "save_pretrained wrote the runtime qzeros_format marker"
    )
    # The read-only collection PEFT performs must still see the marker.
    assert any(key.endswith("qzeros_format") for key in model.state_dict())

    # The HF writer does not copy tokenizer/quantize files; add them so the
    # native loader can read the same tensor payload.
    shutil.copy(source + "/quantize_config.json", target / "quantize_config.json")
    _save_tokenizer(str(target))
    reloaded = _load(str(target))
    assert _relative_error(reference, _logits(reloaded.model)) < 1e-5

    hf_reloaded = _hf_bridge_load(target, "cpu")
    assert _relative_error(reference, _logits(hf_reloaded)) < 1e-5


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("backend", "kernel"),
    [("marlin", "MarlinLinear"), ("exllama_v2", "ExllamaV2Linear")],
)
def test_hf_bridge_save_pretrained_refuses_runtime_layout(tmp_path, backend, kernel):
    """Issue #6137: an irreversible runtime layout must refuse the HF writer.

    Before #4620 removed the class-wide guard, ``save_pretrained`` ran inside
    ``checkpoint_serialization()`` and these kernels raised. The bridge now
    marks only the loaded instance, leaving Transformers untouched.
    """

    if not torch.cuda.is_available():
        pytest.skip("a Marlin/ExLlamaV2 runtime needs a CUDA device")

    from gptqmodel.utils.checkpoint_state import is_checkpoint_serialization

    source = _hf_bridge_checkpoint(tmp_path / "source", backend=backend)
    model = _hf_bridge_load(source, "cuda:0")
    module = _quant_module(model)
    assert type(module).__name__ == kernel, (
        f"expected {kernel}, got {type(module).__name__}"
    )
    assert getattr(module, "_marlin_repacked", False) or getattr(
        module, "_native_shuffled", False
    )

    target = tmp_path / "saved"
    with pytest.raises(RuntimeError, match="cannot be reconstructed"):
        model.save_pretrained(str(target))
    assert is_checkpoint_serialization() is False
    assert not (target / "model.safetensors").exists(), (
        "the refused save still published a checkpoint payload"
    )

    # PEFT's read-only state_dict() keeps working, and it marks the payload so
    # a copy cannot be mistaken for a checkpoint.
    state = model.state_dict()
    assert state["model.layers.0.self_attn.q_proj.qzeros_format"].item() == 0


@pytest.mark.cuda
@pytest.mark.parametrize(
    "backend",
    [BACKEND.MARLIN, BACKEND.EXLLAMA_V2],
    ids=["marlin", "exllama_v2"],
)
def test_native_writer_still_saves_runtime_layout_kernel(tmp_path, backend):
    """Issue #6137: the guard must not reach ``GPTQModel.save()``.

    The writer builds an export shell from the source checkpoint, so the live
    kernel may keep its runtime layout while the published payload stays
    loadable.
    """

    if not torch.cuda.is_available():
        pytest.skip("a Marlin/ExLlamaV2 runtime needs a CUDA device")

    source = _hf_bridge_checkpoint(tmp_path / "source")
    model = GPTQModel.load(
        source,
        backend=backend,
        placement=PlacementConfig(device="cuda:0"),
        dtypes=DtypeConfig(compute=torch.float16),
        hub=HubConfig(offline=True),
    )
    reference = _logits(model.model)

    target = tmp_path / "native"
    model.save(str(target))
    reloaded = GPTQModel.load(
        str(target),
        backend=backend,
        placement=PlacementConfig(device="cuda:0"),
        dtypes=DtypeConfig(compute=torch.float16),
        hub=HubConfig(offline=True),
    )
    assert _relative_error(reference, _logits(reloaded.model)) < 1e-5


@pytest.mark.parametrize(
    ("backend", "device"),
    [
        (BACKEND.GPTQ_TORCH, "cpu"),
        (BACKEND.GPTQ_TORCH, "cuda"),
    ],
    ids=["gptq_torch", "gptq_torch_cuda"],
)
def test_load_state_dict_round_trip_preserves_v1_model(tmp_path, backend, device):
    """`load_state_dict(model.state_dict())` must be an identity on a v1 model.

    `state_dict()` emits checkpoint-layout v1 qzeros, but the Torch
    kernels decode v2. Copying the words back unchanged shifted every zero
    point by one while `strict=True` reported success.
    """

    if device == "cuda" and (
        not torch.cuda.is_available() or torch.version.hip is not None
    ):
        pytest.skip("CUDA round trip requires a CUDA device")

    source = tmp_path / "v1"
    state = _build_gptq_v1_checkpoint(str(source))
    model = _load(str(source), backend=backend, device=device)
    reference = _logits(model.model)

    source_qzeros_key = "model.layers.0.self_attn.q_proj.qzeros"
    runtime_qzeros_key = "model.layers.0.self_attn.q.qzeros"
    round_trip = model.model.state_dict()
    assert torch.equal(round_trip[runtime_qzeros_key].cpu(), state[source_qzeros_key])

    result = model.model.load_state_dict(round_trip)
    assert not result.missing_keys and not result.unexpected_keys

    module = model.model.model.layers[0].self_attn.q
    assert module.qzero_format() == 2
    assert _relative_error(reference, _logits(model.model)) < 1e-6
    # The live buffer holds v2 words; the next state_dict must still emit the
    # same checkpoint v1 words as the original file.
    assert torch.equal(
        model.model.state_dict()[runtime_qzeros_key].cpu(), state[source_qzeros_key]
    )


def test_partial_load_state_dict_keeps_runtime_qzeros_layout(tmp_path):
    """A load without `qzeros` must not relabel the live v2 words as v1.

    PEFT adapters and other partial loads carry no quantized tensors. The old
    hook reset `_qzeros_format` from the checkpoint format anyway, so the next
    save wrote v2 words under the v1 label and the reload was garbage.
    """

    source = tmp_path / "v1"
    state = _build_gptq_v1_checkpoint(str(source))
    model = _load(str(source))
    reference = _logits(model.model)

    source_qzeros_key = "model.layers.0.self_attn.q_proj.qzeros"
    runtime_qzeros_key = "model.layers.0.self_attn.q.qzeros"
    module = model.model.model.layers[0].self_attn.q
    live_words = module.qzeros.clone()
    assert module.qzero_format() == 2

    model.model.load_state_dict({}, strict=False)

    assert module.qzero_format() == 2
    assert torch.equal(module.qzeros, live_words)
    assert _relative_error(reference, _logits(model.model)) < 1e-6
    # The next checkpoint write must still emit the original v1 words.
    assert torch.equal(
        model.model.state_dict()[runtime_qzeros_key], state[source_qzeros_key]
    )

    target = tmp_path / "hf"
    model.model.save(str(target))
    saved_qzeros = load_file(str(target / "model.safetensors"))[runtime_qzeros_key]
    assert torch.equal(saved_qzeros, state[source_qzeros_key])


def test_optimized_torch_linear_model_pickles(tmp_path, monkeypatch):
    """`torch.save(model)` must survive `optimize()`'s compiled callable."""

    import gptqmodel.nn_modules.qlinear.torch as torch_qlinear

    monkeypatch.setattr(torch_qlinear, "has_gil_disabled", lambda: False, raising=False)
    source = tmp_path / "v1"
    _build_gptq_v1_checkpoint(str(source))
    model = _load(str(source))
    module = model.model.model.layers[0].self_attn.q
    assert module.optimized
    if "dequantize_weight" not in module.__dict__:
        pytest.skip("torch.compile is disabled for this TorchLinear")

    target = tmp_path / "model.pt"
    torch.save(model.model, str(target))
    restored = torch.load(str(target), weights_only=False)

    assert "dequantize_weight" not in restored.model.layers[0].self_attn.q.__dict__
    assert _relative_error(_logits(model.model), _logits(restored)) < 1e-6


def _optimized_pickle_kernel(kind):
    """Build and `optimize()` one CPU kernel that stores a compiled callable."""

    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
    from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear

    if kind == "torch":
        return TorchLinear(
            bits=4, group_size=32, sym=True, desc_act=False,
            in_features=128, out_features=64, bias=False,
            pack_dtype=torch.int32, register_buffers=True, dtype=torch.float16,
        )
    if kind == "fp8":
        return TorchFP8Linear(
            bits=8, group_size=-1, sym=True, desc_act=False,
            in_features=128, out_features=64, register_buffers=True,
        )
    if kind == "exl3":
        in_features, out_features, bits = 128, 128, 4
        generator = torch.Generator().manual_seed(731)
        return ExllamaV3TorchLinear.from_tensors(
            in_features=in_features,
            out_features=out_features,
            name="pickle_exl3",
            tensors={
                "trellis": torch.randint(
                    -32768, 32767,
                    (in_features // 16, out_features // 16, bits * 16),
                    dtype=torch.int16, generator=generator,
                ),
                "suh": (torch.rand(in_features, generator=generator) * 0.02 + 0.001).half(),
                "svh": (torch.rand(out_features, generator=generator) * 0.02 + 0.001).half(),
                "bias": torch.zeros(out_features, dtype=torch.float16),
            },
        )
    if kind == "vptq":
        module = VPTQLinear(
            bits=2, in_features=64, out_features=64, bias=False,
            vector_lens=[-1, 4], num_centroids=[-1, 16],
            num_res_centroids=[-1, -1], group_size=64, group_num=-1,
            enable_norm=False, enable_perm=False, dtype=torch.float16,
        )
        module._allocate_buffers(bias=False)
        return module
    raise AssertionError(kind)


def _assert_pickle_round_trip(tmp_path, kind, module, compiled_attr):
    target = tmp_path / f"{kind}.pt"
    torch.save(module, str(target))
    restored = torch.load(str(target), weights_only=False)

    x = torch.randn(2, module.in_features, dtype=torch.float16)
    with torch.inference_mode():
        eager = restored(x)
        optimized = module(x)
    # The restored module runs eager; the live module is compiled except for
    # kernels that skip their per-layer wrapper under free-threading, so the
    # two differ only by fp16 rounding in the fused epilogue.
    torch.testing.assert_close(eager, optimized, rtol=1e-2, atol=1e-5)

    assert restored.optimized is False
    if compiled_attr == "_compiled_forward":
        # The FP8/EXL3 forward reads the attribute directly.
        assert restored._compiled_forward is None
    else:
        assert compiled_attr not in restored.__dict__
        # The eager class method is restored instead of a compiled shadow.
        assert isinstance(getattr(restored, compiled_attr), types.MethodType)


@pytest.mark.parametrize("kind", ["torch", "fp8", "exl3", "vptq"])
def test_optimized_cpu_kernels_pickle_round_trip(tmp_path, kind):
    """#4091 item 6: kernels that store a compiled callable must pickle.

    TorchLinear and VPTQLinear skip their per-layer wrapper under
    free-threading (#5228), so the eager module must remain picklable instead.
    """

    module = _optimized_pickle_kernel(kind).eval()
    module.optimize()
    if not module.optimized:
        pytest.skip(f"torch.compile is disabled for {type(module).__name__}")

    compiled_attr = {
        "torch": "dequantize_weight",
        "fp8": "_compiled_forward",
        "exl3": "_compiled_forward",
        "vptq": "dequantize",
    }[kind]
    if kind in ("torch", "vptq") and has_gil_disabled():
        # TorchLinear and VPTQLinear deliberately skip their per-layer wrapper
        # under free-threading: one code object is shared by every layer and
        # dynamo's per-code-object cache is not thread-safe. Keep the eager
        # module picklable instead of requiring a compiled shadow.
        assert compiled_attr not in module.__dict__, (
            f"{type(module).__name__} installed a per-layer compiled wrapper "
            "with the GIL disabled"
        )
    else:
        assert compiled_attr in module.__dict__, f"{type(module).__name__} did not compile"

    _assert_pickle_round_trip(tmp_path, kind, module, compiled_attr)


def test_vptq_pickle_round_trip_under_free_threaded_policy(tmp_path, monkeypatch):
    """Eager VPTQ serialization stays covered when the GIL is enabled."""

    from gptqmodel.nn_modules.qlinear import vptq_torch

    monkeypatch.setattr(vptq_torch, "has_gil_disabled", lambda: True)
    module = _optimized_pickle_kernel("vptq").eval()
    module.optimize()

    assert module.optimized is True
    assert "dequantize" not in module.__dict__
    _assert_pickle_round_trip(tmp_path, "vptq", module, "dequantize")


def _runtime_layout_shell(cls, flag: str):
    """A module flagged as holding an unrecoverable runtime layout."""

    module = object.__new__(cls)
    # Bypass the kernel constructor (it needs a device and real tensors) but
    # still initialize the nn.Module bookkeeping that ``state_dict()`` uses.
    torch.nn.Module.__init__(module)
    module._qzeros_format = 2
    setattr(module, flag, True)
    return module


@pytest.mark.parametrize(
    ("cls", "flag"),
    [
        (MarlinLinear, "_marlin_repacked"),
        (ExllamaV2Linear, "_native_shuffled"),
    ],
    ids=["marlin", "exllamav2"],
)
def test_runtime_layout_state_dict_is_readable_but_checkpoint_writes_refuse(cls, flag):
    """Issue #4091 item 4: PEFT calls ``state_dict()`` and must not fail.

    ``set_peft_model_state_dict`` reads ``model.state_dict()``, so an
    unconditional raise in ``_save_to_state_dict`` broke adapter loading on the
    default CUDA kernel. Only a real checkpoint write must fail closed; a
    read-only collection returns the runtime tensors.
    """

    from gptqmodel.utils.checkpoint_state import checkpoint_serialization

    module = _runtime_layout_shell(cls, flag)

    # Read-only collection: the PEFT path.
    assert module._save_to_state_dict({}, "", False) is None
    assert module.state_dict() == {}

    # A checkpoint write must still refuse instead of publishing the layout.
    with checkpoint_serialization():
        with pytest.raises(RuntimeError, match="cannot be reconstructed"):
            module._save_to_state_dict({}, "", False)


def _build_gptq_v2_checkpoint(path):
    """Write a ``gptq_v2`` checkpoint of the same weights as the v1 fixture."""

    os.makedirs(path, exist_ok=True)
    config, model = _tiny_llama()
    qcfg = QuantizeConfig(bits=BITS, group_size=GROUP, desc_act=False, sym=True, format=FORMAT.GPTQ_V2)
    for name, linear in list(model.named_modules()):
        if not isinstance(linear, torch.nn.Linear) or name == "lm_head":
            continue
        quant = TorchLinear(
            bits=BITS,
            group_size=GROUP,
            desc_act=False,
            sym=True,
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=False,
            format=FORMAT.GPTQ_V2,
        )
        scales = torch.full((linear.out_features, linear.in_features // GROUP), 0.01)
        zeros = torch.full_like(scales, 8)
        quant.pack_original(linear, scales, zeros)
        model.set_submodule(name, quant)

    state = {name: value.clone() for name, value in model.state_dict().items()}
    save_file(state, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})
    config.architectures = ["LlamaForCausalLM"]
    config.save_pretrained(path)
    qcfg.save(path)
    _save_tokenizer(path)
    return state


@pytest.mark.parametrize(
    ("source_kind", "target_kind"),
    [("v1", "v2"), ("v2", "v1")],
    ids=["v1_into_v2_model", "v2_into_v1_model"],
)
def test_state_dict_copy_between_v1_and_v2_models(tmp_path, source_kind, target_kind):
    """Issue #4091 item 3: a state dict must describe its own qzero layout.

    ``_load_from_state_dict`` used to assume the incoming words matched the
    *target's* ``_checkpoint_format_on_disk``. Nothing recorded the source
    layout, so copying a state dict between a v1 and a v2 model shifted every
    zero point while ``strict=True`` reported success.
    """

    paths = {}
    for kind, builder in (("v1", _build_gptq_v1_checkpoint), ("v2", _build_gptq_v2_checkpoint)):
        directory = tmp_path / kind
        builder(str(directory))
        paths[kind] = str(directory)

    source = _load(paths[source_kind])
    target = _load(paths[target_kind])
    reference = _logits(target.model)

    state = source.model.state_dict()
    assert state._metadata["model.layers.0.self_attn.q"]["qzeros_format"] in (1, 2)

    result = target.model.load_state_dict(state)
    assert not result.missing_keys and not result.unexpected_keys

    # The copy is between models with identical weights, so it must be a no-op
    # on the output regardless of the two on-disk qzero conventions.
    assert _relative_error(reference, _logits(target.model)) < 1e-6

    module = target.model.model.layers[0].self_attn.q
    assert module.qzero_format() == 2
    # The live words must match the source module's logical zero points, not
    # the raw words that were on disk in either checkpoint.
    source_module = source.model.model.layers[0].self_attn.q
    assert torch.equal(module.qzeros, source_module.qzeros)


@pytest.mark.cuda
def test_marlin_state_dict_is_readable_for_peft():
    """Issue #4091 item 4: PEFT loads an adapter by reading ``state_dict()``.

    ``set_peft_model_state_dict`` calls ``model.state_dict()``. Marlin used to
    raise unconditionally once it repacked, so merely *loading* an adapter
    trained on another kernel failed. A read-only collection now returns the
    runtime tensors; only a checkpoint write refuses.
    """

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for Marlin")

    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
    from gptqmodel.utils.checkpoint_state import checkpoint_serialization
    from gptqmodel.utils.marlin import marlin_runtime_available, marlin_runtime_error
    from gptqmodel.utils.packing import hf_pack_layer, hf_repack_layer

    if not marlin_runtime_available(torch.float16):
        pytest.skip(f"Marlin runtime unavailable: {marlin_runtime_error(torch.float16)}")

    device = "cuda:0"
    linear = torch.nn.Linear(128, 64, bias=False)
    with torch.no_grad():
        linear.weight.normal_(0.0, 0.1)
    scales = torch.full((64, 1), 0.01)
    g_idx = torch.arange(128, dtype=torch.int32) // 128

    source = TorchLinear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=128,
        out_features=64,
        bias=False,
        format=FORMAT.GPTQ_V2,
    )
    hf_pack_layer(source, linear, scales, None, g_idx, checkpoint_format=FORMAT.GPTQ_V2)
    source.to(device)

    marlin = hf_repack_layer(source, BACKEND.MARLIN, device=device)
    assert isinstance(marlin, MarlinLinear)
    assert marlin._marlin_repacked

    # The PEFT path: read-only collection must succeed and expose the runtime
    # tensors that the kernel actually holds.
    state = marlin.state_dict()
    assert torch.equal(state["qweight"], marlin.qweight)
    assert torch.equal(state["scales"], marlin.scales)

    # A checkpoint write must still fail closed.
    with checkpoint_serialization():
        with pytest.raises(RuntimeError, match="cannot be reconstructed"):
            marlin.state_dict()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("family", ["llama", "mistral", "granite"])
def test_native_paged_dispatch_interleaved_quantized_model(tmp_path, device, family):
    # A bare "cuda" selector expands to every visible GPU, which shards the
    # model and is unsupported by continuous dispatch. Pin the current GPU so
    # this exercises the supported single-resident case on multi-GPU hosts.
    runtime_device = f"cuda:{torch.cuda.current_device()}" if device == "cuda" else device
    path = str(tmp_path / "paged")
    config, tiny = _tiny_llama()
    if family == "mistral":
        config = MistralConfig.from_dict({**config.to_dict(), "model_type": "mistral", "sliding_window": 3})
        tiny = MistralForCausalLM(config).half()
    elif family == "granite":
        config = GraniteConfig.from_dict({**config.to_dict(), "model_type": "granite"})
        tiny = GraniteForCausalLM(config).half()
    _build_gptq_v1_checkpoint(path, (config, tiny))
    wrapper = _load(path, device=runtime_device)
    dispatch = wrapper.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    prompts = {"a": [1, 7, 8, 3, 4], "b": [1, 7, 9], "c": [1, 7, 8, 3, 5]}
    expected = {}
    for name, prompt in prompts.items():
        ids = torch.tensor([prompt], device=runtime_device)
        for _ in range(3):
            with torch.no_grad():
                token = wrapper.model(input_ids=ids, use_cache=False).logits[:, -1].argmax(-1)
            ids = torch.cat((ids, token[:, None]), dim=1)
        expected[name] = ids[0, len(prompt):].tolist()

    dispatch.submit("a", prompts["a"], max_new_tokens=3)
    for _ in range(4):
        assert dispatch.step() == []
    dispatch.submit("b", prompts["b"], max_new_tokens=3)
    dispatch.submit("cancel", [1], max_new_tokens=1)
    assert dispatch.cancel("cancel")
    dispatch.submit("c", prompts["c"], max_new_tokens=3)
    actual = {key: [] for key in prompts}
    finished = set()
    for _ in range(20):
        for key, token, done in dispatch.step():
            actual[key].append(token)
            if done:
                finished.add(key)
    assert actual == expected
    assert finished == set(prompts)

    with wrapper.continuous_batcher(kv=KVCacheConfig(backend="paged", tokens_per_page=2, radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2)) as batcher:
        futures = [batcher.submit(prompt, max_new_tokens=3) for prompt in prompts.values()]
        assert [future.result(timeout=60) for future in futures] == list(expected.values())
        eos = expected["a"][0]
        assert batcher.submit(prompts["a"], max_new_tokens=3, eos_token_ids=[eos]).result(timeout=60) == [eos]
