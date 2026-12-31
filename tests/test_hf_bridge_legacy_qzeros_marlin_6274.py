# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A legacy floor-width symmetric checkpoint must load on the AUTO kernel.

``_hf_legacy_qzeros_quant_linear`` defers a symmetric checkpoint's ``qzeros``
so the core loader does not compare the pre-#2983 floor width with the current
buffer, and ``_materialize_hf_sym_qzeros`` rebuilds it afterwards. The rebuild
used ``register_buffer`` unconditionally, but a Marlin layer keeps its zero
point in a packed ``Parameter`` and never reads the words, so an AUTO load on
CUDA raised ``KeyError: attribute 'qzeros' already exists`` before
``gptqmodel_post_init`` could run. The portable Torch kernel was unaffected,
which is why only the CPU path was covered before.

The fixtures are the same tiny aligned Llama the interop tests use: every
projection is 32-aligned, so AUTO selects Marlin on CUDA and the portable Torch
kernel on CPU.
"""

import json
import os

import pytest
import torch
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, EagerAttn, GPTQModel, PlacementConfig
from gptqmodel.nn_modules.qlinear import GPTQQuantLinear
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.utils.model import _materialize_hf_sym_qzeros
from tests.accelerator_gates import requires_nvidia_cuda


BITS = 4
GROUP = 32
HIDDEN = 64
INTERMEDIATE = 128
VOCAB = 32


def _save_tokenizer(directory):
    # A word-level vocabulary trained on ordinary text: the HF bridge rejects
    # a tokenizer that cannot encode text (#6386).
    from tests.tiny_remote_models import build_wordlevel_tokenizer

    build_wordlevel_tokenizer(vocab_size=VOCAB).save(directory)


def _tiny_llama():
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
    torch.manual_seed(0)
    return LlamaForCausalLM(config).half()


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


def _build_legacy_checkpoint(tmp_path):
    from tests.legacy_llama_checkpoint import write_legacy_llama_weights

    current_dir = tmp_path / "current"
    _tiny_llama().save_pretrained(current_dir)
    _save_tokenizer(current_dir)

    wrapped = GPTQModel.load(
        str(current_dir),
        quantization=QuantizeConfig(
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

    # Every projection here is 32-aligned, so the legacy writer and the current
    # writer agree on the width. The marker alone is what makes the bridge defer
    # the buffer, which is the state this regression is about.
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    for name in os.listdir(current_dir):
        if name.startswith("model") and name.endswith(".safetensors"):
            write_legacy_llama_weights(current_dir / name, legacy_dir / name)
        elif name.endswith(".json"):
            with open(os.path.join(current_dir, name), encoding="utf-8") as handle:
                payload = json.load(handle)
            if name == "quantize_config.json":
                payload = _legacy_quantize_config()
            elif name == "config.json":
                payload["quantization_config"] = {
                    **_legacy_quantize_config(),
                    "backend": "auto",
                }
            with open(os.path.join(legacy_dir, name), "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
    return legacy_dir


def _load(directory, device):
    return AutoModelForCausalLM.from_pretrained(str(directory)).to(device)


def _forward(model, device):
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits
    assert torch.isfinite(logits.float()).all()
    return logits


def _marlin_zero_point_owner(owned):
    """A ``MarlinLinear`` instance without its CUDA-only constructor.

    The decision under test is the kernel's *type*, not the tensor it holds: a
    portable kernel with a ``Parameter`` ``qzeros`` (the state a class swap
    leaves behind) must be rebuilt, so the stand-in has to be a real Marlin
    layer rather than a Torch layer dressed as one.
    """

    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear

    module = MarlinLinear.__new__(MarlinLinear)
    torch.nn.Module.__init__(module)
    module.register_parameter(
        "qweight",
        torch.nn.Parameter(torch.zeros(1, dtype=torch.int32), requires_grad=False),
    )
    module.register_parameter("qzeros", torch.nn.Parameter(owned, requires_grad=False))
    module._HF_DEFER_SYM_QZEROS = True
    return module


def test_deferred_qzeros_are_skipped_for_a_kernel_that_owns_the_zero_point():
    """A Marlin ``Parameter``-owned zero point must not be replaced by a buffer."""

    owned = torch.zeros(2, 8, dtype=torch.float16)
    module = _marlin_zero_point_owner(owned)

    # Before the fix this raised `KeyError: attribute 'qzeros' already exists`.
    _materialize_hf_sym_qzeros(torch.nn.Sequential(module))

    assert module._HF_DEFER_SYM_QZEROS is False
    assert "qzeros" not in module._buffers
    assert isinstance(module.qzeros, torch.nn.Parameter)
    assert torch.equal(module.qzeros.detach(), owned)


def test_deferred_qzeros_are_materialized_for_a_buffer_owned_zero_point(tmp_path):
    """The portable kernel still gets its rebuilt constant zero point."""

    legacy_dir = _build_legacy_checkpoint(tmp_path)
    model = _load(legacy_dir, "cpu")

    module = next(
        m for m in model.modules()
        if isinstance(m, GPTQQuantLinear) and "qzeros" in m._buffers
    )
    module._HF_DEFER_SYM_QZEROS = True
    before = module.qzeros.detach().clone()

    _materialize_hf_sym_qzeros(model)

    assert module._HF_DEFER_SYM_QZEROS is False
    assert "qzeros" in module._buffers
    assert torch.equal(module.qzeros, before)


def test_legacy_symmetric_checkpoint_loads_through_plain_hf_on_cpu(tmp_path):
    legacy_dir = _build_legacy_checkpoint(tmp_path)
    model = _load(legacy_dir, "cpu").eval()
    _forward(model, "cpu")
    assert not any(
        getattr(m, "_HF_DEFER_SYM_QZEROS", False) for m in model.modules()
    )


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="Marlin needs an NVIDIA CUDA build")
def test_legacy_symmetric_checkpoint_loads_on_the_auto_marlin_kernel(tmp_path):
    from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear

    # The HF bridge picks the kernel for the device the load targets. A plain
    # ``from_pretrained`` loads on CPU (portable kernel) before ``.to()``, so
    # the CUDA/Marlin path needs Transformers' ``device_map``, which requires
    # Accelerate (an optional dependency since #6473; #6501 restored it for
    # Transformers calls in a GPT-QModel process).
    pytest.importorskip("accelerate")
    legacy_dir = _build_legacy_checkpoint(tmp_path)
    model = AutoModelForCausalLM.from_pretrained(str(legacy_dir), device_map={"": 0}).eval()

    assert any(isinstance(m, MarlinLinear) for m in model.modules())
    assert not any(
        getattr(m, "_HF_DEFER_SYM_QZEROS", False) for m in model.modules()
    )
    _forward(model, "cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="AUTO selects Marlin only on CUDA")
def test_legacy_symmetric_checkpoint_loads_on_a_cpu_only_budget(tmp_path):
    """A CPU-only placement budget must reselect a CPU kernel (#6152).

    On a CUDA host AUTO would pick Marlin; a budget that only funds the CPU
    must load every quantized layer with a kernel that supports the CPU, keep
    its words on the CPU, and decode the legacy zero points exactly like the
    portable reference. (The Transformers ``device_map="auto"`` +
    ``max_memory`` spelling cannot run in a GPT-QModel process, #6471.)
    """

    from gptqmodel.models._const import DEVICE
    from gptqmodel.weight_loader import Placement

    legacy_dir = _build_legacy_checkpoint(tmp_path)
    model = GPTQModel.load(
        str(legacy_dir),
        placement=PlacementConfig(plan=Placement.budget({"cpu": "4GiB"})),
        attn=EagerAttn(),
    ).model.eval()

    got = _forward(model, "cpu")
    quantized = [module for module in model.modules() if hasattr(module, "qweight")]
    assert quantized
    for module in quantized:
        supported = type(module).CONSTRAINTS.devices or []
        assert DEVICE.CPU in supported or DEVICE.ALL in supported, type(module).__name__
        assert module.qweight.device.type == "cpu"
    reference = GPTQModel.load(
        str(legacy_dir), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, attn=EagerAttn(),
    ).model.eval()
    # A CPU kernel other than the portable reference: kernel-level tolerance.
    torch.testing.assert_close(got, _forward(reference, "cpu"), rtol=1e-2, atol=5e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="AUTO selects Marlin only on CUDA")
def test_matching_width_legacy_checkpoint_loads_on_cpu_offload(tmp_path):
    """A legacy checkpoint must load under a GPU + CPU offload budget (#6396).

    A 32KiB GPU budget leaves the decoder layers CPU-offloaded (``cpu>accel``)
    while the rest stays resident. The load must initialize every layer and the
    first forward must match an all-CPU load of the same checkpoint.
    """

    from gptqmodel.weight_loader import Placement

    legacy_dir = _build_legacy_checkpoint(tmp_path)
    model = GPTQModel.load(
        str(legacy_dir),
        placement=PlacementConfig(plan=Placement.budget({"accel:0": "32KiB", "cpu": "4GiB"})),
        attn=EagerAttn(),
    ).model.eval()

    assert "cpu" in set(model.hf_device_map.values())
    got = _forward(model, "cuda:0").float().cpu()
    reference = GPTQModel.load(
        str(legacy_dir), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, attn=EagerAttn(),
    ).model.eval()
    want = _forward(reference, "cpu").float()
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
