# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare defused vendored classes with the Transformers oracle.

Defuser keys its runtime patches, expert specs and construction-time block
replacements by package-owned class path, while still normalizing legacy
``transformers.models.*`` paths during the transition. GPT-QModel builds every
supported model from ``gptqmodel.models.ports.native.*`` copies. The oracle
checks module trees, parameter layouts, forward bindings and logits, including
the specific fused/weightless layout differences in GLM-OCR and GLM5-Next.
"""

import importlib
import io
import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels
from native_parity_naming import canonical_name, load_oracle_state

from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel_torch import defusing as defuser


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

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ports" / "native_parity"

# Families whose fused blocks Defuser splits by class path at runtime (gate_up
# MLP splits, DBRX/Longcat experts) or by its generic experts pass (MoE blocks
# Defuser otherwise replaces at construction time).
FAMILIES = (
    "phi3", "glm", "glm4", "glm_ocr", "zamba2", "dbrx", "longcat_flash",
    "qwen2_moe", "qwen3_moe", "mixtral", "glm4_moe", "qwen3_next",
    # Defuser `EXPERTS_DEFUSE` specs (instance `linear_loop` forward).
    "afmoe", "glm5_next", "flint", "bailing_hybrid",
)


# Defuser 0.0.31's DBRX runtime forward reshapes tokens by ``ffn_hidden_size``
# instead of ``hidden_size`` and fails on the native class too whenever they
# differ (every released DBRX); only the structure is compared for it.
FORWARD_UNAVAILABLE = {"dbrx"}


class _Definition:
    pass


@contextmanager
def _serial_matmul():
    """Pin the CPU matmul pool while an exact-parity oracle runs.

    Two equivalent graphs can reduce in different orders when the CPU matmul is
    parallel, which shows up as a 1-ulp logit difference. That is a property of
    the thread pool, not of the converted model, so the exact oracle runs
    single-threaded and restores the caller's pool afterwards.
    """

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _build(family, root):
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    config_class = getattr(importlib.import_module(f"{root}.{family}.{spec['config_module']}"), spec["config_class"])
    module, name = spec["model_classes"][-1]
    model_class = getattr(importlib.import_module(f"{root}.{family}.{module}"), name)
    config = config_class.from_dict(dict(spec["config"]))
    torch.manual_seed(0)
    return model_class(config).eval()


def _pickle_round_trip(model):
    archive = io.BytesIO()
    torch.save(model, archive)
    archive.seek(0)
    return torch.load(archive, weights_only=False)


def _assert_native_logits(actual, reference, family):
    # For these Qwen ports the packaged routed loop presents rows in top-k
    # slot order, while Defuser's post-construction oracle uses token order.
    # CPU matmul rounding can depend on row order. Serialization still has
    # its own exact parity checks with the same routed loop on both sides.
    if family == "glm_ocr":
        # The oracle runs separate gate and up GEMMs; the vendored MLP keeps one GEMM.
        torch.testing.assert_close(actual, reference, rtol=0, atol=torch.finfo(actual.dtype).eps / 4)
        assert torch.equal(actual.argmax(-1), reference.argmax(-1))
        return
    # The port and the Transformers oracle are independent graphs; only the
    # routed-row order differs for the Qwen MoE ports, and GLM5-Next already
    # rounds 1 ulp apart before Defuser touches either tree.
    rtol, atol = (1e-6, 1e-7) if family in {"qwen2_moe", "qwen3_moe", "glm5_next"} else (0, 0)
    torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)


def _canonical_modules(model):
    return {canonical_name(name): module for name, module in model.named_modules()}


def _canonical_state(model):
    return {canonical_name(name): tensor for name, tensor in model.state_dict().items()}


def _assert_defused_layout(native, vendored, family):
    # The Transformers oracle keeps the released spellings; the port uses the
    # canonical vocabulary. Compare both trees by role, not by spelling.
    native_modules = _canonical_modules(native)
    vendored_modules = _canonical_modules(vendored)
    native_only, vendored_only, native_only_forwards = set(), set(), set()
    if family == "glm_ocr":
        state = _canonical_state(native)
        for index in range(len(native.model.language_model.layers)):
            name = canonical_name(f"model.language_model.layers.{index}.mlp")
            gate, up, fused = (f"{name}.{projection}" for projection in ("gate", "up", "fused_gate_up"))
            native_only.update((gate, up))
            vendored_only.add(fused)
            native_only_forwards.add(name)
            assert all(isinstance(module, torch.nn.Linear) for module in (
                native_modules[gate], native_modules[up], vendored_modules[fused],
            ))
            state[f"{fused}.weight"] = torch.cat((state.pop(f"{gate}.weight"), state.pop(f"{up}.weight")), dim=0)
        torch.testing.assert_close(_canonical_state(vendored), state, rtol=0, atol=0)
    elif family == "glm5_next":
        native_only = {
            f"model.language_model.layers.{index}.{connection}.input_norm"
            for index in range(len(native.model.language_model.layers))
            for connection in ("attn_hc", "ffn_hc")
        }
        activation = "model.language_model.layers.1.mlp.experts.act_fn"
        vendored_only = {activation}
        assert isinstance(vendored_modules[activation], torch.nn.SiLU)
        for name in native_only:
            norm = native_modules[name]
            assert type(norm).__name__ == "Glm5NextTextUnweightedRMSNorm"
            assert not norm.state_dict()
        torch.testing.assert_close(_canonical_state(vendored), _canonical_state(native), rtol=0, atol=0)

    assert native_modules.keys() - vendored_modules.keys() == native_only
    assert vendored_modules.keys() - native_modules.keys() == vendored_only
    assert [name for name in native_modules if name not in native_only] == [
        name for name in vendored_modules if name not in vendored_only
    ]
    if family != "glm_ocr":
        assert [canonical_name(name) for name, _ in vendored.named_parameters()] == [
            canonical_name(name) for name, _ in native.named_parameters()
        ]
    return native_only_forwards


@pytest.mark.parametrize("family", [*FAMILIES, "glm4v"])
def test_defused_vendored_model_pickle_round_trip(family):
    model = _build(family, "gptqmodel.models.ports.native")
    _convert_model_with_defuser(_Definition, model, cleanup_original=True)

    restored = _pickle_round_trip(model)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    for name, module in model.named_modules():
        other = restored.get_submodule(name)
        if getattr(type(module), "_compact_expert_repr_installed", False):
            assert len(other) == len(module)
            assert other[0] is other._modules["0"]
        if "forward" in vars(module):
            assert other.forward.__func__ is module.forward.__func__

    if family == "glm4v":
        mlp, restored_mlp = model.model.language_model.layers[0].mlp, restored.model.language_model.layers[0].mlp
        hidden = torch.ones(2, 3, model.config.text_config.hidden_size)
        with torch.no_grad():
            torch.testing.assert_close(restored_mlp(hidden), mlp(hidden), rtol=0, atol=0)
        return
    if family in FORWARD_UNAVAILABLE:
        return
    vocab = model.config.get_text_config().vocab_size
    ids = torch.randint(1, min(vocab, 64), (2, 7), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.testing.assert_close(restored(input_ids=ids).logits, model(input_ids=ids).logits, rtol=0, atol=0)


def test_defused_qwen3_omni_pickle_round_trip_preserves_text_runtime():
    from gptqmodel.models.ports.native.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeConfig
    from gptqmodel.models.ports.native.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeForConditionalGeneration,
    )

    thinker = _build("qwen3_omni_moe", "gptqmodel.models.ports.native")
    config = Qwen3OmniMoeConfig(thinker_config=thinker.config, enable_audio_output=False)
    model = Qwen3OmniMoeForConditionalGeneration(config).eval()
    assert _convert_model_with_defuser(_Definition, model, cleanup_original=True)
    restored = _pickle_round_trip(model)
    ids = torch.tensor([[2, 3, 4]])
    with torch.no_grad():
        torch.testing.assert_close(restored(input_ids=ids).logits, model(input_ids=ids).logits, rtol=0, atol=0)
        assert torch.equal(restored.generate(input_ids=ids, max_new_tokens=1), model.generate(input_ids=ids, max_new_tokens=1))


@pytest.mark.parametrize("family", FAMILIES)
def test_vendored_classes_are_defused_like_transformers(family):
    native = _build(family, "transformers.models")
    vendored = _build(family, "gptqmodel.models.ports.native")
    load_oracle_state(vendored, native.state_dict())
    vendored_classes = {name: type(module) for name, module in vendored.named_modules()}
    vocab = native.config.get_text_config().vocab_size
    ids = torch.randint(1, min(vocab, 64), (2, 7), generator=torch.Generator().manual_seed(0))
    if family == "glm_ocr":
        with _serial_matmul(), torch.no_grad():
            fused_logits = vendored(input_ids=ids).logits

    assert defuser.convert_model(native, cleanup_original=True)
    assert _convert_model_with_defuser(_Definition, vendored, cleanup_original=True)

    native_only_forwards = _assert_defused_layout(native, vendored, family)
    assert not any(name.endswith("gate_up_proj") for name, _ in vendored.named_parameters())
    # Compare instance forwards after accounting for the oracle's split MLPs.
    native_forwards = {
        canonical_name(name) for name, module in native.named_modules() if "forward" in vars(module)
    }
    assert native_only_forwards <= native_forwards
    assert {canonical_name(name) for name, module in vendored.named_modules() if "forward" in vars(module)} == (
        native_forwards - native_only_forwards
    )
    for name, module in vendored.named_modules():
        assert not type(module).__module__.startswith("transformers.models."), name
        if name in vendored_classes:
            # Back on the vendored class, or on a subclass in the vendored module
            # carrying what Defuser added to the class (e.g. expert indexing).
            original = vendored_classes[name]
            assert issubclass(type(module), original), name
            assert (type(module).__module__, type(module).__name__) == (original.__module__, original.__name__), name
    vendored_modules = _canonical_modules(vendored)
    for name, module in native.named_modules():
        if hasattr(type(module), "__getitem__"):
            canonical = canonical_name(name)
            assert canonical in vendored_modules, name
            assert hasattr(type(vendored_modules[canonical]), "__getitem__"), name

    if family in FORWARD_UNAVAILABLE:
        return
    with _serial_matmul(), torch.no_grad():
        actual = vendored(input_ids=ids).logits
        if family == "glm_ocr":
            torch.testing.assert_close(actual, fused_logits, rtol=0, atol=0)
        _assert_native_logits(actual, native(input_ids=ids).logits, family)


def test_glm4v_construction_time_replacement_matches_defuser_block():
    """``Glm4vTextMLP`` is only replaced at construction by Defuser; the vendored
    class is split to ``LinearGlm4vTextMLP``'s parameters and forward."""

    from gptqmodel_torch.defusing.modeling.glm4v import LinearGlm4vTextMLP

    vendored = _build("glm4v", "gptqmodel.models.ports.native")
    mlp = vendored.model.language_model.layers[0].mlp
    hidden = torch.randn(2, 3, vendored.config.text_config.hidden_size)
    replacement = LinearGlm4vTextMLP(vendored.config.text_config).eval()
    gate, up = mlp.gate_up_proj.weight.detach().chunk(2, dim=0)
    replacement.load_state_dict({"gate.weight": gate, "up.weight": up, "down.weight": mlp.down.weight})

    _convert_model_with_defuser(_Definition, vendored, cleanup_original=True)

    assert sorted(name for name, _ in mlp.named_parameters()) == sorted(name for name, _ in replacement.named_parameters())
    with torch.no_grad():
        assert torch.equal(mlp(hidden), replacement(hidden))


@pytest.mark.parametrize("family", ["mixtral", "qwen3_moe", "qwen2_moe"])
def test_gptqmodel_load_of_a_transformers_saved_moe_checkpoint(family, tmp_path):
    """The public load path (with Defuser) reads a Transformers-saved MoE
    checkpoint into the vendored class: every weight lands, the experts are
    split per expert, and the logits agree with the native Transformers model."""

    from gptqmodel import GPTQModel
    from gptqmodel.quantization import QuantizeConfig
    from tests.test_internlm_local_port import _write_tokenizer

    native = _build(family, "transformers.models")
    native.save_pretrained(tmp_path)
    _write_tokenizer(tmp_path)
    reloaded_native = type(native).from_pretrained(tmp_path).eval()

    loaded = GPTQModel.load(
        str(tmp_path), device="cpu", dtype=torch.float32,
        quantize_config=QuantizeConfig(bits=4, group_size=16, offload_to_disk=False),
    )
    model = loaded.model.eval()
    assert type(model).__module__.startswith("gptqmodel.models.ports.native.")
    names = [name for name, _ in model.named_parameters()]
    assert any(".experts.0.gate.weight" in name for name in names)
    assert not any(name.endswith(("experts.gate_up_proj", "experts.down_proj")) for name in names)

    # Every native (fused) expert tensor equals the per-expert split.
    native_state = reloaded_native.state_dict()
    state = model.state_dict()
    state_by_canonical = {canonical_name(key): value for key, value in state.items()}
    for key, tensor in native_state.items():
        if key.endswith("experts.gate_up_proj"):
            prefix = key[: -len("gate_up_proj")]
            for expert, fused in enumerate(tensor):
                gate, up = fused.chunk(2, dim=0)
                assert torch.equal(state[f"{prefix}{expert}.gate.weight"], gate), key
                assert torch.equal(state[f"{prefix}{expert}.up.weight"], up), key
        elif key.endswith("experts.down_proj"):
            prefix = key[: -len("down_proj")]
            for expert, weight in enumerate(tensor):
                assert torch.equal(state[f"{prefix}{expert}.down.weight"], weight), key
        else:
            assert torch.equal(state_by_canonical[canonical_name(key)], tensor), key

    # Oracle: the native class given Defuser's own treatment, on the same attention backend.
    defuser.convert_model(reloaded_native, cleanup_original=True)
    reloaded_native.set_attn_implementation(model.config._attn_implementation)
    ids = torch.randint(3, 30, (2, 7), generator=torch.Generator().manual_seed(0))
    with _serial_matmul(), torch.no_grad():
        _assert_native_logits(model(input_ids=ids).logits, reloaded_native(input_ids=ids).logits, family)
