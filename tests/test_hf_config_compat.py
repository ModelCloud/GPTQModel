import json
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.utils import hf as hf_utils
from gptqmodel.utils.hf import (
    INTERNAL_HF_GGUF_FILE_KWARG,
    get_hf_config_dtype,
    get_hf_gguf_load_kwargs,
    is_package_native_config_type,
    normalize_model_id_or_path_for_hf_gguf,
    normalize_torch_dtype_kwarg,
    resolve_trust_remote_code,
)
from tests.log_capture import capture_log


def test_get_hf_config_dtype_avoids_modern_deprecated_alias():
    class ModernConfig:
        dtype = None

        @property
        def torch_dtype(self):
            raise AssertionError("deprecated torch_dtype alias should not be read")

    assert get_hf_config_dtype(ModernConfig()) is None


def test_get_hf_config_dtype_preserves_stored_legacy_value():
    config = SimpleNamespace(dtype=None, torch_dtype="float16")

    assert get_hf_config_dtype(config) is torch.float16


def test_get_hf_config_dtype_accepts_the_torch_prefixed_string():
    config = SimpleNamespace(dtype="torch.bfloat16")

    assert get_hf_config_dtype(config) is torch.bfloat16


def test_get_hf_config_dtype_rejects_a_non_dtype_torch_attribute():
    config = SimpleNamespace(dtype="torch.pi")

    with pytest.raises(ValueError, match="Invalid dtype string"):
        get_hf_config_dtype(config)


def test_normalize_torch_dtype_kwarg_moves_alias_to_dtype():
    kwargs = {"torch_dtype": torch.float16}

    resolved = normalize_torch_dtype_kwarg(kwargs, api_name="test")

    assert resolved is torch.float16
    assert kwargs == {"dtype": torch.float16}


def test_normalize_torch_dtype_kwarg_resolves_explicit_dtype_parameter():
    kwargs = {"torch_dtype": torch.bfloat16}

    resolved = normalize_torch_dtype_kwarg(kwargs, api_name="test", explicit_dtype="auto")

    assert resolved is torch.bfloat16
    assert kwargs == {}


@pytest.mark.parametrize("value", ["bfloat16", "torch.bfloat16"])
def test_normalize_torch_dtype_kwarg_resolves_dtype_strings(value):
    kwargs = {"dtype": value}

    resolved = normalize_torch_dtype_kwarg(kwargs, api_name="test")

    assert resolved is torch.bfloat16
    assert kwargs == {"dtype": torch.bfloat16}


def test_normalize_torch_dtype_kwarg_rejects_invalid_dtype_string():
    with pytest.raises(ValueError, match="Invalid dtype"):
        normalize_torch_dtype_kwarg(
            {"dtype": "not-a-torch-dtype"},
            api_name="test",
        )


def test_normalize_torch_dtype_kwarg_rejects_conflicting_values():
    kwargs = {"dtype": torch.float16, "torch_dtype": torch.bfloat16}

    with pytest.raises(ValueError, match="both `dtype` and deprecated `torch_dtype`"):
        normalize_torch_dtype_kwarg(kwargs, api_name="test")


def test_normalize_model_id_or_path_for_hf_gguf_rejects_public_kwarg():
    kwargs = {"gguf_file": "bonsai.gguf"}

    with pytest.raises(TypeError, match="does not accept `gguf_file`"):
        normalize_model_id_or_path_for_hf_gguf("/tmp/fake-model", kwargs, api_name="test")


def test_normalize_model_id_or_path_for_hf_gguf_normalizes_local_file(tmp_path):
    gguf_path = tmp_path / "bonsai.gguf"
    gguf_path.write_bytes(b"GGUF")

    kwargs = {}
    model_root = normalize_model_id_or_path_for_hf_gguf(str(gguf_path), kwargs, api_name="test")

    assert model_root == str(tmp_path)
    assert kwargs[INTERNAL_HF_GGUF_FILE_KWARG] == "bonsai.gguf"
    assert get_hf_gguf_load_kwargs(kwargs) == {"gguf_file": "bonsai.gguf"}


def test_is_package_native_config_type_checks_registry_membership():
    """The writer's export rule uses the package-owned config registry."""

    assert is_package_native_config_type("llama") is True
    assert is_package_native_config_type("qwen2") is True
    # Package config types absent from the registry are not owned.
    assert is_package_native_config_type("nougat") is False
    assert is_package_native_config_type("gemma4_assistant") is False
    # Package-owned port types outside the vendored config registry.
    assert is_package_native_config_type("minicpmv") is False
    assert is_package_native_config_type(None) is False
    assert is_package_native_config_type("") is False


def test_deprecated_transformers_named_aliases_delegate(monkeypatch):
    monkeypatch.setattr(
        hf_utils,
        "_detect_native_model_port_causallm_support",
        lambda model_id_or_path, **kwargs: (True, "fixture", "FixtureForCausalLM"),
    )
    monkeypatch.setattr(
        hf_utils,
        "has_native_model_port_support",
        lambda model_id_or_path, loader, **kwargs: True,
    )

    with pytest.warns(DeprecationWarning):
        assert hf_utils._detect_native_transformers_causallm_support("fixture") == (
            True,
            "fixture",
            "FixtureForCausalLM",
        )
    with pytest.warns(DeprecationWarning):
        assert hf_utils.has_native_transformers_causallm_support("fixture") is True
    with pytest.warns(DeprecationWarning):
        assert hf_utils.has_native_transformers_model_support("fixture", object()) is True
    with pytest.warns(DeprecationWarning):
        assert hf_utils.is_transformers_native_config_type("llama") is True


def test_local_brumby_runs_without_legacy_default_rope_init(monkeypatch):
    import transformers.modeling_rope_utils as rope_utils

    from gptqmodel.models.ports.brumby.configuration_brumby import BrumbyConfig
    from gptqmodel.models.ports.brumby.modeling_brumby import BrumbyForCausalLM

    monkeypatch.delitem(rope_utils.ROPE_INIT_FUNCTIONS, "default", raising=False)
    config = BrumbyConfig(
        vocab_size=24, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=32, chunk_size=4,
    )
    assert "default" not in rope_utils.ROPE_INIT_FUNCTIONS

    model = BrumbyForCausalLM(config).eval()
    tokens = torch.tensor([[2, 4, 6, 8, 10]])
    with torch.inference_mode():
        expected = model(tokens, use_cache=False).logits
        prefix = model(tokens[:, :3], use_cache=True)
        actual = model(tokens[:, 3:], past_key_values=prefix.past_key_values, use_cache=True).logits
    assert expected.std() > 0.001
    torch.testing.assert_close(actual, expected[:, 3:], rtol=1e-4, atol=1e-5)


def test_resolve_trust_remote_code_overrides_when_native_support_exists(monkeypatch, tmp_path):
    monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", "1")
    # A MODEL_MAP type (e.g. phi3) is owned by its LocalModelLoader and returns
    # before the Transformers probe; use a native type GPT-QModel does not define.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "compat_remote_fixture"}))
    hf_utils._TRUST_REMOTE_CODE_OVERRIDE_WARNED.clear()
    monkeypatch.setattr(
        hf_utils,
        "_detect_native_model_port_causallm_support",
        lambda model_id_or_path: (True, "biogpt", "BioGptForCausalLM"),
    )

    # The warning is emitted through the library logger, which routes messages
    # through logbar rather than the stdlib ``logging`` handlers ``caplog``
    # observes. ``capture_log`` records both paths, so the assertion is real.
    with capture_log() as logs:
        resolved = resolve_trust_remote_code(str(tmp_path), trust_remote_code=True)

    assert resolved is False
    assert "overriding trust_remote_code=True to False" in logs.text


def test_resolve_trust_remote_code_keeps_true_without_native_support(monkeypatch, tmp_path):
    monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", "1")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "compat_remote_fixture"}))
    hf_utils._TRUST_REMOTE_CODE_OVERRIDE_WARNED.clear()
    monkeypatch.setattr(
        hf_utils,
        "_detect_native_model_port_causallm_support",
        lambda model_id_or_path: (False, None, None),
    )

    # ``caplog`` only observes the ``logging``-backed ``log.warning`` path; a
    # ``log.warn`` in this function would slip past ``caplog.text == ""``.
    # ``capture_log`` records both, so the "no warning" contract is enforced
    # regardless of which log method the implementation picks.
    with capture_log() as logs:
        resolved = resolve_trust_remote_code(str(tmp_path), trust_remote_code=True)

    assert resolved is True
    assert logs.messages(level="WARN") == []
