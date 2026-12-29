import pytest

from gptqmodel import AttnConfig, EagerAttn, Flash2Attn, GPTQModel, SDPAttn


@pytest.mark.parametrize("legacy", ["sdpa", None])
def test_removed_attention_keyword_fails_before_loading(tmp_path, legacy):
    with pytest.raises(TypeError, match="attn_implementation.*AttnConfig"):
        GPTQModel.load(str(tmp_path), attn_implementation=legacy)


def test_removed_keyword_cannot_override_config(tmp_path):
    with pytest.raises(TypeError, match="attn_implementation.*AttnConfig"):
        GPTQModel.load(str(tmp_path), attn=SDPAttn(), attn_implementation="eager")


@pytest.mark.parametrize("invalid", ["sdpa", {"implementation": "sdpa"}])
def test_attention_requires_config(tmp_path, invalid):
    with pytest.raises(TypeError, match="AttnConfig"):
        GPTQModel.load(str(tmp_path), attn=invalid)


def test_attention_implementation_validation():
    with pytest.raises(TypeError):
        AttnConfig(None)
    with pytest.raises(ValueError):
        AttnConfig("  ")


@pytest.mark.parametrize(
    "config, name",
    [(SDPAttn, "sdpa"), (EagerAttn, "eager"), (Flash2Attn, "flash_attention_2")],
)
def test_attention_presets(config, name):
    assert isinstance(config(), AttnConfig)
    assert config().implementation == name
    with pytest.raises(TypeError):
        config(implementation="other")
