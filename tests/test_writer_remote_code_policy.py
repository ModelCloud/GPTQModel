# SPDX-License-Identifier: Apache-2.0
"""Writer policy for exporting checkpoint remote-code metadata.

A package definition owns its config, so a definition-owned export must never
advertise checkpoint ``auto_map``/Python -- including when installed
Transformers also registers the type and the caller passed
``trust_remote_code=True``. The metadata helper must read definition class
defaults without instantiating a model, because some definitions expose
``modality``/``require_load_processor`` as instance properties.
"""

import json
from pathlib import Path

from gptqmodel.models.writer import (
    _definition_remote_code_export,
    _save_model_configs_without_weights,
)


def test_definition_metadata_handles_property_attributes():
    """Qwen2.5-VL declares both metadata attributes as properties.

    The export helper has no model instance, so it must fall back to the base
    definition's plain class defaults instead of raising on the descriptor.
    """

    definition_owned, self_describing = _definition_remote_code_export(
        {"model_type": "qwen2_5_vl"}
    )

    assert definition_owned is True
    # The base Qwen2-VL definition is multimodal and requires its processor.
    assert self_describing is True


def test_definition_metadata_reads_plain_class_attributes():
    """Plain class metadata is still read from the definition, not defaulted."""

    assert _definition_remote_code_export({"model_type": "minicpm"}) == (True, False)
    assert _definition_remote_code_export({"model_type": "minicpmv"}) == (True, True)


def test_native_definition_wins_over_trust_remote_code(tmp_path):
    """A definition-owned native type drops checkpoint Python despite trust.

    ``lfm2_moe`` is registered in installed Transformers and also has a
    package definition. The definition owns the config, so the source
    ``auto_map`` must be dropped and its `.py` module must not be copied.
    """

    model_type = "lfm2_moe"
    auto_map = {
        "AutoConfig": "checkpoint_python.RemoteConfig",
        "AutoModelForCausalLM": "checkpoint_python.RemoteModel",
    }
    source = tmp_path / "source"
    source.mkdir()
    (source / "checkpoint_python.py").write_text("# hostile checkpoint code\n")
    (source / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "architectures": ["Lfm2MoeForCausalLM"],
                "auto_map": auto_map,
            }
        )
    )

    class Config:
        architectures = ["Lfm2MoeForCausalLM"]
        dtype = None

        def save_pretrained(self, save_dir):
            (Path(save_dir) / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": model_type,
                        "architectures": self.architectures,
                        "dtype": self.dtype,
                    }
                )
            )

    class Lfm2MoeForCausalLM:
        config = Config()
        dtype = None

        @staticmethod
        def can_generate():
            return False

    out = tmp_path / "out"
    preserve_remote_code = _save_model_configs_without_weights(
        Lfm2MoeForCausalLM(), str(out), str(source), trust_remote_code=True
    )

    saved = json.loads((out / "config.json").read_text())
    assert preserve_remote_code is False
    assert "auto_map" not in saved
    assert saved["architectures"] == ["Lfm2MoeForCausalLM"]
    assert not list(out.glob("*.py"))
