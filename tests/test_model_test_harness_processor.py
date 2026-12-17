# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The model-test harness must prefer a definition's package-owned processor.

Several multimodal checkpoints ship a processor that requires checkpoint Python
(which GPT-QModel never executes) or that has no package-owned processor entry.
The definition already declares the package-owned equivalent, so loading the
checkpoint through ``NativeProcessor.from_pretrained`` alone fails even though
the model itself loads.
"""

import model_test


def test_harness_prefers_definition_declared_processor():
    sentinel = object()

    class _LoadedModel:
        def load_processor(self):
            return sentinel

    loaded = _LoadedModel()
    assert model_test.ModelTest._load_declared_processor(loaded, "/unused") is sentinel


def test_harness_falls_back_to_auto_processor(monkeypatch):
    sentinel = object()

    class _LoadedModel:
        def load_processor(self):
            raise ValueError("this definition declares no processor")

    monkeypatch.setattr(
        model_test.NativeProcessor,
        "from_pretrained",
        lambda *args, **kwargs: sentinel,
    )

    assert model_test.ModelTest._load_declared_processor(_LoadedModel(), "/unused") is sentinel
