# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import FrozenInstanceError

import pytest

from gptqmodel.models.dispatch import resolve_dispatch_model
from gptqmodel_torch.audio_traits import AudioGeneration
from gptqmodel_torch.execution_traits import CompileTraits, ModelExecutionTraits, model_execution_traits
from gptqmodel_torch.text_traits import PAGED_TEXT, TextTraits


def test_resolver_binds_live_traits_once_per_dispatcher():
    class Decoder:
        config = None
        compile_traits = CompileTraits(decode=False)
        reads = 0

        @property
        def text_traits(self):
            self.reads += 1
            return TextTraits(full_prefill=self.reads == 1)

        def forward(self, input_ids, cache):
            return input_ids

    model = Decoder()
    snapshot = model_execution_traits(model)
    assert resolve_dispatch_model(model, execution=snapshot).full_prefill
    assert model.reads == 1
    assert snapshot.compilation.prefill and not snapshot.compilation.decode
    assert not resolve_dispatch_model(model).full_prefill
    with pytest.raises(FrozenInstanceError):
        snapshot.text = PAGED_TEXT


def test_ambiguous_generation_head_fails_before_execution():
    with pytest.raises(ValueError, match="Conflicting"):
        ModelExecutionTraits(text=PAGED_TEXT, audio=AudioGeneration.TRANSDUCER)
