# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.ports.runtime.generation_candidate import SinglePositionMultiTokenCandidateGenerator
from gptqmodel.models.ports.runtime.generation_mixin import GenerationMixin
from gptqmodel.models.ports.runtime.owner_traits import ParameterAliasPlan
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits


def test_assistant_trait_overrides_class_spelling():
    class Custom:
        consumes_shared_kv_states = True
        generation_config = SimpleNamespace(num_assistant_tokens=2)

    class FakeGemma4Assistant(Custom):
        consumes_shared_kv_states = False

    cfg = SimpleNamespace(max_length=32)
    assistant = Custom()
    assert SinglePositionMultiTokenCandidateGenerator(assistant, None, cfg).assistant_model is assistant
    with pytest.raises(ValueError, match="shared_kv_states"):
        SinglePositionMultiTokenCandidateGenerator(FakeGemma4Assistant(), None, cfg)


def test_generation_with_nested_encoder_and_wrapped_forward():
    class Wrapped(GenerationMixin):
        config = SimpleNamespace(is_encoder_decoder=True)
        main_input_name = "input_ids"
        forward_traits = ForwardTraits(
            preparation_inputs=frozenset({"prompt_kind"}), decoder_inputs=frozenset({"segment"}),
        )

        def get_encoder(self):
            return SimpleNamespace(encoder_inputs=EncoderInputTraits("frames"))

        def forward(self, **kwargs):
            raise AssertionError("Input validation must not invoke the forward")

    model = Wrapped()
    frames = torch.ones(1, 3)
    options = {"frames": frames, "prompt_kind": "video", "decoder_segment": 1}
    model._validate_model_kwargs(options)
    actual, name, remaining = model._prepare_model_inputs(None, None, options)
    assert actual is frames and name == "frames" and "frames" not in remaining
    with pytest.raises(ValueError, match="decoder_segmnt"):
        model._validate_model_kwargs({"decoder_segmnt": 0})


def test_pattern_aliases_preserve_only_resident_pairs():
    net = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(3)])
    plan = ParameterAliasPlan(ParameterAliasPlan.expand(net, {r"[12]\.weight": "0.weight"}))
    assert plan.pairs == {"1.weight": "0.weight", "2.weight": "0.weight"}
    net[1] = torch.nn.Identity()
    plan.restrict_to_stage(net)
    assert plan.pairs == {"2.weight": "0.weight"}
    net[0] = torch.nn.Identity()
    plan.restrict_to_stage(net)
    assert not plan.pairs


def test_storage_declarations_are_independent_of_checkpoint_identifiers():
    from gptqmodel_torch.stage_traits import CheckpointTraits

    class Renamed:
        model_type = "alternate"
        checkpoint_traits = CheckpointTraits(dense_slices=True, split_experts=True)

    assert CheckpointTraits.resolve(Renamed()).split_experts
    assert not CheckpointTraits.resolve(Renamed()).packed_slices
    with pytest.raises(ValueError, match="storage declaration"):
        CheckpointTraits.resolve(SimpleNamespace(model_type="llama", checkpoint_traits={"packed_slices": True}))


def test_alias_ownership_survives_parent_embedding_policy_and_stage_pruning():
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
    from gptqmodel.utils.tied_weights import resolve_tied_weights_keys

    def make(tied):
        return LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=tied,
        ))

    net = make(False)
    net.child = make(True)
    net.extra = torch.nn.Linear(16, 32, bias=False)
    net.shared_parameters = {"extra.weight": "lm_head.weight"}
    net.tie_weights()
    assert net.extra.weight is net.lm_head.weight
    assert net.lm_head.weight is not net.model.token_embedding.weight
    assert resolve_tied_weights_keys(net) == {
        "extra.weight": "lm_head.weight",
        "child.lm_head.weight": "child.model.token_embedding.weight",
    }
    net.child.lm_head = torch.nn.Identity()
    net.parameter_aliases.restrict_to_stage(net)
    net.tie_weights()
    assert resolve_tied_weights_keys(net) == {"extra.weight": "lm_head.weight"}
