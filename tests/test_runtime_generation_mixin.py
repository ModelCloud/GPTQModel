# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned GenerationMixin parity and seam tests."""

from __future__ import annotations

import ast
import time
from pathlib import Path

import pytest
import torch
import transformers.cache_utils
import transformers.generation
import transformers.generation.logits_process as framework_logits
import transformers.generation.stopping_criteria as framework_stopping
import transformers.generation.utils as framework_utils

from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
from gptqmodel.models.ports.runtime import (
    GenerationConfig,
    cache,
    generation,
    generation_continuous,
    generation_mixin,
    generation_outputs,
)
from gptqmodel.models.ports.runtime.generation_logits import (
    EncoderNoRepeatNGramLogitsProcessor,
    EncoderRepetitionPenaltyLogitsProcessor,
    EpsilonLogitsWarper,
    EtaLogitsWarper,
    ExponentialDecayLengthPenalty,
    ForcedBOSTokenLogitsProcessor,
    ForcedEOSTokenLogitsProcessor,
    InfNanRemoveLogitsProcessor,
    LogitNormalization,
    MinLengthLogitsProcessor,
    MinNewTokensLengthLogitsProcessor,
    NoBadWordsLogitsProcessor,
    PrefixConstrainedLogitsProcessor,
    SequenceBiasLogitsProcessor,
    TopHLogitsWarper,
    TypicalLogitsWarper,
    UnbatchedClassifierFreeGuidanceLogitsProcessor,
)
from gptqmodel.models.ports.runtime.generation_primitives import (
    BaseStreamer,
    LogitsProcessor,
    LogitsProcessorList,
    StoppingCriteria,
    StoppingCriteriaList,
)
from gptqmodel.models.ports.runtime.generation_stopping import (
    ConfidenceCriteria,
    MaxTimeCriteria,
    StopStringCriteria,
    validate_stopping_criteria,
)


_RUNTIME = Path(__file__).resolve().parents[1] / "gptqmodel" / "models" / "ports" / "runtime"


def _transformers_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text())
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers"):
            found.append((node.lineno, node.module))
        elif isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names if alias.name.startswith("transformers"))
    return found


def test_generation_mixin_is_package_owned_with_distinct_framework_identity():
    framework_mixin = transformers.generation.GenerationMixin
    assert generation.GenerationMixin is generation_mixin.GenerationMixin
    assert generation.GenerationMixin is not framework_mixin
    assert not issubclass(framework_mixin, generation.GenerationMixin)
    assert not isinstance(framework_mixin(), generation.GenerationMixin)
    # Model classes remain plain classes so instance `__class__` reassignment
    # (for example the defuser class-path alias) keeps working.
    assert "__class__" not in generation.GenerationMixin.__dict__


def test_framework_compat_preserves_subclass_identity():
    class _Model(generation.GenerationMixin):
        pass

    model = _Model()
    assert model.__class__ is _Model
    assert isinstance(model, generation.GenerationMixin)


@pytest.mark.parametrize(
    "name",
    [
        "generation_mixin.py",
        "generation_candidate.py",
        "generation_logits.py",
        "generation_stopping.py",
        "generation_helpers.py",
    ],
)
def test_generation_modules_do_not_import_framework_generation(name):
    assert _transformers_imports(_RUNTIME / name) == []


def test_continuous_adapter_is_package_owned():
    from gptqmodel.models.ports.runtime.continuous_batching import continuous_api

    assert _transformers_imports(_RUNTIME / "generation_continuous.py") == []
    assert generation_continuous.ContinuousMixin is continuous_api.ContinuousMixin
    assert issubclass(generation_mixin.GenerationMixin, continuous_api.ContinuousMixin)


def test_continuous_mixin_keeps_public_entry_points():
    for name in (
        "init_continuous_batching",
        "destroy_cached_continuous_batching_manager",
        "continuous_batching_context_manager",
        "generate_batch",
    ):
        assert callable(getattr(generation_continuous.ContinuousMixin, name))


@pytest.fixture(scope="module")
def paired_models():
    from transformers import LlamaConfig as FrameworkLlamaConfig
    from transformers import LlamaForCausalLM as FrameworkLlamaForCausalLM

    kwargs = {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(**kwargs)).eval()
    framework_model = FrameworkLlamaForCausalLM(FrameworkLlamaConfig(**kwargs)).eval()

    renames = (
        (".post_attn_layernorm.", ".post_attention_layernorm."),
        ("model.token_embedding.", "model.embed_tokens."),
        (".self_attn.q.", ".self_attn.q_proj."),
        (".self_attn.k.", ".self_attn.k_proj."),
        (".self_attn.v.", ".self_attn.v_proj."),
        (".self_attn.out.", ".self_attn.o_proj."),
        (".mlp.gate.", ".mlp.gate_proj."),
        (".mlp.up.", ".mlp.up_proj."),
        (".mlp.down.", ".mlp.down_proj."),
    )
    state = {}
    for key, value in model.state_dict().items():
        mapped = key
        for old, new in renames:
            mapped = mapped.replace(old, new)
        state[mapped] = value
    missing, unexpected = framework_model.load_state_dict(state, strict=False)
    assert not missing and not unexpected

    input_ids = torch.tensor([[1, 3, 4, 5]])
    return model, framework_model, input_ids


def _generate(model, input_ids, **kwargs):
    with torch.no_grad():
        return model.generate(input_ids, **kwargs)


def test_greedy_decode_matches_framework(paired_models):
    model, framework_model, input_ids = paired_models
    kwargs = {"max_new_tokens": 5, "do_sample": False, "eos_token_id": None}
    assert torch.equal(_generate(model, input_ids, **kwargs), _generate(framework_model, input_ids, **kwargs))


def test_beam_search_matches_framework(paired_models):
    model, framework_model, input_ids = paired_models
    kwargs = {"max_new_tokens": 4, "num_beams": 2, "do_sample": False, "eos_token_id": None, "pad_token_id": 0}
    assert torch.equal(_generate(model, input_ids, **kwargs), _generate(framework_model, input_ids, **kwargs))


def test_sampling_matches_framework_with_same_seed(paired_models):
    model, framework_model, input_ids = paired_models
    kwargs = {
        "max_new_tokens": 4,
        "do_sample": True,
        "top_k": 5,
        "top_p": 0.9,
        "temperature": 0.8,
        "eos_token_id": None,
    }
    torch.manual_seed(123)
    ours = _generate(model, input_ids, **kwargs)
    torch.manual_seed(123)
    theirs = _generate(framework_model, input_ids, **kwargs)
    assert torch.equal(ours, theirs)


def test_cache_handling_matches_framework(paired_models):
    model, framework_model, input_ids = paired_models
    kwargs = {
        "max_new_tokens": 4,
        "do_sample": False,
        "eos_token_id": None,
        "cache_implementation": "static",
        "max_cache_len": 16,
    }
    assert torch.equal(_generate(model, input_ids, **kwargs), _generate(framework_model, input_ids, **kwargs))

    output = _generate(model, input_ids, max_new_tokens=2, do_sample=False, eos_token_id=None, return_dict_in_generate=True)
    assert isinstance(output, generation_outputs.GenerateDecoderOnlyOutput)
    assert isinstance(output.cache, cache.DynamicCache)
    assert not isinstance(output.cache, transformers.cache_utils.DynamicCache)


def test_logits_processor_pipeline_matches_framework(paired_models):
    model, _, _ = paired_models
    config = GenerationConfig(
        eos_token_id=2,
        min_length=6,
        min_new_tokens=2,
        sequence_bias={(2,): -1.0, (1, 2): 2.0},
        encoder_repetition_penalty=1.2,
        bad_words_ids=[[7, 8]],
        forced_bos_token_id=1,
        forced_eos_token_id=2,
        remove_invalid_values=True,
        exponential_decay_length_penalty=(2, 1.5),
        suppress_tokens=[9],
        begin_suppress_tokens=[10],
        do_sample=True,
        temperature=0.8,
        top_h=0.5,
        top_k=5,
        top_p=0.9,
        min_p=0.05,
        typical_p=0.9,
        epsilon_cutoff=0.1,
        eta_cutoff=0.1,
        renormalize_logits=True,
        num_beams=2,
    )
    encoder_input_ids = torch.tensor([[1, 2, 3]])

    ours = model._get_logits_processor(
        config,
        input_ids_seq_length=4,
        encoder_input_ids=encoder_input_ids,
        device="cpu",
    )
    config._eos_token_tensor = torch.tensor([2])  # Transformers oracle only
    theirs = framework_utils.GenerationMixin._get_logits_processor(
        model,
        config,
        input_ids_seq_length=4,
        encoder_input_ids=encoder_input_ids,
        device="cpu",
    )
    assert [type(processor).__name__ for processor in ours] == [type(processor).__name__ for processor in theirs]
    assert {
        "MinLengthLogitsProcessor",
        "MinNewTokensLengthLogitsProcessor",
        "EncoderRepetitionPenaltyLogitsProcessor",
        "NoBadWordsLogitsProcessor",
        "ForcedBOSTokenLogitsProcessor",
        "ForcedEOSTokenLogitsProcessor",
        "InfNanRemoveLogitsProcessor",
        "ExponentialDecayLengthPenalty",
        "TopHLogitsWarper",
        "TypicalLogitsWarper",
        "EpsilonLogitsWarper",
        "EtaLogitsWarper",
        "LogitNormalization",
    } <= {type(processor).__name__ for processor in ours}


def test_stopping_criteria_pipeline_matches_framework(paired_models):
    model, _, _ = paired_models
    config = GenerationConfig(max_new_tokens=3, eos_token_id=2)

    ours = model._get_stopping_criteria(config, stopping_criteria=StoppingCriteriaList())
    config._eos_token_tensor = torch.tensor([2])  # Transformers oracle only
    theirs = framework_utils.GenerationMixin._get_stopping_criteria(
        model, config, stopping_criteria=StoppingCriteriaList()
    )
    assert [type(criteria).__name__ for criteria in ours] == [type(criteria).__name__ for criteria in theirs]


def test_custom_logits_processor_and_stopping_criteria(paired_models):
    model, framework_model, input_ids = paired_models

    class _ForceToken(LogitsProcessor):
        def __call__(self, input_ids, scores):
            scores = scores.clone()
            scores[:, 5] = 100.0
            return scores

    class _StopAtLength(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.full((input_ids.shape[0],), input_ids.shape[1] >= 7, device=input_ids.device)

    kwargs = {"max_new_tokens": 6, "do_sample": False, "eos_token_id": None}
    ours = _generate(
        model,
        input_ids,
        logits_processor=LogitsProcessorList([_ForceToken()]),
        stopping_criteria=StoppingCriteriaList([_StopAtLength()]),
        **kwargs,
    )
    theirs = _generate(
        framework_model,
        input_ids,
        logits_processor=framework_logits.LogitsProcessorList([_ForceToken()]),
        stopping_criteria=framework_stopping.StoppingCriteriaList([_StopAtLength()]),
        **kwargs,
    )
    assert torch.equal(ours, theirs)
    assert ours.shape[1] == 7


def test_generate_outputs_match_framework(paired_models):
    from transformers.generation.utils import GenerateDecoderOnlyOutput as FrameworkOutput

    model, framework_model, input_ids = paired_models
    kwargs = {
        "max_new_tokens": 3,
        "do_sample": False,
        "eos_token_id": None,
        "return_dict_in_generate": True,
        "output_scores": True,
        "output_logits": True,
    }
    ours = _generate(model, input_ids, **kwargs)
    theirs = _generate(framework_model, input_ids, **kwargs)

    assert isinstance(ours, generation_outputs.GenerateDecoderOnlyOutput)
    assert isinstance(theirs, FrameworkOutput)
    assert torch.equal(ours.sequences, theirs.sequences)
    assert len(ours.scores) == len(theirs.scores)
    assert all(torch.equal(a, b) for a, b in zip(ours.scores, theirs.scores))
    assert len(ours.logits) == len(theirs.logits)
    assert all(torch.equal(a, b) for a, b in zip(ours.logits, theirs.logits))


def test_streamer_receives_matching_tokens(paired_models):
    class _Collect(BaseStreamer):
        def __init__(self):
            self.chunks = []

        def put(self, value):
            self.chunks.append(value.clone())

        def end(self):
            pass

    model, framework_model, input_ids = paired_models
    ours_streamer = _Collect()
    theirs_streamer = _Collect()
    kwargs = {"max_new_tokens": 4, "do_sample": False, "eos_token_id": None}
    _generate(model, input_ids, streamer=ours_streamer, **kwargs)
    _generate(framework_model, input_ids, streamer=theirs_streamer, **kwargs)
    assert len(ours_streamer.chunks) == len(theirs_streamer.chunks)
    assert all(torch.equal(a, b) for a, b in zip(ours_streamer.chunks, theirs_streamer.chunks))


def test_assisted_generation_matches_framework(paired_models):
    from transformers import LlamaConfig as FrameworkLlamaConfig
    from transformers import LlamaForCausalLM as FrameworkLlamaForCausalLM

    model, framework_model, _ = paired_models
    repeated = torch.tensor([[1, 3, 4, 5, 1, 3]])
    kwargs = {
        "max_new_tokens": 4,
        "do_sample": False,
        "eos_token_id": None,
        "prompt_lookup_num_tokens": 2,
    }
    assert torch.equal(_generate(model, repeated, **kwargs), _generate(framework_model, repeated, **kwargs))

    assistant = LlamaForCausalLM(LlamaConfig(**model.config.to_dict())).eval()
    assistant.load_state_dict(model.state_dict())
    framework_assistant = FrameworkLlamaForCausalLM(
        FrameworkLlamaConfig(**framework_model.config.to_dict())
    ).eval()
    framework_assistant.load_state_dict(framework_model.state_dict())
    kwargs = {"max_new_tokens": 4, "do_sample": False, "eos_token_id": None}
    assert torch.equal(
        _generate(model, repeated, assistant_model=assistant, **kwargs),
        _generate(framework_model, repeated, assistant_model=framework_assistant, **kwargs),
    )


def test_new_logits_processors_match_framework():
    torch.manual_seed(0)
    input_ids = torch.randint(0, 8, (2, 6))
    scores = torch.randn(2, 10)
    encoder_input_ids = torch.tensor([[1, 2, 3], [3, 4, 5]])

    pairs = [
        (
            MinLengthLogitsProcessor(8, eos_token_id=2),
            framework_logits.MinLengthLogitsProcessor(8, eos_token_id=2),
        ),
        (
            MinNewTokensLengthLogitsProcessor(3, 5, eos_token_id=2),
            framework_logits.MinNewTokensLengthLogitsProcessor(3, 5, eos_token_id=2),
        ),
        (
            EncoderRepetitionPenaltyLogitsProcessor(1.2, encoder_input_ids),
            framework_logits.EncoderRepetitionPenaltyLogitsProcessor(1.2, encoder_input_ids),
        ),
        (TopHLogitsWarper(0.5), framework_logits.TopHLogitsWarper(0.5)),
        (TypicalLogitsWarper(0.9), framework_logits.TypicalLogitsWarper(0.9)),
        (EpsilonLogitsWarper(0.1), framework_logits.EpsilonLogitsWarper(0.1)),
        (EtaLogitsWarper(0.1), framework_logits.EtaLogitsWarper(0.1)),
        (
            EncoderNoRepeatNGramLogitsProcessor(2, encoder_input_ids[:1]),
            framework_logits.EncoderNoRepeatNGramLogitsProcessor(2, encoder_input_ids[:1]),
        ),
        (
            SequenceBiasLogitsProcessor([[[1, 2], -2.0], [[3], 1.5]]),
            framework_logits.SequenceBiasLogitsProcessor([[[1, 2], -2.0], [[3], 1.5]]),
        ),
        (
            NoBadWordsLogitsProcessor([[1, 2], [3]], eos_token_id=0),
            framework_logits.NoBadWordsLogitsProcessor([[1, 2], [3]], eos_token_id=0),
        ),
        (
            PrefixConstrainedLogitsProcessor(lambda batch_id, sent: [0, 1, 2], num_beams=1),
            framework_logits.PrefixConstrainedLogitsProcessor(lambda batch_id, sent: [0, 1, 2], num_beams=1),
        ),
        (ForcedBOSTokenLogitsProcessor(1), framework_logits.ForcedBOSTokenLogitsProcessor(1)),
        (
            ForcedEOSTokenLogitsProcessor(7, eos_token_id=2),
            framework_logits.ForcedEOSTokenLogitsProcessor(7, eos_token_id=2),
        ),
        (InfNanRemoveLogitsProcessor(), framework_logits.InfNanRemoveLogitsProcessor()),
        (
            ExponentialDecayLengthPenalty((1, 1.5), eos_token_id=2, input_ids_seq_length=3),
            framework_logits.ExponentialDecayLengthPenalty((1, 1.5), eos_token_id=2, input_ids_seq_length=3),
        ),
        (LogitNormalization(), framework_logits.LogitNormalization()),
    ]
    for ours, theirs in pairs:
        assert torch.equal(ours(input_ids, scores), theirs(input_ids, scores)), type(ours).__name__

    special_scores = torch.tensor([[float("nan"), float("inf"), float("-inf"), 1.0]])
    assert torch.equal(
        InfNanRemoveLogitsProcessor()(input_ids[:1], special_scores),
        framework_logits.InfNanRemoveLogitsProcessor()(input_ids[:1], special_scores),
    )

    class _Out:
        def __init__(self, logits):
            self.logits = logits

        def get(self, key, default=None):
            return default

    class _DummyModel:
        def __call__(self, input_ids, attention_mask=None, use_cache=True, cache=None):
            base = torch.arange(input_ids.shape[-1], dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
            logits = base.repeat(input_ids.shape[0], 1, 10)
            return _Out(logits)

    ours = UnbatchedClassifierFreeGuidanceLogitsProcessor(1.5, _DummyModel())
    theirs = framework_logits.UnbatchedClassifierFreeGuidanceLogitsProcessor(1.5, _DummyModel())
    assert torch.equal(ours(input_ids, scores), theirs(input_ids, scores))


def test_new_stopping_criteria_match_framework():
    input_ids = torch.tensor([[1, 2, 3], [1, 2, 4]])
    past = time.time() - 10.0
    assert torch.equal(
        MaxTimeCriteria(5.0, initial_timestamp=past)(input_ids, None),
        framework_stopping.MaxTimeCriteria(5.0, initial_timestamp=past)(input_ids, None),
    )
    future = time.time() + 100.0
    assert torch.equal(
        MaxTimeCriteria(5.0, initial_timestamp=future)(input_ids, None),
        framework_stopping.MaxTimeCriteria(5.0, initial_timestamp=future)(input_ids, None),
    )

    scores = (torch.tensor([[0.0, 0.0, 0.0, 10.0, 0.0]]),)
    for threshold in (0.9, 0.9999):
        assert (
            ConfidenceCriteria(threshold)(input_ids, scores)
            == framework_stopping.ConfidenceCriteria(threshold)(input_ids, scores)
        )

    class _FakeTokenizer:
        def __init__(self, vocab):
            self._vocab = vocab
            self._inverse = {index: token for token, index in vocab.items()}
            self.backend_tokenizer = None

        def get_vocab(self):
            return dict(self._vocab)

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [self._vocab[char] for char in text]}

        def _convert_id_to_token(self, index):
            return self._inverse[index]

        def convert_tokens_to_string(self, tokens):
            return "".join(tokens)

    vocab = {char: index for index, char in enumerate("abcdefstop")}
    tokenizer = _FakeTokenizer(vocab)
    stop_input_ids = torch.tensor([[vocab["s"], vocab["t"], vocab["o"], vocab["p"]]])
    assert torch.equal(
        StopStringCriteria(tokenizer, "stop")(stop_input_ids, None),
        framework_stopping.StopStringCriteria(tokenizer, "stop")(stop_input_ids, None),
    )

    ours = validate_stopping_criteria(StoppingCriteriaList(), max_length=5)
    theirs = framework_stopping.validate_stopping_criteria(framework_stopping.StoppingCriteriaList(), max_length=5)
    assert [type(criteria).__name__ for criteria in ours] == [type(criteria).__name__ for criteria in theirs]
    assert ours.max_length == theirs.max_length == 5


def test_generation_mixin_is_available_on_ports():
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=16,
        )
    )
    assert isinstance(model, generation_mixin.GenerationMixin)
    assert not isinstance(model, transformers.generation.GenerationMixin)


def test_generation_state_is_request_local(paired_models):
    model, _, _ = paired_models
    config = GenerationConfig(eos_token_id=[2, 3], bos_token_id=1)
    before = config.to_dict()
    first = model._prepare_special_tokens(config, device="cpu")
    second = model._prepare_special_tokens(config, device="cpu")
    assert first.eos.tolist() == [2, 3]
    assert first.pad.item() == 2
    assert first.bos.item() == 1
    assert second.eos.data_ptr() != first.eos.data_ptr()
    assert config.to_dict() == before
    assert not any(isinstance(value, torch.Tensor) for value in vars(config).values())


@pytest.mark.parametrize("full_prompt", [True, False])
@torch.inference_mode()
def test_resume_with_elided_mask(paired_models, full_prompt, monkeypatch):
    model, _, ids = paired_models
    expected = model.generate(ids, max_new_tokens=2, do_sample=False)
    prefix = model(ids[:, :2], use_cache=True).cache
    original = model._prefill
    lengths = []

    def prefill(input_ids, generation_config, model_kwargs, **kwargs):
        assert "_mask_length" not in vars(generation_config)
        assert model_kwargs["attention_mask"] is None
        lengths.append(kwargs["mask_length"])
        return original(input_ids, generation_config, model_kwargs, **kwargs)

    monkeypatch.setattr(model, "_prefill", prefill)
    result = model.generate(
        ids if full_prompt else ids[:, 2:], cache=prefix, attention_mask=torch.ones_like(ids),
        max_new_tokens=2, do_sample=False,
    )
    assert lengths == [ids.shape[1]]
    assert torch.equal(result, expected if full_prompt else expected[:, 2:])


def test_decoder_prefix_follows_head_policy():
    from gptqmodel.models.ports.donut.modeling import DonutForConditionalGeneration
    from gptqmodel.models.ports.native.whisper.modeling_whisper import WhisperForConditionalGeneration

    class DonutNameOnly(generation.GenerationMixin):
        pass

    ids = torch.tensor([[7, 8]])
    start = torch.tensor([2])
    for head in (DonutForConditionalGeneration, WhisperForConditionalGeneration, DonutNameOnly):
        model = object.__new__(head)
        kwargs = {"decoder_input_ids": ids, "decoder_attention_mask": torch.ones_like(ids)}
        prefix, kwargs = model._prepare_decoder_input_ids_for_generation(1, "input_ids", kwargs, start, ids.device)
        assert prefix.tolist() == ([[2, 7, 8]] if head is DonutNameOnly else [[7, 8]])
        assert torch.equal(kwargs["decoder_attention_mask"], torch.ones_like(prefix))
        initial, _ = model._prepare_decoder_input_ids_for_generation(1, "input_ids", {}, start, ids.device)
        assert initial.tolist() == [[2]]


def test_internal_kv_sharing_does_not_qualify_assistant_target():
    from gptqmodel.models.ports.gemma4_assistant.modeling import Gemma4AssistantForCausalLM
    from gptqmodel.models.ports.native.gemma3n.modeling_gemma3n import Gemma3nForCausalLM

    target = object.__new__(Gemma3nForCausalLM)
    assistant = object.__new__(Gemma4AssistantForCausalLM)
    with pytest.raises(ValueError, match="provides shared_kv_states"):
        target._get_candidate_generator(GenerationConfig(), None, None, None, [], {}, assistant)


def test_default_cache_is_declared_by_generation_heads():
    from gptqmodel.models.ports.native.minimax.modeling_minimax import MiniMaxForCausalLM
    from gptqmodel.models.ports.native.minimax_m2.modeling_minimax_m2 import MiniMaxM2ForCausalLM
    from gptqmodel.models.ports.native.minimax_m3_vl.modeling_minimax_m3_vl import MiniMaxM3VLForCausalLM
    from gptqmodel.models.ports.reformer import ReformerModelWithLMHead
    from gptqmodel.models.ports.rwkv import RwkvForCausalLM
    from gptqmodel.models.ports.xlnet_decoder import XLNetLMHeadModel
    from gptqmodel.models.ports.xlstm import xLSTMForCausalLM

    class MiniMaxNameOnly(generation.GenerationMixin):
        pass

    class RenamedHead(MiniMaxForCausalLM):
        pass

    from gptqmodel_torch.cache_traits import CacheOwner

    for head in (MiniMaxNameOnly, MiniMaxM2ForCausalLM, MiniMaxM3VLForCausalLM):
        assert head.cache_traits.owner is CacheOwner.RUNTIME
    for head in (RenamedHead, MiniMaxForCausalLM, ReformerModelWithLMHead, RwkvForCausalLM,
                 XLNetLMHeadModel, xLSTMForCausalLM):
        assert head.cache_traits.owner is CacheOwner.MODEL
