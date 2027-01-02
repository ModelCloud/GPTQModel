# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve text-generation forward contracts for the continuous scheduler."""

from dataclasses import dataclass
from inspect import Parameter, signature
from types import SimpleNamespace

import torch

from gptqmodel_torch.execution_traits import model_execution_traits
from gptqmodel_torch.text_traits import StateLayout, TextTraits


def create_speech_dispatch(model, **kwargs):
    from gptqmodel_torch.speech_dispatch import SpeechDispatch

    from .ports.native.parakeet.generation_parakeet import ParakeetRNNTGenerateOutput

    return SpeechDispatch(model, result_factory=ParakeetRNNTGenerateOutput, **kwargs)


def is_dispatch_cache(cache):
    return getattr(cache, "is_paged_dispatch_cache", False) is True


class _LearnedPrefixCache:
    """Keep the model's implicit learned prefix separate from the scheduler's token pages."""

    def __init__(self, cache, prefix_length, separate_prefix=False):
        self.cache = cache
        self.separate_prefix = separate_prefix
        self.prefix_length = prefix_length

    def get_seq_length(self, layer_idx=0):
        seen = self.cache.get_seq_length(layer_idx)
        return seen + self.prefix_length if seen else 0

    def update(self, key, value, layer_idx):
        slot = ("learned_prefix", layer_idx)
        pages = [request.pages[0].layers for request in self.cache.requests]
        if slot in pages[0]:
            prefix_key = torch.stack([page[slot][0] for page in pages])
            prefix_value = torch.stack([page[slot][1] for page in pages])
        else:
            if self.separate_prefix:
                prefix_key, prefix_value = key, value
            else:
                prefix_key, key = key.split((self.prefix_length, key.shape[-2] - self.prefix_length), dim=-2)
                prefix_value, value = value.split((self.prefix_length, value.shape[-2] - self.prefix_length), dim=-2)
            for page, k, v in zip(pages, prefix_key, prefix_value, strict=True):
                page[slot] = k.clone(), v.clone()
            if self.separate_prefix:
                return key, value
        key, value = self.cache.update(key, value, layer_idx)
        return torch.cat((prefix_key, key), dim=-2), torch.cat((prefix_value, value), dim=-2)


@dataclass(frozen=True)
class DispatchModel:
    model: object
    forward: object
    parameters: frozenset
    variadic: bool
    traits: TextTraits
    suppress_token_ids: tuple[int, ...]

    @property
    def replay_prefix(self):
        return self.traits.replay_prefix

    @property
    def independent_prefix_replay(self):
        return self.traits.independent_prefix_replay

    @property
    def full_prefill(self):
        return self.traits.full_prefill

    @property
    def model_masks(self):
        return not self.traits.scheduler_mask

    def __call__(self, input_ids, *, cache=None, **kwargs):
        output = self._step(input_ids, cache=cache, **kwargs)
        if self.suppress_token_ids:
            output.logits[..., list(self.suppress_token_ids)] = float("-inf")
        return output

    def _step(self, input_ids, *, cache, **kwargs):
        if not self.variadic:
            kwargs = {k: v for k, v in kwargs.items() if k in self.parameters}
        if getattr(self.model.config, "return_dict", True) is False and (
            self.variadic or "return_dict" in self.parameters
        ):
            kwargs["return_dict"] = True
        if self.traits.query_only_mask and kwargs.get("attention_mask") is not None:
            # The recurrent mixer masks the current query, while the scheduler tracks the full history.
            kwargs["attention_mask"] = kwargs["attention_mask"][..., -input_ids.size(1):]
        if self.traits.prompt_length and not self.traits.separate_prefix:
            if cache.get_seq_length():
                input_ids = input_ids.new_tensor([r.tokens[: r.position + input_ids.shape[1]] for r in cache.requests])
            cache = _LearnedPrefixCache(cache, self.traits.prompt_length)
            if self.variadic or "use_cache" in self.parameters:
                kwargs["use_cache"] = True
        if self.traits.state is StateLayout.REQUEST_CACHE:
            # LSH rotation seeds and bucket-factor decisions are local to a generation.
            # Preserve each request's decoder-owned cache as cohorts regroup.
            logits = []
            if self.variadic or "use_cache" in self.parameters:
                kwargs["use_cache"] = True
            for i, request in enumerate(cache.requests):
                row = {
                    key: value[i : i + 1] if torch.is_tensor(value) and value.ndim and value.size(0) == len(cache.requests)
                    else value
                    for key, value in kwargs.items()
                }
                output = self.forward(
                    input_ids=input_ids[i : i + 1], cache=request.model_state.get("decoder_cache"), **row
                )
                request.model_state["decoder_cache"] = output.cache
                logits.append(output.logits)
            return SimpleNamespace(logits=torch.cat(logits))
        if self.traits.state is StateLayout.RECURRENT_MEMS:
            from gptqmodel_torch.xlnet_state import xlnet_recurrent_step

            # The recurrent segment replays one token and appends a prediction query.
            # Memory positions are masked separately inside the decoder.
            kwargs.pop("use_cache", None)

            def prepare(tokens, **state):
                prepared = self.model.prepare_inputs_for_generation(tokens, **state)
                mask = kwargs.get("attention_mask")
                if mask is not None:
                    width = prepared["input_ids"].size(1) - 1
                    mask = mask[..., -width:]
                    kwargs["attention_mask"] = torch.nn.functional.pad(mask, (width - mask.size(-1), 1), value=1)
                return {**kwargs, **prepared}

            return xlnet_recurrent_step(self.forward, prepare, cache, input_ids, len(self.model.transformer.layer))
        if self.traits.separate_prefix:
            cache = _LearnedPrefixCache(cache, self.traits.prompt_length, separate_prefix=True)
        if self.traits.track_ntk_alpha:
            cache.ntk_alpha = cache.get_recurrent_state(0) if cache.get_seq_length() else None
        kwargs["input_ids"] = input_ids
        if self.replay_prefix:
            if self.variadic or "use_cache" in self.parameters:
                kwargs["use_cache"] = False
        elif self.traits.state is StateLayout.TENSOR_LIST:
            kwargs["state"] = [cache.get_recurrent_state(0, i) for i in range(self.traits.state_slots)] if cache.get_seq_length() else None
        elif self.traits.state is StateLayout.LAYER_TUPLES:
            states = {}
            if cache.get_seq_length():
                for i in range(len(self.model.backbone.blocks)):
                    states[i] = tuple(cache.get_recurrent_state(i, j) for j in range(self.traits.state_slots))
            kwargs["cache"] = SimpleNamespace(rnn_state=states, seqlen_offset=cache.get_seq_length())
        else:
            kwargs["cache"] = cache
        output = self.forward(**kwargs)
        if self.traits.track_ntk_alpha:
            cache.update_recurrent_state(cache.ntk_alpha, 0)
        elif self.traits.state is StateLayout.TENSOR_LIST:
            for i, value in enumerate(output.state):
                cache.update_recurrent_state(value, 0, i)
        elif self.traits.state is StateLayout.LAYER_TUPLES:
            for i, values in output.cache.rnn_state.items():
                for j, value in enumerate(values):
                    cache.update_recurrent_state(value, i, j)
        return output


def resolve_dispatch_model(model, *, forward=None, execution=None):
    """Return a guarded cohort forward and its input requirements for a loaded text decoder."""
    execution = execution or model_execution_traits(model)
    inputs = execution.inputs
    if inputs.text_decoder_path:
        return resolve_dispatch_model(model.get_submodule(inputs.text_decoder_path))
    traits = execution.text
    if traits is None or getattr(model.config, "is_encoder_decoder", False):
        return None
    params = signature(model.forward).parameters
    if "input_ids" not in params:
        return None
    if any(
        p.default is Parameter.empty
        and p.name not in {"input_ids", "cache", "attention_mask", "use_cache"}
        and p.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
        for p in params.values()
    ):
        return None
    variadic = any(p.kind is Parameter.VAR_KEYWORD for p in params.values())
    if (not traits.replay_prefix and traits.state not in {StateLayout.TENSOR_LIST, StateLayout.RECURRENT_MEMS}
            and "cache" not in params and not variadic):
        return None
    return DispatchModel(
        model, model if forward is None else forward, frozenset(params), variadic, traits,
        inputs.suppress_token_ids,
    )
