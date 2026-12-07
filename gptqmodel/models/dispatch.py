# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve text-generation forward contracts for the continuous scheduler."""

from dataclasses import dataclass
from inspect import Parameter, signature
from types import SimpleNamespace

import torch


def create_speech_dispatch(model, **kwargs):
    from gptqmodel_torch.speech_dispatch import SpeechDispatch

    from .ports.native.parakeet.generation_parakeet import ParakeetRNNTGenerateOutput

    return SpeechDispatch(model, result_factory=ParakeetRNNTGenerateOutput, **kwargs)


def is_dispatch_cache(cache):
    return getattr(cache, "is_paged_dispatch_cache", False) is True


# A new byte can repartition BLT's final patch and change earlier global representations.
_PREFIX_MODELS = frozenset({"blt"})

_NON_CAUSAL = {
    "decision_transformer",
    "diffusion_gemma",
    "dream",
    "jev",
    "llada2_moe",
    "musicgen",
    "musicgen_decoder",
    "musicgen_melody_decoder",
    "nemotron_labs_diffusion",
}
_TOKEN_HEAD_SUFFIXES = ("ForCausalLM", "LMHeadModel", "WithLMHeadModel", "ForConditionalGeneration", "ModelWithLMHead")
_TOKEN_HEAD_NAMES = {
    "BertGenerationDecoder",
    "MiniCPMV",
    "MiniCPMO",
    "Ovis",
    "Ovis2_5",
    "InternVLChatModel",
    "NemotronH_Omni_Reasoning_V3",
    "OpenVLAForActionPrediction",
}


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
    family: str
    cache_keyword: str
    replay_prefix: bool
    model_masks: bool
    full_prefill: bool

    def __call__(self, input_ids, *, cache=None, **kwargs):
        if self.family == "cpmant":
            if cache.get_seq_length():
                input_ids = input_ids.new_tensor([r.tokens[: r.position + input_ids.shape[1]] for r in cache.requests])
            return self.forward(
                input_ids=input_ids, cache=_LearnedPrefixCache(cache, self.model.config.prompt_length), use_cache=True
            )
        if self.family == "reformer":
            # LSH rotation seeds and bucket-factor decisions are local to a generation.
            # Preserve each request's decoder-owned cache as cohorts regroup.
            logits = []
            for i, request in enumerate(cache.requests):
                output = self.forward(
                    input_ids=input_ids[i : i + 1], cache=request.model_state.get("reformer"), use_cache=True
                )
                request.model_state["reformer"] = output.cache
                logits.append(output.logits)
            return SimpleNamespace(logits=torch.cat(logits))
        if self.family == "xlnet":
            memories = None
            if cache.get_seq_length():
                last_token = cache.get_recurrent_state(0, 1)
                input_ids = torch.cat((last_token, input_ids), dim=1)
                memories = tuple(
                    cache.get_recurrent_state(i).transpose(0, 1) for i in range(self.model.config.n_layer)
                )
            prepared = self.model.prepare_inputs_for_generation(input_ids, mems=memories, use_mems=True)
            output = self.forward(**prepared)
            cache.update_recurrent_state(input_ids[:, -1:], 0, 1)
            for i, state in enumerate(output.mems):
                cache.update_recurrent_state(state.transpose(0, 1), i)
            return output
        if self.family == "chatglm" and self.model.config.pre_seq_len:
            cache = _LearnedPrefixCache(cache, self.model.config.pre_seq_len, separate_prefix=True)
        if self.family == "qwen":
            cache.ntk_alpha = cache.get_recurrent_state(0) if cache.get_seq_length() else None
        if self.family in {"mamba", "falcon_mamba"} and kwargs.get("attention_mask") is not None:
            # The recurrent mixer masks the current query, while the scheduler tracks the full history.
            kwargs["attention_mask"] = kwargs["attention_mask"][:, -input_ids.size(1):]
        kwargs["input_ids"] = input_ids
        if self.replay_prefix:
            kwargs["use_cache"] = False
        elif self.family == "rwkv":
            kwargs["state"] = [cache.get_recurrent_state(0, i) for i in range(5)] if cache.get_seq_length() else None
        elif self.family == "xlstm":
            states = {}
            if cache.get_seq_length():
                for i in range(self.model.config.num_blocks):
                    states[i] = tuple(cache.get_recurrent_state(i, j) for j in range(3))
            kwargs[self.cache_keyword] = SimpleNamespace(rnn_state=states, seqlen_offset=cache.get_seq_length())
        else:
            kwargs[self.cache_keyword] = cache
        if not self.variadic:
            kwargs = {k: v for k, v in kwargs.items() if k in self.parameters}
        if getattr(self.model.config, "return_dict", True) is False and (
            self.variadic or "return_dict" in self.parameters
        ):
            kwargs["return_dict"] = True
        output = self.forward(**kwargs)
        if self.family == "lfm3_omni":
            from gptqmodel_torch.audio_text import suppress_lfm3_speech_tokens

            return SimpleNamespace(logits=suppress_lfm3_speech_tokens(output.logits, self.model.config))
        if self.family == "qwen":
            cache.update_recurrent_state(cache.ntk_alpha, 0)
        elif self.family == "rwkv":
            for i, value in enumerate(output.state):
                cache.update_recurrent_state(value, 0, i)
        elif self.family == "xlstm":
            for i, values in output.cache.rnn_state.items():
                for j, value in enumerate(values):
                    cache.update_recurrent_state(value, i, j)
        return output


def resolve_dispatch_model(model, *, forward=None):
    """Return a guarded cohort forward and its input requirements for a loaded text decoder."""
    config = getattr(model, "config", None)
    family = getattr(config, "model_type", "").lower()
    # Outer speech/media generation wrappers use their actual text decoder for a
    # text-only cohort. The scheduler holds its reader lock around this call.
    if family in {"qwen2_5_omni", "qwen3_omni_moe"} and hasattr(model, "thinker"):
        return resolve_dispatch_model(model.thinker)
    if family in {"ovis2_6_moe", "ovis2_6_next"} and hasattr(model, "llm"):
        return resolve_dispatch_model(model.llm)
    name = type(model).__name__
    if family in _NON_CAUSAL or getattr(config, "is_encoder_decoder", False):
        return None
    if name.endswith(("ForMaskedLM", "ForSequenceClassification", "ForTokenClassification", "ForQuestionAnswering")):
        return None
    if name not in _TOKEN_HEAD_NAMES and not name.endswith(_TOKEN_HEAD_SUFFIXES):
        if not getattr(model, "can_generate", lambda: False)():
            return None
    params = signature(model.forward).parameters
    if "input_ids" not in params:
        return None
    if any(
        p.default is Parameter.empty
        and p.name not in {"input_ids", "past_key_values", "cache", "attention_mask", "use_cache"}
        and p.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
        for p in params.values()
    ):
        return None
    variadic = any(p.kind is Parameter.VAR_KEYWORD for p in params.values())
    keyword = "past_key_values" if "past_key_values" in params and "cache" not in params else "cache"
    replay = family in _PREFIX_MODELS
    if not replay and family not in {"rwkv", "xlnet"} and keyword not in params and not variadic:
        return None
    full_prefill = (
        family.lower()
        in {
            "deepseek_v41",
            "deepseek_v41_text",
            "hymba",
            "kimi_k3",
            "raon1_mini",
            "deci",
            "nemotron-nas",
            "internlm",
            "longllama",
            "unlimited_ocr",
            "reformer",
            "xlnet",
            "cpmant",
        }
        or (family == "qwen" and config.use_dynamic_ntk)
        or (family == "kimi_linear" and ".ports.kimi_k3." in type(model).__module__)
    )
    rope = getattr(config, "rope_parameters", None) or {}
    mixed = (
        family == "llama"
        and rope.get("rope_type", "default") == "default"
        and getattr(config, "_attn_implementation", None) in {"eager", "sdpa"}
    )
    return DispatchModel(
        model,
        model if forward is None else forward,
        frozenset(params),
        variadic,
        family,
        keyword,
        replay,
        not mixed,
        full_prefill,
    )
