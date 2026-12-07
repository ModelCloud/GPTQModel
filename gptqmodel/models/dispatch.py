# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve text-generation forward contracts for the continuous scheduler."""
from dataclasses import dataclass
from inspect import Parameter, signature
from types import SimpleNamespace

import torch


def is_dispatch_cache(cache):
    return getattr(cache, "is_paged_dispatch_cache", False) is True


# These decoders use model-specific cache layouts or patch a previously decoded token.
_PREFIX_MODELS = frozenset("""
agnes bailing_moe bailing_hybrid blt brumby cpmant deci deepseek_v41 hymba internlm
kimi_linear kimi_k3 longllama nanbeige nemotron_h_puzzle nemotron-nas
raon1_mini sensenova_loop
""".split())

_NON_CAUSAL = frozenset("""
diffusion_gemma dream llada2 nemotron_labs_diffusion decision_transformer jev openvla musicgen musicgen_decoder musicgen_melody_decoder
""".split())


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
        if self.family == "reformer":
            # LSH rotation seeds and bucket-factor decisions are local to a generation.
            # Preserve each request's decoder-owned cache as cohorts regroup.
            logits = []
            for i, request in enumerate(cache.requests):
                output = self.forward(input_ids=input_ids[i:i + 1], cache=request.model_state.get("reformer"),
                                      use_cache=True)
                request.model_state["reformer"] = output.cache
                logits.append(output.logits)
            return SimpleNamespace(logits=torch.cat(logits))
        if self.family == "xlnet":
            memories = None
            if cache.get_seq_length():
                last_token = cache.get_recurrent_state(0, 1)
                input_ids = torch.cat((last_token, input_ids), dim=1)
                memories = tuple(cache.get_recurrent_state(i).transpose(0, 1)
                                 for i in range(self.model.config.n_layer))
            prepared = self.model.prepare_inputs_for_generation(input_ids, mems=memories, use_mems=True)
            output = self.forward(**prepared)
            cache.update_recurrent_state(input_ids[:, -1:], 0, 1)
            for i, state in enumerate(output.mems):
                cache.update_recurrent_state(state.transpose(0, 1), i)
            return output
        if self.family == "qwen":
            cache.ntk_alpha = cache.get_recurrent_state(0) if cache.get_seq_length() else None
        kwargs["input_ids"] = input_ids
        if self.replay_prefix:
            kwargs["use_cache"] = False
        elif self.family == "rwkv":
            kwargs["state"] = ([cache.get_recurrent_state(0, i) for i in range(5)]
                               if cache.get_seq_length() else None)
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
        output = self.forward(**kwargs)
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
    family = getattr(config, "model_type", "")
    name = type(model).__name__
    if family in _NON_CAUSAL or getattr(config, "is_encoder_decoder", False):
        return None
    if not getattr(model, "can_generate", lambda: False)() and not name.endswith(("ForCausalLM", "LMHeadModel", "WithLMHeadModel", "ForConditionalGeneration",
                          "ModelWithLMHead")) and name not in {
            "BertGenerationDecoder", "MiniCPMV", "MiniCPMO", "Ovis", "Ovis2_5", "InternVLChatModel",
            "NemotronH_Omni_Reasoning_V3"}:
        return None
    params = signature(model.forward).parameters
    if "input_ids" not in params:
        return None
    if any(p.default is Parameter.empty and p.name not in {"input_ids", "past_key_values", "cache", "attention_mask", "use_cache"} and
           p.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY) for p in params.values()):
        return None
    variadic = any(p.kind is Parameter.VAR_KEYWORD for p in params.values())
    keyword = "past_key_values" if "past_key_values" in params and "cache" not in params else "cache"
    replay = family in _PREFIX_MODELS or bool(getattr(config, "pre_seq_len", 0))
    if family in {"kimi_linear", "bailing_hybrid"} and ".ports.native." in type(model).__module__:
        replay = False
    if not replay and family not in {"rwkv", "xlnet"} and keyword not in params and not variadic:
        return None
    full_prefill = family.lower() in {"deci", "nemotron-nas", "internlm", "longllama", "unlimited_ocr",
                                    "reformer", "xlnet"} or (family == "qwen" and config.use_dynamic_ntk)
    rope = getattr(config, "rope_parameters", None) or {}
    mixed = family == "llama" and rope.get("rope_type", "default") == "default"
    return DispatchModel(model, model if forward is None else forward, frozenset(params), variadic,
                         family, keyword, replay, not mixed, full_prefill)
