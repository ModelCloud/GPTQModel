# SPDX-License-Identifier: Apache-2.0
"""Hugging Face ``transformers`` implementation of raon-1-mini.

Architecture (released 28.8B / 4.3B-active checkpoint): 25 decoder layers on a 4-stream Raon_mHC
residual, 18 Raon Delta Attention (RDA) layers + 7 NoPE gated
Multi-head Latent Attention (MLA) layers, a dense SiTU-GLU MLP in layer 0 and a 128-expert
top-6 sigmoid-routed MoE with one shared expert everywhere else, and an untied output head.

Every equation follows the training implementation's plain-PyTorch reference:

* Raon_mHC selector, router, SiTU nonlinearity, attention softmax, RDA gates and the RDA recurrent
  state are computed in fp32; GEMM activations live in the model dtype.
* RDA prefill/decode use a pure-PyTorch recurrence; no custom kernel package is required.
* The parameter names are the release checkpoint's tensor names.
* The released checkpoint stores routed experts as MXFP8 (``quant_method: mxfp8``) and loads them
  as E4M3 weights and byte exponents. This port uses portable per-call expansion, not
  upstream's unqualified native Blackwell grouped GEMM or process-global quantizer patch.
"""

from __future__ import annotations

import copy
from functools import partial
from typing import ClassVar, Unpack

import torch
import torch.nn.functional as F
from torch import nn
from transformers import initialization as init
from transformers.cache_utils import Cache, DynamicLayer, LinearAttentionLayer
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_utils import slice_logits_to_keep
from transformers.utils import TransformersKwargs, can_return_tuple, logging
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel.models.dispatch import is_dispatch_cache
from gptqmodel_torch.mx import decode_mxfp8_rows as dequantize_mxfp8
from gptqmodel_torch.raon1_mini_ops import (
    Raon1MiniLayer,
    Raon1MiniMLP,
    Raon1MiniRMSNorm,
    Raon1MiniRouter,
    Raon1MiniShortConv,
    Raon1MiniStreamReadout,
    RaonMHC,
    RaonMHCStreamMix,
)
from gptqmodel_torch.raon1_mini_ops import (
    Raon1MiniMLA as Raon1MiniMLA,
)
from gptqmodel_torch.raon1_mini_ops import (
    Raon1MiniMoE as _Raon1MiniMoE,
)
from gptqmodel_torch.raon1_mini_ops import (
    Raon1MiniRDA as _Raon1MiniRDA,
)
from gptqmodel_torch.raon1_mini_ops import (
    helmert_basis as helmert_basis,
)
from gptqmodel_torch.raon1_mini_ops import (
    situ_glu as situ_glu,
)
from gptqmodel_torch.raon1_mini_ops import (
    torch_recurrent_rda as torch_recurrent_rda,
)

from ..model_entry import TypedPreTrainedModel
from .configuration_raon1_mini import Raon1MiniConfig
from .configuration_raon1_mini import normalize_presence_penalty as normalize_presence_penalty


logger = logging.get_logger(__name__)


class Raon1MiniRoutedLinear(nn.Linear):
    """Dense projection or E4M3 + byte-exponent blocks, expanded only for this call."""

    def __init__(self, in_features, out_features, compressed=False):
        if compressed:
            nn.Module.__init__(self)
            self.in_features = in_features
            self.out_features = out_features
            self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn))
            self.register_parameter("bias", None)
            self.register_buffer("weight_scale_inv", torch.zeros(out_features, in_features // 32, dtype=torch.uint8))
        else:
            super().__init__(in_features, out_features, bias=False)

    def _apply(self, fn, recurse=True):
        if self.weight.dtype != torch.float8_e4m3fn:
            return super()._apply(fn, recurse)
        # Device moves are allowed, but dtype moves must not expand compressed storage.
        device = fn(torch.empty(0, device=self.weight.device)).device
        self.weight = self.weight.to(device=device)
        self.weight_scale_inv = self.weight_scale_inv.to(device=device)
        return self

    def forward(self, hidden):
        weight = self.weight
        if weight.dtype == torch.float8_e4m3fn:
            weight = dequantize_mxfp8(weight, self.weight_scale_inv, hidden.dtype)
        return F.linear(hidden, weight)


def _routed_projection(config, in_features, out_features, *, bias=False):
    return Raon1MiniRoutedLinear(in_features, out_features, bool(config.raon_mxfp8_config))


class Raon1MiniExpert(Raon1MiniMLP):
    def __init__(self, config):
        super().__init__(config, config.moe_intermediate_size, linear=partial(_routed_projection, config))


class Raon1MiniRDA(_Raon1MiniRDA):
    @staticmethod
    def store_history(cache, layer_idx, history, seq):
        if is_dispatch_cache(cache):
            cache._write_state(("conv", layer_idx, 0), history)
        else:
            cache.update_conv_state(history, layer_idx, num_new_tokens=seq)


class Raon1MiniMoE(_Raon1MiniMoE):
    def __init__(self, config, *, linear=nn.Linear):
        super().__init__(config, linear=linear, expert=Raon1MiniExpert)


class Raon1MiniDecoderLayer(Raon1MiniLayer, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx, rda=Raon1MiniRDA, moe=Raon1MiniMoE)


# ---------------------------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------------------------
class Raon1MiniRDACacheLayer(LinearAttentionLayer):
    """RDA layer cache: raw (pre-conv) q|k|v window ``[B, 3*proj, K-1]`` and fp32 recurrent state ``[B, H, V, K]``.

    ``Raon1MiniShortConv`` already returns the exact ``K-1`` window (zero-padded on prefill, zero-width for
    ``K == 1``), so the conv state is stored as given rather than re-padded. The layer counts the tokens it has
    consumed (like ``DynamicSlidingWindowLayer.cumulative_length``) so RDA-only layouts can report a sequence length.
    """

    # States are replaced, not copied into static buffers: beam reordering may change the batch size.
    is_compileable = False

    def __init__(self, **kwargs) -> None:
        super().__init__(number_of_states=1)
        self.cumulative_length = 0

    def update_conv_state(self, conv_states: torch.Tensor, state_idx: int = 0, num_new_tokens: int = 0, **kwargs):
        if self.device is None:
            self.dtype, self.device = conv_states.dtype, conv_states.device
        self.conv_states[state_idx] = conv_states
        self.conv_kernel_size[state_idx] = conv_states.shape[-1]
        self.is_conv_states_initialized[state_idx] = True
        self.has_previous_state[state_idx] = True
        self.cumulative_length += num_new_tokens
        return conv_states

    def update_recurrent_state(self, recurrent_states: torch.Tensor, state_idx: int = 0, **kwargs):
        self.recurrent_states[state_idx] = recurrent_states
        self.is_recurrent_states_initialized[state_idx] = True
        return recurrent_states

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return query_length + self.cumulative_length, 0

    def reset(self) -> None:
        super().reset()
        self.cumulative_length = 0


class Raon1MiniDynamicCache(Cache):
    """Hybrid cache: ``Raon1MiniRDACacheLayer`` for ``linear_attention`` layers, ``DynamicLayer`` for MLA layers.

    MLA layers store ``[B, H, T, 192]`` keys and ``[B, H, T, 128]`` values.
    """

    def __init__(self, config: Raon1MiniConfig) -> None:
        layers = [
            Raon1MiniRDACacheLayer() if kind == "linear_attention" else DynamicLayer() for kind in config.layer_types
        ]
        super().__init__(layers=layers)

    # RDA-only layouts have no attention layer to read the length from; every RDA layer counts its tokens.
    def get_seq_length(self, layer_idx: int = 0) -> int:
        if all(self.is_linear):
            return self.layers[layer_idx].get_seq_length()
        return super().get_seq_length(layer_idx)

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        if all(self.is_linear):
            return self.layers[layer_idx].get_mask_sizes(query_length)
        return super().get_mask_sizes(query_length, layer_idx)


# ---------------------------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------------------------
class Raon1MiniPreTrainedModel(TypedPreTrainedModel):
    config: Raon1MiniConfig
    config_class = Raon1MiniConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False
    _no_split_modules: ClassVar[list[str]] = ["Raon1MiniDecoderLayer"]
    _skip_keys_device_placement = ["cache"]
    _supports_sdpa = True
    _supports_flash_attn = False
    _is_stateful = True
    _can_record_outputs: ClassVar[dict] = {
        "hidden_states": OutputRecorder(Raon1MiniStreamReadout, capture_initial_hidden_state=False),
    }
    # The checkpoint stores these in fp32 and the math reads them in fp32; never downcast them on load.
    _keep_in_fp32_modules: ClassVar[list[str]] = [
        "A_log",
        "dt_bias",
        "e_score_correction_bias",
        "eta",
    ]
    _keep_in_fp32_modules_strict: ClassVar[list[str]] = [
        "A_log",
        "dt_bias",
        "e_score_correction_bias",
        "eta",
    ]

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        # Go through transformers.initialization: those initialisers are no-ops for parameters that
        # from_pretrained already loaded, so a plain in-place normal_() here would clobber checkpoints.
        if isinstance(module, Raon1MiniRoutedLinear) and module.weight.dtype == torch.float8_e4m3fn:
            init.zeros_(module.weight)
            init.constant_(module.weight_scale_inv, 127)
            return
        super()._init_weights(module)
        std = self.config.initializer_range
        if isinstance(module, Raon1MiniRMSNorm):
            init.ones_(module.weight)
        elif isinstance(module, Raon1MiniShortConv):
            init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, Raon1MiniRouter):
            init.normal_(module.weight, mean=0.0, std=std)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, Raon1MiniRDA):
            init.zeros_(module.A_log)
            init.zeros_(module.dt_bias)
        elif isinstance(module, RaonMHCStreamMix):
            init.normal_(module.phi_z, mean=0.0, std=std)
            init.ones_(module.alpha_z)
            init.zeros_(module.b_z)
            init.zeros_(module.eta)
        elif isinstance(module, RaonMHC):
            init.normal_(module.phi_pre, mean=0.0, std=std)
            init.normal_(module.phi_post, mean=0.0, std=std)
            init.ones_(module.alpha_pre)
            init.ones_(module.alpha_post)
            init.zeros_(module.b_pre)
            init.zeros_(module.b_post)


class Raon1MiniModel(Raon1MiniPreTrainedModel):
    """Embedding -> 4-stream expansion -> decoder layers -> mean reduction -> final norm."""

    def __init__(self, config: Raon1MiniConfig) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([Raon1MiniDecoderLayer(config, i) for i in range(config.layers_hidden)])
        self.norm = Raon1MiniRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.stream_readout = Raon1MiniStreamReadout()
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Raon1MiniDynamicCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Pass exactly one of input_ids or inputs_embeds.")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if cache is not None and not isinstance(cache, Raon1MiniDynamicCache) and not is_dispatch_cache(cache):
            raise TypeError("Raon requires its own hybrid RDA/MLA cache.")
        length = inputs_embeds.shape[1]
        past_length = cache.get_seq_length() if cache is not None else 0
        if attention_mask is not None and (
            attention_mask.ndim != 2 or attention_mask.shape != (inputs_embeds.shape[0], past_length + length)
        ):
            raise ValueError("Raon attention_mask must cover the complete cached key sequence.")
        if cache is not None and not use_cache:
            cache = copy.deepcopy(cache)
        if use_cache and cache is None:
            cache = Raon1MiniDynamicCache(self.config)
        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=cache,
            position_ids=position_ids,
        )
        token_mask = None
        if attention_mask is not None and attention_mask.dim() == 2 and not bool(attention_mask.all()):
            token_mask = attention_mask[:, -inputs_embeds.shape[1] :]

        n = self.config.raon_mhc_streams
        stream = inputs_embeds.unsqueeze(2).expand(-1, -1, n, -1).contiguous()
        for layer in self.layers:
            # Recorded as a hidden state: the streams reduced to [batch, tokens, hidden] before each layer.
            self.stream_readout(stream)
            stream = layer(
                stream,
                attention_mask=causal_mask,
                token_mask=token_mask,
                cache=cache,
            )
        hidden = self.norm(self.stream_readout(stream))
        return BaseModelOutputWithPast(
            last_hidden_state=hidden,
            past_key_values=cache if use_cache else None,
        )


class Raon1MiniPresencePenaltyLogitsProcessor:
    """Subtract ``penalty`` from the logits of every token generated so far.

    Matches vLLM's presence penalty: prompt tokens are not penalized and a token
    is penalized once however often it appeared. ``prompt_length`` is the padded
    prompt width, the same for every row of a batch.
    """

    def __init__(self, penalty: float, prompt_length: int) -> None:
        self.penalty = penalty
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        generated = input_ids[:, self.prompt_length :]
        if generated.shape[1] == 0:
            return scores
        seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, generated, True)
        return scores - self.penalty * seen.to(scores.dtype)


class Raon1MiniForCausalLM(Raon1MiniPreTrainedModel, GenerationMixin):
    """raon-1-mini causal language model with the untied ``lm_head``."""

    _tied_weights_keys = None

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        # RDA conv windows and recurrent state require the Raon hybrid cache.
        return False

    def generate(self, *args, presence_penalty: float | None = None, **kwargs):
        # GenerationConfig rejects keys it does not define, so carry this one in ourselves.
        if presence_penalty is not None:
            config = copy.deepcopy(kwargs.get("generation_config") or self.generation_config)
            config.presence_penalty = presence_penalty
            kwargs["generation_config"] = config
        return super().generate(*args, **kwargs)

    def _prepare_generation_config(self, *args, **kwargs):
        config, model_kwargs = super()._prepare_generation_config(*args, **kwargs)
        return normalize_presence_penalty(config), model_kwargs

    def _get_logits_processor(self, generation_config, input_ids_seq_length=None, *args, **kwargs):
        # Transformers has no presence penalty; generation_config.json sets one (1.5)
        # as the serving default, so apply it ahead of temperature/top-k/top-p as vLLM does.
        processors = super()._get_logits_processor(generation_config, input_ids_seq_length, *args, **kwargs)
        penalty = generation_config.presence_penalty
        if penalty:
            processors.insert(0, Raon1MiniPresencePenaltyLogitsProcessor(float(penalty), input_ids_seq_length))
        return processors

    def __init__(self, config: Raon1MiniConfig) -> None:
        super().__init__(config)
        self.model = Raon1MiniModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, value: nn.Linear) -> None:
        self.lm_head = value

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Raon1MiniDynamicCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep))
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab,
                **kwargs,
            )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
        )


__all__ = [
    "Raon1MiniDecoderLayer",
    "Raon1MiniDynamicCache",
    "Raon1MiniForCausalLM",
    "Raon1MiniRDA",
    "RaonMHC",
    "Raon1MiniMLA",
    "Raon1MiniMoE",
    "Raon1MiniModel",
    "Raon1MiniPreTrainedModel",
    "torch_recurrent_rda",
]
