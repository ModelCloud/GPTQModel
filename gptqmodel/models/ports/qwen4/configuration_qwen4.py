# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from transformers import PreTrainedConfig

from gptqmodel_torch.deltanet_config import DeltaNetConfig
from gptqmodel_torch.qwen4_indexer_config import Qwen4IndexerConfig
from gptqmodel_torch.qwen4_ple_config import Qwen4PLEConfig

from ..configuration import ModelingConfig
from ..configuration_group import GroupedConfigMixin
from ..native.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig


class Qwen4TextConfig(GroupedConfigMixin, ModelingConfig):
    PleConfig = Qwen4PLEConfig
    DeltaNetConfig = DeltaNetConfig
    IndexerConfig = Qwen4IndexerConfig
    config_groups = {"ple": PleConfig, "delta_net": DeltaNetConfig, "indexer": IndexerConfig}

    model_type = "qwen4_text"
    engram_bits: int | None = None
    num_experts: int = 0
    ple_layer_ids: tuple[int, ...] | list[int] = ()
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["cache"]
    ignore_keys_at_rope_validation = {"mrope_section", "mrope_interleaved"}

    def __init__(
        self, vocab_size=248320, hidden_size=2048, intermediate_size=12288,
        num_hidden_layers=40, num_attention_heads=16, num_key_value_heads=2, head_dim=256,
        linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=4,
        indexer_n_heads=16, indexer_kv_heads=1, indexer_head_dim=256,
        indexer_budget=2048, indexer_compress_ratio=4, hc_count=4, hc_lowrank=320,
        hidden_act="silu", output_gate_type=None, rms_norm_eps=1e-6, attention_bias=False,
        attention_dropout=0.0, rope_parameters=None, max_position_embeddings=32768,
        full_attention_interval=4, layer_types=None, initializer_range=0.02, use_cache=True,
        tie_word_embeddings=False, pad_token_id=None, bos_token_id=None, eos_token_id=None, **kwargs,
    ):
        self.vocab_size, self.hidden_size, self.intermediate_size = vocab_size, hidden_size, intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads, self.num_key_value_heads = num_attention_heads, num_key_value_heads
        self.head_dim = head_dim
        self.linear_num_key_heads, self.linear_num_value_heads = linear_num_key_heads, linear_num_value_heads
        self.linear_key_head_dim, self.linear_value_head_dim = linear_key_head_dim, linear_value_head_dim
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.indexer_n_heads, self.indexer_kv_heads = indexer_n_heads, indexer_kv_heads
        self.indexer_head_dim = indexer_head_dim
        self.indexer_budget, self.indexer_compress_ratio = indexer_budget, indexer_compress_ratio
        self.hc_count, self.hc_lowrank = hc_count, hc_lowrank
        self.hidden_act, self.output_gate_type = hidden_act, output_gate_type or hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.attention_bias, self.attention_dropout = attention_bias, attention_dropout
        self.max_position_embeddings, self.initializer_range = max_position_embeddings, initializer_range
        self.rope_parameters = dict(rope_parameters or {})
        self.rope_parameters.setdefault("rope_type", "default")
        self.rope_parameters.setdefault("rope_theta", kwargs.pop("rope_theta", 10000.0))
        self.rope_parameters.setdefault("partial_rotary_factor", kwargs.pop("partial_rotary_factor", 0.25))
        self.use_cache = use_cache
        if layer_types is None:
            layer_types = [
                "indexed_attention" if step % full_attention_interval == 0 else "linear_attention"
                for step in range(1, num_hidden_layers + 1)
            ]
        self.layer_types = ["indexed_attention" if kind == "full_attention" else kind for kind in layer_types]
        if len(self.layer_types) != num_hidden_layers or set(self.layer_types) - {"linear_attention", "indexed_attention"}:
            raise ValueError("Qwen4 needs one valid attention type per decoder layer")
        if indexer_kv_heads != 1 or indexer_compress_ratio < 1 or indexer_budget % indexer_compress_ratio:
            raise ValueError("Qwen4 requires one index key head and a whole number of compression groups in its budget")
        if hc_count < 2 or self.output_gate_type not in ("sigmoid", "silu"):
            raise ValueError("Invalid Qwen4 residual stream count or output gate")
        super().__init__(
            tie_word_embeddings=tie_word_embeddings, pad_token_id=pad_token_id,
            bos_token_id=bos_token_id, eos_token_id=eos_token_id, **kwargs,
        )


class Qwen4VisionConfig(Qwen4ExpVisionConfig):
    model_type = "qwen4_vision"

    def __init__(self, out_hidden_size=2048, **kwargs):
        super().__init__(out_hidden_size=out_hidden_size, **kwargs)


class Qwen4Config(ModelingConfig):
    model_type = "qwen4"
    sub_configs = {"text_config": Qwen4TextConfig, "vision_config": Qwen4VisionConfig}
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self, text_config=None, vision_config=None, language_model_only=False,
        image_token_id=248056, video_token_id=248057, vision_start_token_id=248053,
        vision_end_token_id=248054, tie_word_embeddings=False, **kwargs,
    ):
        self.text_config = self._component("text_config", text_config)
        self.vision_config = self._component("vision_config", vision_config)
        self.language_model_only = language_model_only
        self.image_token_id, self.video_token_id = image_token_id, video_token_id
        self.vision_start_token_id, self.vision_end_token_id = vision_start_token_id, vision_end_token_id
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def _component(self, field, value):
        if isinstance(value, PreTrainedConfig):
            return value
        return self.sub_configs[field](**(value or {}))
