# SPDX-License-Identifier: Apache-2.0
from transformers import PreTrainedConfig

from ..native.deepseek_v32.configuration_deepseek_v32 import DeepseekV32Config
from ..native.hunyuan_vl.configuration_hunyuan_vl import HunYuanVLVisionConfig


class HYV4VLTextConfig(DeepseekV32Config):
    model_type = "hy_v4_vl_text"
    hidden_size: int = 6144
    vocab_size: int = 120832
    intermediate_size: int = 18432
    num_hidden_layers: int = 78
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    q_lora_rank: int = 2048
    qk_nope_head_dim: int = 192
    v_head_dim: int = 256
    index_n_heads: int = 32
    n_group: int = 1
    topk_group: int = 1
    rms_norm_eps: float = 1e-5
    projection_norm_eps: float | None = None
    initializer_range: float = 0.006
    max_position_embeddings: int = 262144
    routed_scaling_factor: float = 2.827
    swiglu_limit: float = 10.0
    hc_mult: int = 4
    hc_magnitude: float = 2.0
    hc_eps: float = 1e-6
    learnable_sink_init: float = 0.0
    first_k_dense_replace: int = 1
    indexer_types: list[str] | None = None
    pad_token_id: int | None = 120002
    bos_token_id: int | None = 120000
    eos_token_id: int | list[int] | None = 120025

    def __post_init__(self, **kwargs):
        if self.projection_norm_eps is None:
            self.projection_norm_eps = self.rms_norm_eps
        if self.indexer_types is None:
            self.indexer_types = ["full" if i == 0 or i % 4 == 1 else "shared" for i in range(self.num_hidden_layers)]
        if len(self.indexer_types) != self.num_hidden_layers or self.indexer_types[0] != "full":
            raise ValueError("indexer_types needs one entry per layer and a full indexer in the first layer")
        if self.layer_types:
            self.layer_types = [
                "indexed_attention" if t == "deepseek_sparse_attention" else t for t in self.layer_types
            ]
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [12, 10, 10]}
        super().__post_init__(**kwargs)


class HYV4VLVisionConfig(HunYuanVLVisionConfig):
    model_type = "hy_v4_vl_vision"
    hidden_size: int = 1536
    intermediate_size: int = 6144
    num_hidden_layers: int = 40
    out_hidden_size: int = 6144

    def __post_init__(self, **kwargs):
        self.max_vit_seq_len = (self.max_image_size // self.patch_size) ** 2
        super().__post_init__(**kwargs)


class HYV4VLConfig(PreTrainedConfig):
    model_type = "hy_v4_vl"
    sub_configs = {"text_config": HYV4VLTextConfig, "vision_config": HYV4VLVisionConfig}
    text_config: dict | HYV4VLTextConfig | None = None
    vision_config: dict | HYV4VLVisionConfig | None = None
    image_token_id: int = 120120
    video_token_id: int = 120124
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        for field, cls in self.sub_configs.items():
            value = getattr(self, field)
            if value is None or isinstance(value, dict):
                setattr(self, field, cls(**(value or {})))
        super().__post_init__(**kwargs)
