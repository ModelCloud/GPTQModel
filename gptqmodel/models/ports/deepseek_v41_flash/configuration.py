# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


from gptqmodel_torch.deepseek_v41.candidate_config import CandidateSelectionConfig
from gptqmodel_torch.deepseek_v41.dspark_config import DSparkConfig
from gptqmodel_torch.deepseek_v41.engram_config import EngramConfig
from gptqmodel_torch.deepseek_v41.schedule import attention_schedule

from ..configuration import ModelingConfig
from ..configuration_group import GroupedConfigMixin


__all__ = ["DeepSeekV41FlashConfig", "DeepSeekV41TextConfig", "DeepSeekV41VisionConfig", "attention_schedule"]


class DeepSeekV41TextConfig(GroupedConfigMixin, ModelingConfig):
    CandidateSelectionConfig = CandidateSelectionConfig
    DSparkConfig = DSparkConfig
    EngramConfig = EngramConfig
    config_groups = {"engram": EngramConfig, "candidate_selection": CandidateSelectionConfig, "dspark": DSparkConfig}
    model_type = "deepseek_v41_text"
    attribute_map = {"num_experts_per_tok": "num_experts_per_tok"}
    max_position_embeddings: int = 1048576
    rope_theta: float = 10000.0
    rope_parameters: dict | None = None
    use_cache: bool = True
    candidate_source_layer_id: int | None = None
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 1
    engram_layer_ids: list[int] | tuple[int, ...] = ()
    engram_num_embeddings: list[int] | tuple[int, ...] = ()
    engram_max_ngram_size: int = 1
    engram_vocab_size: int = 0
    engram_n_heads: int = 0
    engram_head_dim: int = 0
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 0
    num_nextn_predict_layers: int = 0
    dspark_target_layer_ids: list[int] | tuple[int, ...] = ()
    dspark_block_size: int = 0
    dspark_noise_token_id: int = 0
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 0
    dspark_num_experts_per_tok: int = 0



class DeepSeekV41VisionConfig(ModelingConfig):
    model_type = "deepseek_v41_vision"
    rms_norm_eps: float = 1e-6


class DeepSeekV41FlashConfig(ModelingConfig):
    model_type = "deepseek_v41"
    sub_configs = {"text_config": DeepSeekV41TextConfig, "vision_config": DeepSeekV41VisionConfig}
    text_config: DeepSeekV41TextConfig | dict | None = None
    vision_config: DeepSeekV41VisionConfig | dict | None = None
    image_token_id: int | None = None
    tie_word_embeddings: bool = False
    gptqmodel_v41_projections: dict | None = None
    gptqmodel_v41_source_quantization: dict | None = None

    @property
    def checkpoint_quantization(self):
        """Expose an empty mapping for checkpoints without quantization metadata."""
        return getattr(self, "quantization_config", {})

    def __post_init__(self, **kwargs):
        if self.gptqmodel_v41_projections is None:
            self.gptqmodel_v41_projections = {}
        if kwargs.get("quantization_config") is None:
            kwargs.pop("quantization_config", None)
        if isinstance(self.text_config, dict):
            self.text_config = DeepSeekV41TextConfig(**self.text_config)
        if isinstance(self.vision_config, dict):
            self.vision_config = DeepSeekV41VisionConfig(**self.vision_config)
        super().__post_init__(**kwargs)
