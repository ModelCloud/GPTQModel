# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..configuration import ModelingConfig


class DetrConfig(ModelingConfig):
    scale_queries = False
    model_type = "detr"
    supported_backbone = "resnet50"
    attribute_map = {
        "d_model": "hidden_size",
        "encoder_layers": "num_hidden_layers",
        "encoder_attention_heads": "num_attention_heads",
        "encoder_ffn_dim": "intermediate_size",
    }
    hidden_size: int = 256
    num_hidden_layers: int = 6
    num_attention_heads: int = 8
    intermediate_size: int = 2048
    decoder_attention_heads: int = 8
    decoder_ffn_dim: int = 2048
    decoder_layers: int = 6
    num_queries: int = 100
    backbone: str = "resnet50"
    dilation: bool = False
    position_embedding_type: str = "sine"
    activation_function: str = "relu"
    attention_dropout: float = 0.0

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.backbone != self.supported_backbone or self.dilation or self.position_embedding_type != "sine":
            raise ValueError(f"{self.model_type} requires a non-dilated {self.supported_backbone} and sine positions")
        if min(
            self.layers_hidden,
            self.decoder_layers,
            self.num_queries,
            self.attention_heads,
            self.decoder_attention_heads,
            self.hidden_size,
        ) < 1 or any(self.hidden_size % n for n in (4, self.attention_heads, self.decoder_attention_heads)):
            raise ValueError("Invalid DETR dimensions")


class TableTransformerConfig(DetrConfig):
    model_type = "table-transformer"
    supported_backbone = "resnet18"
    backbone: str = "resnet18"
    num_queries: int = 15
