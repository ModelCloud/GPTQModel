# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.configuration import ViTConfig


class ViltConfig(ViTConfig):
    model_type = "vilt"
    image_size: int = 384
    patch_size: int = 32
    vocab_size: int = 30522
    max_position_embeddings: int = 40
    type_vocab_size: int = 2
    modality_type_vocab_size: int = 2
    num_images: int = -1
