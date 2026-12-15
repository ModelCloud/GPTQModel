# Vendored from huggingface/transformers v5.26.0 (Apache-2.0) by GPT-QModel.
# Do not edit by hand except to keep it on the 5.26 ABI; see docs/transformers5-model-ports.md.
# Copyright 2021 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Image processor class for CLIP."""

from transformers.image_processing_backends import TorchvisionBackend
from transformers.image_utils import PILImageResampling
from ...runtime import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD
from transformers.processing_utils import ImagesKwargs
from ...runtime import Unpack
from ...runtime import auto_docstring

from gptqmodel_torch.clip_image import center_crop


@auto_docstring
class CLIPImageProcessor(TorchvisionBackend):
    resample = PILImageResampling.BICUBIC
    image_mean = OPENAI_CLIP_MEAN
    image_std = OPENAI_CLIP_STD
    size = {"shortest_edge": 224}
    default_to_square = False
    crop_size = {"height": 224, "width": 224}
    do_resize = True
    do_center_crop = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True

    def center_crop(self, image, size, **kwargs):
        return center_crop(image, size.height, size.width)

    def __init__(self, **kwargs: Unpack[ImagesKwargs]):
        # for backwards compatibility of KOSMOS-2
        if "use_square_size" in kwargs and kwargs["use_square_size"]:
            kwargs["size"] = {"height": self.size["shortest_edge"], "width": self.size["shortest_edge"]}
            kwargs.pop("use_square_size")

        super().__init__(**kwargs)


__all__ = ["CLIPImageProcessor"]
