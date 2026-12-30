# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..depth_anything.processing import DepthAnythingProcessor
from ..segformer.processing import SegformerImageProcessor


class DPTProcessor(DepthAnythingProcessor):
    post_process_semantic_segmentation = staticmethod(SegformerImageProcessor.post_process_semantic_segmentation)
