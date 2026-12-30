# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..beit.configuration import BeitConfig


class Data2VecVisionConfig(BeitConfig):
    model_type = "data2vec-vision"
    classifier_architecture = "Data2VecVisionForImageClassification"
    feature_architecture = "Data2VecVisionModel"
