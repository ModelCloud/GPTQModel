# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..granite_speech.processing import GraniteSpeechProcessor
from .configuration import GraniteSpeechPlusConfig


class GraniteSpeechPlusProcessor(GraniteSpeechProcessor):
    config_class = GraniteSpeechPlusConfig
