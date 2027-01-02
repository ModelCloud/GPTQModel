# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from .configuration import MT5Config
from .modeling import T5Model


class MT5Model(T5Model):
    config_class = MT5Config
