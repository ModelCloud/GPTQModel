# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the Metal RTN storage floor (#7891).

The Metal kernel cannot run here, but its generated source is pure Python.
The floor must be applied to the fitted scale before the zero point and the
codes are derived, exactly like ``Quantizer.find_params``.
"""

from gptqmodel.quantization.mlx_rtn import _rtn_source
from gptqmodel.quantization.quantizer import SCALE_STORAGE_FLOOR


def test_rtn_metal_source_floors_scale_before_zero_and_codes():
    source = _rtn_source(
        output_cast="half",
        value_limit=65504.0,
        scale_floor=SCALE_STORAGE_FLOOR,
    )

    floor_literal = f"scale < {SCALE_STORAGE_FLOOR:.9e}f"
    floor = source.index(floor_literal)
    zero = source.index("float zero =")
    code = source.index("float code =")
    assert floor < zero < code
