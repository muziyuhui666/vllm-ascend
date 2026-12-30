# SPDX-License-Identifier: Apache-2.0
"""A5 MXFP8 per-32-element quantization for QSA."""

from vllm.triton_utils import tl, triton


@triton.jit
def mx8_groups(x, GROUPS: tl.constexpr):
    # Match the original BF16 store before DynamicMxQuant.
    rows = x.to(tl.bfloat16).reshape(GROUPS, 32)
    # Positive BF16 codes are ordered, including nonfinite values.
    peak = tl.max(tl.abs(rows.to(tl.float32)).to(tl.int32, bitcast=True), axis=1)
    exponent = peak >> 23
    scale = tl.maximum(exponent - 8, 0)
    inv = tl.where(scale == 0, 0, (254 - scale) << 23).to(tl.float32, bitcast=True)
    scaled = rows.to(tl.float32) * inv[:, None]
    fp8 = tl.cast(scaled, tl.float8e4nv, fp_downcast_rounding="rtne")
    codes = fp8.to(tl.uint8, bitcast=True)
    if tl.max(exponent, axis=0) == 255:
        codes = tl.where(exponent[:, None] == 255, 0, codes).to(tl.uint8)
        scale = tl.where(exponent == 255, 255, scale)
    return codes, scale.to(tl.uint8)
