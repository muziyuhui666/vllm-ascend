# SPDX-License-Identifier: Apache-2.0
"""Fused load, K dynamic MX quant, V static FP8 quant and scatter for small A5 QSA batches."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.qwen4_exp.qsa_mx8 import mx8_groups


@triton.jit(do_not_specialize=("capacity", "ki", "vi", "kc", "vc", "sc"))
def _qsa_decode_mx_cache_kernel(k, v, v_scale, slots, kout, vout, sout, capacity, ki, vi, kc, vc, sc):
    pid = tl.program_id(0)
    head = pid % 2
    row = pid // 2
    slot = tl.load(slots + row).to(tl.int64)
    valid = (slot >= 0) & (slot < capacity)
    bounded = tl.minimum(tl.maximum(slot, 0), capacity - 1)
    page = bounded // 128
    token = head * 128 + bounded % 128
    offs = tl.arange(0, 256)
    channels = head * 256 + offs
    key = tl.load(k + row * ki + channels)
    value = tl.load(v + row * vi + channels).to(tl.float32)
    reciprocal = tl.load(v_scale + channels).to(tl.float32)
    bits, scales = mx8_groups(key, 8)
    fp8 = tl.cast(value * reciprocal, tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(kout + page * kc + token * 256 + offs, bits.reshape(256), valid)
    tl.store(vout + page * vc + token * 256 + offs, fp8.to(tl.uint8, bitcast=True), valid)
    tl.store(sout + page * sc + token * 8 + tl.arange(0, 8), scales, valid)


def try_store_decode(key, value, v_scale, slots, cache):
    k, v, s = cache[:3]
    rows = key.shape[0]
    if not (
        key.device.type == "npu"
        and key.dtype == value.dtype == torch.bfloat16
        and key.shape == value.shape == (rows, 2, 256)
        and 0 < rows <= 128
        and key.stride()[1:] == value.stride()[1:] == (256, 1)
        and v_scale.dtype == torch.bfloat16
        and v_scale.numel() == 512
        and v_scale.is_contiguous()
        and slots.is_contiguous()
        and slots.dtype in (torch.int32, torch.int64)
        and slots.numel() >= rows
        and k.shape == v.shape == (k.shape[0], 2, 128, 256)
        and k.shape[0] > 0
        and s.shape == (k.shape[0], 2, 128, 8)
        and all(x.element_size() == 1 and x[:1].is_contiguous() for x in (k, v, s))
    ):
        return False
    _qsa_decode_mx_cache_kernel[(rows * 2,)](
        key,
        value,
        v_scale,
        slots,
        k.view(torch.uint8),
        v.view(torch.uint8),
        s.view(torch.uint8),
        k.shape[0] * 128,
        key.stride(0),
        value.stride(0),
        k.stride(0),
        v.stride(0),
        s.stride(0),
    )
    return True
