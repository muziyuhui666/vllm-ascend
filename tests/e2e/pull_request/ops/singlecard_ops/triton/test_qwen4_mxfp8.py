# SPDX-License-Identifier: Apache-2.0
"""Compare A5 fused KV writes with the native torch_npu quantizers."""

import pytest
import torch
import torch_npu

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.qwen4_exp.qsa_c8_main_kv import qsa_c8_main_prepare
from vllm_ascend.ops.triton.qwen4_exp.qsa_d_mx import try_store_decode
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@pytest.mark.parametrize("rows", [3, 7, 96, 257, 896, 4608, 8064])
@pytest.mark.parametrize("paged", [True, False])
def test_main_mxfp8(rows, paged):
    if not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION):
        pytest.skip("Requires A5 FP8 attention")
    init_device_properties_triton()
    torch.manual_seed(223)

    def rand(*shape):
        return torch.randn(*shape, device="npu", dtype=torch.bfloat16)

    projection = rand(rows, 9856)
    args = dict(
        positions=torch.arange(rows, device="npu").repeat(3, 1),
        cos_sin=rand(rows, 64),
        q_weight=rand(256),
        k_weight=rand(256),
        num_live_tokens=rows,
        num_q_heads=16,
        num_kv_heads=2,
        head_size=256,
        main_eps=1e-6,
        rope_dim=64,
    )
    gate = torch.empty_like(projection[:, :4096])
    query, kv, _ = qsa_c8_main_prepare(projection, gate_output=gate, **args)
    slots = torch.arange(rows, device="npu")
    if paged:
        slots = slots.flip(0)
        slots[1] = -1
    scale = rand(512).abs() * 60
    pages = (rows + 127) // 128
    expected = [torch.full((pages, 2, 128, width), 23, device="npu", dtype=torch.uint8) for width in (256, 256, 8)]
    actual = [x.clone() for x in expected]
    key, ks = torch_npu.npu_dynamic_mx_quant(kv[:, 0].contiguous(), dst_type=torch.float8_e4m3fn)
    value = torch_npu.npu_quantize(kv[:, 1].contiguous(), scale, None, torch.float8_e4m3fn, -1, False)
    indices = slots.cpu()
    valid = indices >= 0
    locations = indices[valid]
    for cache, src in zip(expected, (key, value, ks)):
        cpu = cache.cpu()
        cpu[locations // 128, :, locations % 128] = src.view(torch.uint8).cpu().reshape(rows, 2, -1)[valid]
        cache.copy_(cpu)
    out_gate = torch.empty_like(gate)
    out, _, _ = qsa_c8_main_prepare(
        projection,
        gate_output=out_gate,
        mx_store=True,
        main_key_cache=actual[0],
        main_value_cache=actual[1],
        main_key_scale_cache=actual[2],
        main_v_scale=scale,
        main_slot_mapping=slots,
        **args,
    )
    for ref, result in zip([query, gate, *expected], [out, out_gate, *actual]):
        torch.testing.assert_close(result.cpu(), ref.cpu(), rtol=0, atol=0)
    if rows <= 128:
        for cache in actual:
            cache.fill_(23)
        assert try_store_decode(kv[:, 0].view(rows, 2, 256), kv[:, 1].view(rows, 2, 256), scale, slots, actual)
        for ref, result in zip(expected, actual):
            torch.testing.assert_close(result.cpu(), ref.cpu(), rtol=0, atol=0)
