# Qwen4 A5 MXFP8 QSA cache writes

## Description

The main preparation kernel reuses the C8 RMSNorm, MRoPE and paged slot handling.
It rounds K to BF16 before per-32-element E4M3 quantization. Each group stores
one E8M0 exponent byte. V uses channel-wise reciprocal scales. Gate and Q stay
BF16. The stand-alone decode writer handles projected K and V when the main
preparation kernel has not already written the cache.

## Parameters

|Input|Layout|Type|
|---|---|---|
|Projected K and V|rows × 2 × 256, contiguous head slices|BF16|
|V reciprocal scale|512 contiguous channels|BF16|
|Slots|one physical slot per live row|int32 or int64|
|K and V cache|pages × 2 × 128 × 256|E4M3 bytes|
|K scale cache|pages × 2 × 128 × 8|E8M0 bytes|

## Constraints

For target-model A5 MXFP8 only. Slots outside the cache are masked. Distinct live
rows must have distinct valid destinations. The stand-alone writer accepts up to
128 rows. Unsupported layouts fall through to the original implementation.
Cache page strides are independent. Only the last three dimensions must be dense.
No change to INT8 quantization, PCP or draft state ownership is intended.

## Origin and Differences

The original path writes BF16 intermediates, calls two quantizers and scatters
the outputs. The fused path writes cache bytes and group scales directly.
The kernel launch grid or runtime arguments carry the number of rows. Head size,
quantization format and tile sizes determine compile-time layout. No upstream
kernel override is registered.

## Test Cases

Run on an A5 device from the repository root.

```bash
python -m pytest -q tests/e2e/pull_request/ops/singlecard_ops/triton/test_qwen4_mxfp8.py
```

The cases cover aligned and tail lengths, reversed slots, masked writes, untouched
cache bytes, gate and query output. The reference uses native NPU quantizers
and CPU indexing for the scatter.

## Example

```python
from vllm_ascend.ops.triton.qwen4_exp.qsa_d_mx import try_store_decode

# Call only after layer ownership and decode metadata have been checked.
stored = try_store_decode(key, value, reciprocal_scale, slot_mapping, kv_cache)
```

If the function returns False, run the existing KV cache update.
