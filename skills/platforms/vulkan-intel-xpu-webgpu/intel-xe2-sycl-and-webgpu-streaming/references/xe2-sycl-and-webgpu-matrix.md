# Intel `Xe2` (`SYCL`/`ESIMD`) & Browser `WebGPU` Reference Matrix

Distilled from [docs/forensics/tensorfold.md](../../../../../docs/forensics/tensorfold.md) and [docs/forensics/litert-lm.md](../../../../../docs/forensics/litert-lm.md).

## 1. Intel `Xe` / `Xe2` Hardware & SYCL Tuning Parameters

| Parameter | `Xe-HPG` (`Arc A770`) | `Xe2-HPG / LPG` (`Arc B580`, `Pro B60`, `Lunar Lake`) | Required Kernel Contract |
| :--- | :--- | :--- | :--- |
| **Native EU SIMD Width** | `SIMD8` / `SIMD16` | **`SIMD16`** | Always specify `[[sycl::reqd_sub_group_size(16)]]` on `Xe2` |
| **LSC 2D Block Load** | Optional | Hardware `lsc_load_2d` + VNNI transform | Use 2D block loads for Q/K/V and weight tiles |
| **XMX `DPAS` Precision** | FP32 acc | **27-bit internal mantissa** + subnormal flush | Flush/accumulate into `float` GRF every `256–512` $K$-steps |
| **Long-Context Verify Grid & Merge** | `(rows, heads, slices)` + 16-subgroup merge | **`(rows, heads, slices)` + 16-subgroup merge** | Keeps active KV slice resident across `18 MB` L2 (`+23% @ 32K, +33% @ 131K` in `9952ca533` / `#2595`) + 16-subgroup Split-KV merge (`+39.8%–42.2% @ 121K` in `8a1302e10` / `e8acff2b1`) |

## 2. Browser / Native `WebGPU` Limits & Workarounds

| Browser / Dawn Limit | Typical Default | Required Engine Handling |
| :--- | :--- | :--- |
| `wasm32` Heap Ceiling | `2–4 GiB` | Stream `4 MiB` offset-sorted `Blob.slice` chunks directly to `queue.writeBuffer` (`60bcb0a9`) |
| `maxStorageBufferBindingSize` | `128 MiB – 1 GiB` | Request device maximum in `requestDevice({requiredLimits})` and chunk weights across bindings |
| Nested `setTimeout` Clamp | `>= 4.0 ms` after 5 ticks | Await `GPUBuffer.mapAsync()` directly via `EM_ASYNC_JS` microtasks (`fd03d1c3`) |
