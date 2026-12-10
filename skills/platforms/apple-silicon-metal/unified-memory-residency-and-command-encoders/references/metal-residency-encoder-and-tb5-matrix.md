# Apple Metal Residency, Command-Buffer Limits & `jaccl` TB5 Reference

Distilled from [docs/forensics/mlx-core.md](../../../../../docs/forensics/mlx-core.md), [docs/forensics/mlx-lm.md](../../../../../docs/forensics/mlx-lm.md), and [docs/forensics/litert-lm.md](../../../../../docs/forensics/litert-lm.md).

## 1. Operational Knobs & Limits on macOS / iOS

| Subsystem | Hard Limit / Threshold | Recommended Setting / Guard |
| :--- | :--- | :--- |
| **`iogpu.wired_limit_mb`** | Default ~75% of RAM | Raise via `sudo sysctl iogpu.wired_limit_mb=<85-90% RAM>` on dedicated Mac Studio nodes; sync before resetting `wired_limit` |
| **`MTLResidencySet` count** | `32` sets per `MTLCommandQueue` | Shard dynamic heaps across `<= 32` sets (`<= 4–5%` max working set each); **exclude `mmap` buffers** |
| **Metal Descriptor Table** | `500,000` bindings / `MTLCommandBuffer` | Auto-commit and open a fresh `MTLCommandBuffer` at `450,000` cumulative buffer bindings |
| **Host Wait Primitive** | XNU `semaphore_wait` = `150–400 µs` | `LDAXR` + `WFE` + `CLREX` woken by `__sev()` in `addCompletedHandler` (`2 ms` sleep fallback) |
| **TB5 RDMA (`jaccl`)** | E-core demotion adds `>200 µs` jitter | `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)` + dual-cable UC QP striping |
