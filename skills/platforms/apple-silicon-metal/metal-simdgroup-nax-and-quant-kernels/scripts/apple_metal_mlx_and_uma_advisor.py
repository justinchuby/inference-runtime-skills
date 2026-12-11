#!/usr/bin/env python3
"""Apple Silicon / Metal / MLX + UMA advisor (Python 3.10+, stdlib only).

Engine/kernel-level planning for runtimes on Apple Silicon. Every MLX routing
rule here replicates source pinned at mlx c22548bf9 / mlx-lm 3c5fda5; every
other constant is either cited in the report
(mlx-metal-moe-and-multimodal-synthesis.md) or exposed as a flag labelled
"assumption" so it can be calibrated on the target machine.

Subcommands
  matmul-moe     MLX quantized-matmul + MoE gather kernel selector (g13..g18),
                 mlx-lm sort-gate mismatch, uzu MoeMega eligibility, and a
                 BypassL1L2 64 B sector check.
  uma-residency  MTLResidencySet shard sizing (<=32 sets, 5 % / 64 MiB),
                 wired-budget fit, idle-refresh advice, out-of-core MoE
                 (pread+F_NOCACHE vs mmap faults) and the UMA CPU-offload law.
  multimodal-ane CoreML/ANE vs Metal GPU encoder crossover with SRAM spill,
                 concurrent-decode overlap, and the fp16 exactness gate.
  tb5-cluster    Thunderbolt 5 RDMA tensor-parallel vs reverse-rank pipeline.

Use --json on any subcommand for machine-readable output; --self-test runs the
closed-form vs brute-force and invariant checks. Invalid input exits with
status 2 and a message naming the bad value and how to fix it.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass

GiB = 1024 ** 3
MiB = 1024 ** 2


class AdvisorError(Exception):
    """Invalid user input; message must say what is wrong and how to fix it."""


# --------------------------------------------------------------------------
# Chip presets. bw/cores/ram from Apple spec sheets where `src == "spec"`;
# GPU/ANE TFLOPS and SLC sizes are approximations (override with flags).
# size letter follows MLX device.cpp: g = base/pro, s = max, d = ultra, p = phone.
# Phone arch_gen values are inferred from MLX's NAX gate (phone needs gen >= 18).
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Chip:
    name: str
    gen: int
    size: str
    bw_gbs: float
    gpu_cores: int
    gpu_tflops: float
    ane_tflops: float
    slc_mb: int
    ram_gb: int
    src: str


def _c(name, gen, size, bw, cores, tf, ane, slc, ram, src="spec"):
    return Chip(name, gen, size, bw, cores, tf, ane, slc, ram, src)


CHIPS: dict[str, Chip] = {c.name: c for c in [
    _c("m1", 13, "g", 68.25, 8, 2.6, 11.0, 8, 16),
    _c("m1pro", 13, "g", 200, 16, 5.2, 11.0, 24, 32),
    _c("m1max", 13, "s", 400, 32, 10.4, 11.0, 48, 64),
    _c("m1ultra", 13, "d", 800, 64, 20.8, 22.0, 96, 128),
    _c("m2", 14, "g", 100, 10, 3.6, 15.8, 8, 16),
    _c("m2pro", 14, "g", 200, 19, 6.8, 15.8, 24, 32),
    _c("m2max", 14, "s", 400, 38, 13.6, 15.8, 48, 96),
    _c("m2ultra", 14, "d", 800, 76, 27.2, 31.6, 96, 192),
    _c("m3", 15, "g", 100, 10, 4.1, 18.0, 8, 16),
    _c("m3pro", 15, "g", 150, 18, 7.4, 18.0, 12, 36),
    _c("m3max", 15, "s", 400, 40, 16.4, 18.0, 48, 128),
    _c("m3ultra", 15, "d", 819, 80, 32.8, 36.0, 96, 512),
    _c("m4", 16, "g", 120, 10, 4.3, 19.0, 8, 16),
    _c("m4pro", 16, "g", 273, 20, 8.6, 19.0, 24, 64),
    _c("m4max", 16, "s", 546, 40, 17.2, 19.0, 48, 128),
    _c("m5", 17, "g", 153, 10, 4.5, 19.0, 8, 32),
    _c("m5pro", 17, "g", 307, 20, 9.0, 19.0, 24, 64, "assumed"),
    _c("m5max", 17, "s", 614, 40, 18.0, 19.0, 48, 128, "assumed"),
    _c("a17pro", 16, "p", 51.2, 6, 2.1, 17.5, 24, 8, "assumed"),
    _c("a18pro", 17, "p", 60.0, 6, 2.2, 17.5, 24, 8, "assumed"),
    _c("a19pro", 18, "p", 76.8, 6, 2.4, 17.5, 24, 12, "assumed"),
]}

# Apple's stated M5-vs-M4 "peak GPU compute for AI" factor; assumption for NAX.
NAX_MATMUL_MULT = 4.0


def get_chip(name: str) -> Chip:
    key = name.lower().replace(" ", "").replace("-", "").replace("_", "")
    if key not in CHIPS:
        raise AdvisorError(
            f"unknown chip preset '{name}'. Valid presets: {', '.join(CHIPS)}. "
            "For an unlisted chip, pick the closest preset and override --bw-gbs.")
    return CHIPS[key]


def nax_available(chip: Chip, os_version: float) -> bool:
    """MLX device.cpp is_nax_available: OS >= 26.2, gen >= 17 (Mac) / 18 (phone)."""
    if os_version < 26.2:
        return False
    return chip.gen >= (18 if chip.size == "p" else 17)


def need_pos(name: str, v: float, allow_zero: bool = False) -> float:
    if v is None or (math.isnan(v)) or v < 0 or (v == 0 and not allow_zero):
        cmp = ">= 0" if allow_zero else "> 0"
        raise AdvisorError(f"--{name.replace('_', '-')} must be {cmp}, got {v}. "
                           "Pass a positive measured or spec value.")
    return v


def need_frac(name: str, v: float) -> float:
    if v is None or math.isnan(v) or not 0.0 <= v <= 1.0:
        raise AdvisorError(f"--{name.replace('_', '-')} must be in [0, 1], got {v}. "
                           "Pass a fraction such as 0.85, not a percentage.")
    return v


# --------------------------------------------------------------------------
# MLX quantized-matmul routing (mlx/backend/metal/quantized.cpp).
# --------------------------------------------------------------------------
def qmv_batch_limit(gen: int, size: str, K: int, N: int) -> int:
    """get_qmv_batch_limit(D=K, O=N): first M that leaves the vector path."""
    small = K <= 2048 and N <= 2048
    mid = K <= 4096 and N <= 4096
    if gen >= 17 and size != "d":
        return 33 if small else 25 if mid else 13
    if gen >= 15 and size != "d":
        return 13 if small else 15 if mid else 13
    if size == "d":
        return 32 if small else 18 if mid else 12
    return 14 if small else 10 if mid else (7 if gen == 13 and size == "s" else 6)


def use_qmv_mma(nax: bool, gen: int, size: str, mode: str, bits: int,
                M: int, N: int, K: int, dtype: str, tf32: bool = False) -> bool:
    affine = mode == "affine"
    ultra = size == "d"
    min_rows = 6
    if affine and not nax:
        min_rows = 4 if (ultra or gen >= 15) else 3
    elif affine and bits == 4:
        min_rows = 4
    if M < min_rows or K % 128 != 0:
        return False
    if affine:
        if nax:
            return (bits >= 3 and bits != 7 and dtype in ("f16", "bf16")
                    and N >= 512 and K >= 1024 and N % 32 == 0)
        if bits < 2 or bits == 7:
            return False
        if ultra and gen >= 15:
            return N >= 4096 and K >= 4096 and N % 16 == 0
        nk_log2 = 20 if gen >= 15 else 21
        return N >= 512 and K >= 512 and N * K >= (1 << nk_log2) and N % 16 == 0
    if nax:
        nvfp4_wide = mode == "nvfp4" and (M < 8 or (M < 12 and M * N < 16384))
        min_size = 2048 if nvfp4_wide else 1024
        return ((tf32 or dtype != "f32") and N >= min_size and K >= min_size
                and N % 32 == 0)
    if ultra:
        return N >= 4096 and K >= 4096 and N % 16 == 0
    return N >= 512 and K >= 512 and N * K >= (1 << 22) and N % 16 == 0


def use_qmm_int_nax(nax: bool, mode: str, bits: int, group: int, dtype: str,
                    M: int, N: int, K: int, cores: int, enabled: bool = True) -> bool:
    if (not enabled or not nax or mode != "affine" or bits not in (4, 6, 8)
            or group < 64 or dtype not in ("f16", "bf16") or K % 64 or N % 64):
        return False
    tiles = (N // 64) * math.ceil(M / 64)
    return M >= 32 and 2 * tiles >= 3 * (cores if cores > 0 else 16)


def use_qmm_nax_splitk(nax: bool, dtype: str, M: int, N: int, K: int, group: int,
                       tf32: bool = False) -> bool:
    if not nax or (dtype == "f32" and not tf32) or N % 64 or K % 64 or K % group:
        return False
    bm = 32 if M <= 32 else 64
    tiles = (N // 64) * math.ceil(M / bm)
    return tiles * 2 <= 256 and K % (2 * max(64, group)) == 0


def qmm_splitk_factor(M: int, N: int, K: int, group: int) -> int:
    tgs = math.ceil(N / 32) * math.ceil(M / 32)
    split = max(1, 512 // tgs)
    k_align = group if group > 32 else 32
    split = min(split, K // k_align)
    while split > 1 and K % (split * k_align):
        split -= 1
    return max(split, 1)


def dispatch_dense(chip: Chip, nax: bool, mode: str, bits: int, group: int,
                   M: int, N: int, K: int, dtype: str, int8_qmm: bool = True) -> dict:
    """dispatch_qmm_t for a non-batched x[M,K] @ W^T[K,N]."""
    vl = qmv_batch_limit(chip.gen, chip.size, K, N)
    out = {"vector_limit": vl}
    if M <= 16 and use_qmv_mma(nax, chip.gen, chip.size, mode, bits, M, N, K, dtype):
        out["kernel"] = "qmv_mma" + ("_nax" if nax else "")
    elif mode == "affine" and use_qmm_int_nax(nax, mode, bits, group, dtype, M, N, K,
                                              chip.gpu_cores, int8_qmm):
        out["kernel"] = "qmm_int_nax"
    elif 8 <= M < vl and M * N >= 16384 and use_qmm_nax_splitk(nax, dtype, M, N, K, group):
        out["kernel"] = "qmm_splitk_nax"
    elif M >= vl:
        if use_qmm_nax_splitk(nax, dtype, M, N, K, group):
            out["kernel"] = "qmm_splitk_nax"
        else:
            sk = qmm_splitk_factor(M, N, K, group)
            out["kernel"] = "qmm_splitk" if sk > 1 else ("qmm_nax" if nax else "qmm")
            out["split_k"] = sk
    else:
        out["kernel"] = "qmv"
    return out


def mlx_lm_sorts(B: int, L: int, k: int) -> bool:
    """mlx-lm layers/moe.py: do_sort = indices.size >= 64."""
    return B * L * k >= 64


def mlx_gather_kernel(B: int, L: int, k: int, E: int) -> str:
    """GatherQMM::eval_gpu as reached from mlx-lm SwitchGLU (x expanded to M=1)."""
    rows = B * L * k
    if mlx_lm_sorts(B, L, k) and rows >= 16 and rows // E >= 4:
        return "gather_qmm_rhs"
    return "gather_qmv"


def sort_mismatch_window(E: int) -> tuple[int, int]:
    """[lo, hi) of B*L*k where mlx-lm pays argsort+unsort but core stays on gather_qmv."""
    lo = 64
    hi = max(64, 4 * E, 16)
    return lo, hi


def expected_distinct_experts(E: int, k: int, tokens: int) -> float:
    """Uniform-routing expectation of distinct experts touched by `tokens` tokens."""
    return E * (1.0 - (1.0 - k / E) ** tokens)


def uzu_moe_route(chip: Chip, nax: bool, batch: int) -> dict:
    """uzu kernel/moe/mod.rs + mega.rs: MoeMega needs Apple9 dynamic caching, batch <= 32."""
    dyn = chip.gen >= 15
    mega = dyn and batch <= 32
    # Narrow 8x16x16 tiles are Apple11 (M6) only; phones assumed one gen later.
    narrow = nax and ((chip.gen >= 18 and chip.size != "p") or chip.gen >= 19)
    matrix = "Mxu8x16x16" if narrow else "Mxu16x16x16" if nax else "SimdMat8x8x8"
    matmul = matrix if (batch > 4 or (nax and batch > 2)) else "Simd"
    return {"moe_mega": mega, "expert_matmul": matmul,
            "reason": ("single-dispatch grid-barrier MoE" if mega else
                       "staged MoE (no Apple9 dynamic caching or batch > 32)")}


def bypass_check(gen: int, contiguous_bytes: int, reused: bool, working_set_mb: float,
                 slc_mb: int) -> dict:
    """uzu common/cache_control.h guidance (64 B sector, measured on M5 Max)."""
    sectors = math.ceil(contiguous_bytes / 64)
    amp = sectors * 64 / contiguous_bytes
    native = gen >= 15
    if contiguous_bytes >= 64 and not reused:
        policy = "BypassL1L2"
        why = "cold stream >= 64 B contiguous: keep L1/L2 for activations"
    elif reused and contiguous_bytes < 64:
        policy = "BypassL1" if native else "Cached"
        why = (f"sub-64 B reused access: BypassL1L2 would amplify ~{max(2.0, amp):.1f}x "
               "(2-4x measured); let L2 coalesce")
    else:
        policy = "Cached"
        why = "reused data: L1/L2 hit is cheaper than SLC latency"
    return {"policy": policy, "native_cachectl": native,
            "lowering": "llvm.agx3.load.with.cachectl" if native else "__builtin_nontemporal_load",
            "sector_amplification": round(amp, 3),
            "still_hits_slc": working_set_mb <= slc_mb, "why": why}


def cmd_matmul_moe(a) -> dict:
    chip = get_chip(a.chip)
    for n in ("M", "N", "K", "bits", "group"):
        need_pos(n, getattr(a, n))
    if a.mode not in ("affine", "nvfp4", "mxfp4", "mxfp8"):
        raise AdvisorError(f"--mode must be affine|nvfp4|mxfp4|mxfp8, got '{a.mode}'.")
    nax = nax_available(chip, a.os)
    dense = dispatch_dense(chip, nax, a.mode, a.bits, a.group, a.M, a.N, a.K, a.dtype,
                           not a.no_int8_qmm)
    w_bytes = a.N * a.K * a.bits / 8 * (1 + 32 / (a.group * a.bits))
    bw = a.bw_gbs or chip.bw_gbs
    tf = chip.gpu_tflops * (NAX_MATMUL_MULT if nax else 1.0)
    t_mem = w_bytes / (bw * 1e9)
    t_cmp = 2 * a.M * a.N * a.K / (tf * 1e12)
    res = {"chip": chip.name, "arch_gen": chip.gen, "size": chip.size, "nax": nax,
           "dense": dense, "roofline": {
               "weight_mb": round(w_bytes / MiB, 2),
               "t_mem_us": round(t_mem * 1e6, 2), "t_compute_us": round(t_cmp * 1e6, 2),
               "bound": "memory" if t_mem >= t_cmp else "compute",
               "M_crossover": math.ceil(w_bytes / (bw * 1e9) * tf * 1e12 / (2 * a.N * a.K))},
           "sdpa_gqa_vector_rows_cap": 8 if chip.gen < 15 else 32,
           "qmv_mma_max_rows": 16}
    if a.experts:
        E, k = a.experts, a.topk
        need_pos("topk", k)
        if k > E:
            raise AdvisorError(f"--topk {k} exceeds --experts {E}; top-k must be <= expert count.")
        rows = a.batch * a.seq * k
        lo, hi = sort_mismatch_window(E)
        tokens = a.batch * a.seq
        distinct = expected_distinct_experts(E, k, tokens)
        res["moe"] = {
            "rows_BLk": rows, "tokens_per_expert": round(rows / E, 3),
            "mlx_lm_sorts": mlx_lm_sorts(a.batch, a.seq, k),
            "mlx_core_kernel": mlx_gather_kernel(a.batch, a.seq, k, E),
            "sort_mismatch_window": [lo, hi],
            "in_mismatch_window": lo <= rows < hi,
            "expected_distinct_experts": round(distinct, 2),
            "expert_bytes_read_mb": round(distinct * w_bytes / MiB, 1),
            "uzu": uzu_moe_route(chip, nax, tokens),
        }
    if a.contiguous_bytes:
        res["cache_policy"] = bypass_check(chip.gen, a.contiguous_bytes, a.reused,
                                           a.working_set_mb, chip.slc_mb)
    return res


# --------------------------------------------------------------------------
# UMA residency / out-of-core.
# --------------------------------------------------------------------------
def default_rec_ws_gb(ram_gb: float) -> float:
    """Assumption: macOS recommendedMaxWorkingSetSize ~ 2/3 RAM <= 36 GB, ~ 3/4 above."""
    return ram_gb * (0.75 if ram_gb > 36 else 2 / 3)


def residency_shards(alloc_sizes: list[int], rec_ws: float, pct: float = 0.05,
                     max_sets: int = 32) -> list[int]:
    """Simulate MLX resident.cpp: first-fit under cap, else emptiest set."""
    cap = max(64 * MiB, pct * rec_ws)
    sets: list[int] = []
    for s in alloc_sizes:
        for i, used in enumerate(sets):
            if used + s <= cap:
                sets[i] += s
                break
        else:
            if len(sets) < max_sets:
                sets.append(s)
            else:
                j = min(range(len(sets)), key=lambda i: sets[i])
                sets[j] += s
    return sets


def shard_count_closed(total: float, rec_ws: float, pct: float = 0.05,
                       max_sets: int = 32) -> int:
    """Lower bound on sets for uniformly small allocations."""
    cap = max(64 * MiB, pct * rec_ws)
    return min(max_sets, max(1, math.ceil(total / cap)))


def pread_gbs(ssd_gbs: float, chunk_kib: float, lat_us: float, qd: int) -> float:
    chunk = chunk_kib * 1024
    per = lat_us * 1e-6 + chunk / (ssd_gbs * 1e9)
    return min(ssd_gbs, qd * chunk / per / 1e9)


def ooc_tok_s(dense_gb: float, expert_gb_tok: float, hit: float, bw_gbs: float,
              miss_gbs: float, overlap: float) -> float:
    t_mem = (dense_gb + expert_gb_tok) / bw_gbs
    t_io = (1 - hit) * expert_gb_tok / miss_gbs if miss_gbs > 0 else 0.0
    hidden = min(t_io, t_mem) * overlap
    return 1.0 / (t_mem + t_io - hidden)


def uma_offload(bytes_gb: float, flops_g: float, f_cpu: float, bw_uma: float,
                bw_cpu: float, gpu_tflops: float, cpu_tflops: float,
                sync_ms: float) -> dict:
    """UMA law: CPU and GPU share one fabric. Time = max(fabric, per-agent limits)."""
    t_gpu_only = max(bytes_gb / bw_uma, flops_g / (gpu_tflops * 1e3))
    if f_cpu <= 0:
        return {"t_gpu_only_ms": t_gpu_only * 1e3, "t_hybrid_ms": t_gpu_only * 1e3,
                "speedup": 1.0}
    t_fabric = bytes_gb / bw_uma
    t_cpu = max(f_cpu * bytes_gb / bw_cpu, f_cpu * flops_g / (cpu_tflops * 1e3))
    t_gpu = max((1 - f_cpu) * bytes_gb / bw_uma, (1 - f_cpu) * flops_g / (gpu_tflops * 1e3))
    t_h = max(t_fabric, t_cpu, t_gpu) + sync_ms / 1e3
    return {"t_gpu_only_ms": t_gpu_only * 1e3, "t_hybrid_ms": t_h * 1e3,
            "speedup": t_gpu_only / t_h}


def cmd_uma(a) -> dict:
    chip = get_chip(a.chip)
    ram = need_pos("ram_gb", a.ram_gb or chip.ram_gb)
    bw = need_pos("bw_gbs", a.bw_gbs or chip.bw_gbs)
    need_pos("model_gb", a.model_gb)
    need_pos("kv_gb", a.kv_gb, allow_zero=True)
    need_frac("hit_rate", a.hit_rate)
    need_frac("overlap", a.overlap)
    need_frac("cpu_frac", a.cpu_frac)
    rec = (a.rec_ws_gb or default_rec_ws_gb(ram)) * GiB
    wired = (a.wired_limit_mb * MiB) if a.wired_limit_mb else rec
    resident = (a.model_gb + a.kv_gb) * GiB
    n_alloc = max(1, a.allocations)
    sets = residency_shards([int(resident / n_alloc)] * n_alloc, rec)
    out = {"chip": chip.name, "ram_gb": ram,
           "rec_working_set_gb": round(rec / GiB, 2),
           "wired_budget_gb": round(wired / GiB, 2),
           "resident_gb": round(resident / GiB, 2),
           "fits_wired": resident <= wired,
           "residency": {"per_set_cap_mb": round(max(64 * MiB, 0.05 * rec) / MiB, 1),
                         "sets_used": len(sets),
                         "max_set_gb": round(max(sets) / GiB, 2),
                         "overflowed_cap": max(sets) > max(64 * MiB, 0.05 * rec)}}
    if not out["fits_wired"]:
        need = math.ceil(resident / MiB * 1.05)
        out["fix"] = (f"resident {resident / GiB:.1f} GB exceeds wired budget "
                      f"{wired / GiB:.1f} GB: raise iogpu.wired_limit_mb to >= {need} "
                      "(and mx.set_wired_limit), shrink KV, or move experts out of core")
    if a.idle_ms and not a.refresh_ms:
        out["refresh"] = ("idle gaps without a residency refresh: macOS may drop residency "
                          "after GPU idle (MLX resident.cpp:52). Enable a periodic refresh "
                          "worker below your measured drop threshold (Magnitude d21dd16: 100 ms "
                          "MTLResidencySet worker; llama.cpp: 5 ms tick for 3 min + dummy blit; "
                          "TensorFold: default-on idle keepalive, 15x post-idle TTFT; MLX: "
                          "residency refresh interval); cost is one requestResidency per set per tick.")
    if a.expert_gb_tok:
        miss_pread = pread_gbs(a.ssd_gbs, a.chunk_kib, a.ssd_lat_us, a.qd)
        miss_mmap = pread_gbs(a.ssd_gbs, a.page_kib, a.fault_us, a.mmap_qd)
        dense = a.dense_gb_tok if a.dense_gb_tok else 0.0
        out["out_of_core"] = {
            "pread_nocache_gbs": round(miss_pread, 2), "mmap_fault_gbs": round(miss_mmap, 2),
            "tok_s_in_memory": round(1 / ((dense + a.expert_gb_tok) / bw), 2),
            "tok_s_pread": round(ooc_tok_s(dense, a.expert_gb_tok, a.hit_rate, bw,
                                           miss_pread, a.overlap), 2),
            "tok_s_mmap": round(ooc_tok_s(dense, a.expert_gb_tok, a.hit_rate, bw,
                                          miss_mmap, 0.0), 2),
            "hit_rate_for_90pct": round(hit_for_fraction(dense, a.expert_gb_tok, bw,
                                                         miss_pread, a.overlap, 0.9), 4)}
    off = uma_offload(a.decode_gb, a.decode_gflop, a.cpu_frac, bw, a.cpu_bw_gbs,
                      chip.gpu_tflops, a.cpu_tflops, a.sync_ms)
    out["cpu_offload"] = {k: round(v, 4) for k, v in off.items()}
    return out


def hit_for_fraction(dense: float, e_tok: float, bw: float, miss: float,
                     overlap: float, frac: float) -> float:
    """Smallest arena hit rate giving `frac` of in-memory tok/s (bisection)."""
    target = frac / ((dense + e_tok) / bw)
    if ooc_tok_s(dense, e_tok, 0.0, bw, miss, overlap) >= target:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if ooc_tok_s(dense, e_tok, mid, bw, miss, overlap) >= target:
            hi = mid
        else:
            lo = mid
    return hi


# --------------------------------------------------------------------------
# Multimodal: ANE vs GPU encoder.
# --------------------------------------------------------------------------
def encoder_ws_mb(L: int, d: int, heads: int, bytes_per: int = 2) -> float:
    """Unfused attention working set: activations + L x L scores per head."""
    return (L * d * bytes_per * 4 + heads * L * L * bytes_per) / MiB


def t_gpu_encoder_ms(flops_g: float, ws_mb: float, act_mb: float, tflops: float,
                     eff: float, bw: float) -> float:
    del ws_mb  # flash-style GPU attention streams scores; only activations hit DRAM
    return max(flops_g / (tflops * eff * 1e3), act_mb * MiB / (bw * 1e9)) * 1e3


def t_ane_encoder_ms(flops_g: float, ws_mb: float, act_mb: float, ane_tflops: float,
                     eff: float, sram_mb: float, ane_bw: float, handoff_ms: float,
                     layers: int = 1) -> float:
    spill = layers * max(0.0, ws_mb - sram_mb) * 2  # every layer writes + reads back
    return (max(flops_g / (ane_tflops * eff * 1e3), act_mb * MiB / (ane_bw * 1e9))
            + spill * MiB / (ane_bw * 1e9)) * 1e3 + handoff_ms


def encoder_flops_g(L: int, d: int, layers: int) -> float:
    return layers * (24 * L * d * d + 4 * L * L * d) / 1e9


def spill_point_L(d: int, heads: int, sram_mb: float) -> float:
    """Closed form: L where the unfused per-layer working set equals ANE SRAM."""
    a_, b_, c_ = heads * 2, d * 2 * 4, -sram_mb * MiB
    return (-b_ + math.sqrt(b_ * b_ - 4 * a_ * c_)) / (2 * a_)


def ane_win_ranges(d, heads, layers, chip, a, lo=16, hi=1 << 16) -> list[list[int]]:
    """[start, end) ranges of L where ANE beats GPU. Not monotone: the handoff
    loses at small L, SRAM spill loses at large L, so scan instead of bisecting."""
    ranges, start = [], None
    for L in range(lo, hi + 1):
        win = _ane_minus_gpu(L, d, heads, layers, chip, a) < 0
        if win and start is None:
            start = L
        elif not win and start is not None:
            ranges.append([start, L])
            start = None
    if start is not None:
        ranges.append([start, hi + 1])
    return ranges


def _ane_minus_gpu(L, d, heads, layers, chip, a) -> float:
    f = encoder_flops_g(L, d, layers)
    ws = encoder_ws_mb(L, d, heads)
    act = layers * L * d * 2 * 4 / MiB
    tg = t_gpu_encoder_ms(f, ws, act, chip.gpu_tflops, a.gpu_eff, a.bw_gbs or chip.bw_gbs)
    ta = t_ane_encoder_ms(f, ws, act, a.ane_tflops or chip.ane_tflops, a.ane_eff,
                          a.ane_sram_mb, a.ane_bw_gbs or min(0.5 * chip.bw_gbs, 120.0),
                          a.handoff_ms, layers)
    return ta - tg


def cmd_multimodal(a) -> dict:
    chip = get_chip(a.chip)
    for n in ("tokens", "dim", "heads", "layers"):
        need_pos(n, getattr(a, n))
    need_frac("gpu_eff", a.gpu_eff)
    need_frac("ane_eff", a.ane_eff)
    bw = a.bw_gbs or chip.bw_gbs
    ane_bw = a.ane_bw_gbs or min(0.5 * chip.bw_gbs, 120.0)
    L = a.tokens
    f = encoder_flops_g(L, a.dim, a.layers)
    ws = encoder_ws_mb(L, a.dim, a.heads)
    act = a.layers * L * a.dim * 2 * 4 / MiB
    tg = t_gpu_encoder_ms(f, ws, act, chip.gpu_tflops, a.gpu_eff, bw)
    ta = t_ane_encoder_ms(f, ws, act, a.ane_tflops or chip.ane_tflops, a.ane_eff,
                          a.ane_sram_mb, ane_bw, a.handoff_ms, a.layers)
    # Overlap: an ANE encoder running beside GPU decode of other streams only
    # costs decode the DRAM traffic it adds to the shared fabric.
    ane_bytes = (act + a.layers * max(0.0, ws - a.ane_sram_mb) * 2) * MiB
    decode_slow = min(1.0, ane_bytes / (ta / 1e3) / 1e9 / bw)
    lost_overlap = a.decode_tok_s * (ta / 1e3) * decode_slow
    lost_serial = a.decode_tok_s * (tg / 1e3)
    out = {"chip": chip.name, "L": L, "encoder_gflop": round(f, 2),
           "unfused_ws_mb_per_layer": round(ws, 1),
           "spill_point_L": round(spill_point_L(a.dim, a.heads, a.ane_sram_mb)),
           "t_gpu_ms": round(tg, 3), "t_ane_ms": round(ta, 3),
           "ane_win_ranges_L": ane_win_ranges(a.dim, a.heads, a.layers, chip, a),
           "overlap": {"decode_slowdown_frac": round(decode_slow, 4),
                       "decode_tokens_lost_ane_overlap": round(lost_overlap, 2),
                       "decode_tokens_lost_gpu_serial": round(lost_serial, 2)},
           "route_ttft": "ane" if ta < tg else "gpu",
           "route_throughput": "ane" if lost_overlap < lost_serial else "gpu",
           "ane_fp16_copy_gb": round(a.ane_weight_gb, 2)}
    gates = []
    uses_ane = "ane" in (out["route_ttft"], out["route_throughput"])
    if uses_ane and not a.fp16_ok:
        gates.append("ANE computes fp16: outputs are not bit-equal to a bf16 GPU path "
                     "(TensorFold column-split ANE is default-off for this reason). Ship "
                     "ANE only behind a quality gate or pass --fp16-ok.")
    if a.ane_weight_gb and a.ram_gb and a.ane_weight_gb + a.model_gb > 0.7 * a.ram_gb:
        gates.append(f"ANE program weights ({a.ane_weight_gb:.1f} GB) sit outside Metal "
                     f"residency; with the {a.model_gb:.1f} GB model they exceed 70% of "
                     f"{a.ram_gb:.0f} GB RAM and can swap (TensorFold #643). Use the GPU.")
        out["route_ttft"] = out["route_throughput"] = "gpu"
    out["gates"] = gates
    return out


# --------------------------------------------------------------------------
# Thunderbolt 5 cluster: TP vs reverse-rank PP.
# --------------------------------------------------------------------------
def ring_allreduce_s(n_nodes: int, msg_bytes: float, alpha_s: float, beta_bps: float) -> float:
    if n_nodes <= 1:
        return 0.0
    return 2 * (n_nodes - 1) * (alpha_s + msg_bytes / n_nodes / beta_bps)


def ring_allreduce_sim(n_nodes: int, msg_bytes: float, alpha_s: float, beta_bps: float) -> float:
    """Step-by-step ring: reduce-scatter then all-gather, one chunk per step."""
    t = 0.0
    chunk = msg_bytes / n_nodes
    for _phase in range(2):
        for _step in range(n_nodes - 1):
            t += alpha_s + chunk / beta_bps
    return t if n_nodes > 1 else 0.0


def pp_makespan_s(n: int, micro: int, t_stage: float, hop: float) -> float:
    """Links overlap with compute, so only the first micro-batch pays every hop."""
    return (micro + n - 1) * t_stage + (n - 1) * hop if n > 0 else 0.0


def pp_makespan_sim(n: int, micro: int, t_stage: float, hop: float) -> float:
    finish = [[0.0] * n for _ in range(micro)]
    for m in range(micro):
        for s in range(n):
            ready = finish[m][s - 1] + hop if s else 0.0
            free = finish[m - 1][s] if m else 0.0
            finish[m][s] = max(ready, free) + t_stage
    return finish[-1][-1]


def cmd_tb5(a) -> dict:
    chip = get_chip(a.chip)
    n = int(need_pos("nodes", a.nodes))
    need_pos("model_gb", a.model_gb)
    need_pos("layers", a.layers)
    need_pos("hidden", a.hidden)
    need_pos("streams", a.streams)
    need_frac("prefill_eff", a.prefill_eff)
    if a.active_gb < 0 or a.active_gb > a.model_gb:
        raise AdvisorError(f"--active-gb {a.active_gb} must be in [0, --model-gb {a.model_gb}]: "
                           "pass the weights one decode step reads (dense + top-k experts), "
                           "or 0 to use --model-gb.")
    bw = a.bw_gbs or chip.bw_gbs
    ram = a.ram_gb or chip.ram_gb
    alpha = a.alpha_us * 1e-6
    beta = a.link_gbs * 1e9
    S = a.streams
    ar_calls = a.layers * a.allreduces_per_layer
    # Decode is weight-read bound; a batch of S streams reads the weights once per step.
    t_single = (a.active_gb or a.model_gb) * GiB / (bw * 1e9)
    msg = S * a.hidden * a.dtype_bytes
    ar = ring_allreduce_s(n, msg, alpha, beta)
    t_tp = t_single / n + ar_calls * ar
    hop = alpha + msg / beta
    # PP round: every micro-batch visits all n stages, plus the wrap back to the
    # embedding rank (mlx-lm reverse-rank puts the last layers on rank 0).
    t_pp_round = t_single + n * hop
    denom = 2 * ar_calls * (n - 1) - n
    alpha_star = ((t_single * (1 - 1 / n) + n * msg / beta
                   - 2 * ar_calls * (n - 1) * msg / (n * beta)) / denom
                  if n > 1 and denom > 0 else float("inf"))
    fits_one = a.model_gb <= 0.75 * ram
    fits = a.model_gb / n <= 0.75 * ram
    out = {"chip": chip.name, "nodes": n, "streams": S,
           "fits_per_node": fits, "fits_single_node": fits_one,
           "decode": {"t_single_node_ms": round(t_single * 1e3, 3),
                      "allreduce_us": round(ar * 1e6, 2),
                      "tp_step_ms": round(t_tp * 1e3, 3),
                      "pp_step_ms": round(t_pp_round * 1e3, 3),
                      "tp_tok_s_aggregate": round(S / t_tp, 2),
                      "pp_tok_s_aggregate": round(S / t_pp_round, 2),
                      "tp_speedup_vs_1": round(t_single / t_tp, 3),
                      "alpha_breakeven_us": round(alpha_star * 1e6, 2) if alpha_star > 0 else 0.0,
                      "winner": "TP" if t_tp < t_pp_round else "PP"}}
    if a.prefill_tokens:
        T = a.prefill_tokens
        c = max(1, min(a.prefill_chunks, T))
        flop = need_pos("gflop_per_token", a.gflop_per_token) * 1e9 * T
        t_pf = max(flop / (chip.gpu_tflops * 1e12 * a.prefill_eff), t_single)
        t_tp_pf = t_pf / n + ar_calls * ring_allreduce_s(n, T * a.hidden * a.dtype_bytes,
                                                         alpha, beta)
        chunk_hop = alpha + (T / c) * a.hidden * a.dtype_bytes / beta
        t_pp_pf = pp_makespan_s(n, c, t_pf / (n * c), chunk_hop)
        out["prefill"] = {"tokens": T, "chunks": c,
                          "t_single_ms": round(t_pf * 1e3, 2),
                          "tp_ms": round(t_tp_pf * 1e3, 2), "pp_ms": round(t_pp_pf * 1e3, 2),
                          "tp_link_bound": t_tp_pf - t_pf / n > t_pf / n,
                          "winner": "TP" if t_tp_pf < t_pp_pf else "PP"}
    out["verdict"] = (f"decode {out['decode']['winner']}"
                      + (f", prefill {out['prefill']['winner']}" if "prefill" in out else "")
                      + ("" if fits_one else "; PP decode adds capacity, never speed, over one node"))
    if not fits:
        out["fix"] = (f"{a.model_gb / n:.0f} GB per node exceeds 75% of {ram:.0f} GB RAM: "
                      f"use >= {math.ceil(a.model_gb / (0.75 * ram))} nodes or a smaller quant.")
    return out


# --------------------------------------------------------------------------
# Self-test.
# --------------------------------------------------------------------------
def self_test() -> int:
    checks: list[tuple[str, bool]] = []

    def ck(name, cond):
        checks.append((name, bool(cond)))

    # MLX batch-limit table (quantized.cpp:89-135).
    ck("vl g17 small=33", qmv_batch_limit(17, "g", 2048, 2048) == 33)
    ck("vl g17 mid=25", qmv_batch_limit(17, "s", 4096, 4096) == 25)
    ck("vl g15 mid=15", qmv_batch_limit(15, "g", 4096, 2048) == 15)
    ck("vl g13 max large=7", qmv_batch_limit(13, "s", 8192, 8192) == 7)
    ck("vl g14 max large=6", qmv_batch_limit(14, "s", 8192, 8192) == 6)
    ck("vl ultra g17 small=32", qmv_batch_limit(17, "d", 1024, 1024) == 32)
    # qmv_mma never exceeds 16 rows on any generation (dispatch_qmm_t M <= 16).
    bad = 0
    for gen in (13, 14, 15, 16, 17):
        for size in ("g", "s", "d"):
            chip = Chip("t", gen, size, 400, 38, 10, 10, 48, 64, "t")
            for M in (17, 24, 32):
                k = dispatch_dense(chip, gen >= 17, "affine", 4, 64, M, 8192, 8192, "bf16")
                bad += k["kernel"].startswith("qmv_mma")
    ck("qmv_mma never for M>16", bad == 0)
    ck("qmv_mma min rows g13=3", use_qmv_mma(False, 13, "g", "affine", 4, 3, 4096, 4096, "f16"))
    ck("qmv_mma g13 M=2 no", not use_qmv_mma(False, 13, "g", "affine", 4, 2, 4096, 4096, "f16"))
    ck("qmv_mma g15 min rows 4", not use_qmv_mma(False, 15, "g", "affine", 4, 3, 4096, 4096, "f16"))
    ck("qmv_mma K%128 gate", not use_qmv_mma(False, 15, "g", "affine", 4, 8, 4096, 4160, "f16"))
    ck("int8 nax needs M>=32", not use_qmm_int_nax(True, "affine", 4, 64, "bf16", 31, 8192, 8192, 40))
    ck("int8 nax tiles gate", use_qmm_int_nax(True, "affine", 4, 64, "bf16", 64, 4096, 4096, 40))
    ck("int8 nax group>=64", not use_qmm_int_nax(True, "affine", 4, 32, "bf16", 64, 4096, 4096, 40))
    ck("int8 nax off w/o NAX", not use_qmm_int_nax(False, "affine", 4, 64, "bf16", 64, 4096, 4096, 40))
    m5 = get_chip("m5max")
    ck("m5 int8 route", dispatch_dense(m5, True, "affine", 4, 64, 256, 8192, 8192, "bf16")["kernel"]
       == "qmm_int_nax")
    ck("nax gate OS", not nax_available(m5, 26.1) and nax_available(m5, 26.2))
    ck("nax gate phone", not nax_available(get_chip("a18pro"), 26.2)
       and nax_available(get_chip("a19pro"), 26.2))
    # splitk factor: brute-force the documented rule.
    for M, N, K, g in ((64, 4096, 4096, 64), (40, 512, 2048, 32), (128, 14336, 4096, 128)):
        tgs = math.ceil(N / 32) * math.ceil(M / 32)
        cands = [s for s in range(1, max(1, 512 // tgs) + 1)
                 if s <= K // max(32, g) and K % (s * max(32, g)) == 0]
        ck(f"splitk {M}x{N}x{K}", qmm_splitk_factor(M, N, K, g) == max(cands or [1]))
    # Sort-gate mismatch: brute force over B*L*k.
    for E in (8, 64, 128, 256):
        lo, hi = sort_mismatch_window(E)
        brute = [r for r in range(1, 4 * E + 200)
                 if mlx_lm_sorts(r, 1, 1) and mlx_gather_kernel(r, 1, 1, E) == "gather_qmv"]
        exp = list(range(lo, hi))
        ck(f"mismatch window E={E}", brute == exp)
    ck("distinct experts k=E", abs(expected_distinct_experts(64, 64, 3) - 64) < 1e-9)
    rnd = random.Random(7)
    E, k, T = 64, 4, 8
    trials = 4000
    acc = 0
    for _ in range(trials):
        s = set()
        for _t in range(T):
            s.update(rnd.sample(range(E), k))
        acc += len(s)
    ck("distinct experts MC", abs(acc / trials - expected_distinct_experts(E, k, T)) < 0.4)
    ck("uzu mega needs Apple9", not uzu_moe_route(get_chip("m2max"), False, 8)["moe_mega"]
       and uzu_moe_route(get_chip("m3max"), False, 8)["moe_mega"])
    ck("uzu mega batch<=32", not uzu_moe_route(get_chip("m4max"), False, 33)["moe_mega"])
    bc = bypass_check(17, 16, True, 4, 48)
    ck("bypass small reused != L1L2", bc["policy"] != "BypassL1L2")
    ck("bypass stream", bypass_check(15, 256, False, 4096, 48)["policy"] == "BypassL1L2")
    ck("bypass fallback g13", bypass_check(13, 256, False, 1, 8)["lowering"].startswith("__builtin"))
    # Residency: closed form vs simulation for uniform small allocations.
    rec = 48 * GiB
    for total_gb, n in ((10, 400), (40, 1000), (100, 3000)):
        sz = int(total_gb * GiB / n)
        sim = len(residency_shards([sz] * n, rec))
        cf = shard_count_closed(total_gb * GiB, rec)
        ck(f"shards {total_gb}GB sim~closed", cf <= sim <= cf + 1)
    ck("shards never > 32", len(residency_shards([200 * MiB] * 500, 16 * GiB)) == 32)
    ck("64 MiB floor", max(64 * MiB, 0.05 * 1 * GiB) == 64 * MiB)
    # Out-of-core monotonicity and bisection.
    ok = all(ooc_tok_s(10, 2, h / 10, 250, 5, 0.5) <= ooc_tok_s(10, 2, (h + 1) / 10, 250, 5, 0.5)
             for h in range(10))
    ck("ooc monotone in hit", ok)
    ck("ooc hit=1 == in-memory", abs(ooc_tok_s(10, 2, 1.0, 250, 5, 0) - 250 / 12) < 1e-9)
    h = hit_for_fraction(10, 2, 250, 5, 0.0, 0.9)
    ck("hit bisection", abs(ooc_tok_s(10, 2, h, 250, 5, 0.0) - 0.9 * 250 / 12) < 1e-6)
    ck("strata ceiling 11.7GB@252", abs(252 / 11.7 - 21.54) < 0.01)
    ck("pread > mmap faults", pread_gbs(6, 1024, 80, 8) > pread_gbs(6, 16, 60, 1))
    # UMA law: memory-bound decode never gains from CPU offload.
    worst = max(uma_offload(10, 0.02, f / 20, 400, 120, 16, 1.5, 0.0)["speedup"] for f in range(21))
    ck("UMA offload <=1x when memory-bound", worst <= 1.0 + 1e-12)
    cb = uma_offload(0.5, 40000, 0.1, 400, 120, 16, 4.0, 0.0)["speedup"]
    ck("UMA offload >1x when compute-bound", cb > 1.0)
    # Multimodal: crossover is consistent with direct evaluation.
    ns = argparse.Namespace(gpu_eff=0.5, ane_eff=0.5, bw_gbs=None, ane_tflops=None,
                            ane_sram_mb=32.0, ane_bw_gbs=None, handoff_ms=0.5)
    chip = get_chip("m4max")
    rng = ane_win_ranges(1024, 16, 24, chip, ns, hi=1 << 14)
    ck("ANE wins somewhere mid-L", len(rng) >= 1)
    flips = all(_ane_minus_gpu(s - 1, 1024, 16, 24, chip, ns) >= 0 and
                _ane_minus_gpu(s, 1024, 16, 24, chip, ns) < 0 and
                _ane_minus_gpu(e - 1, 1024, 16, 24, chip, ns) < 0 and
                _ane_minus_gpu(e, 1024, 16, 24, chip, ns) >= 0 for s, e in rng if s > 16)
    ck("ANE range boundaries flip sign", flips)
    Ls = spill_point_L(1024, 16, 32.0)
    ck("spill closed form", abs(encoder_ws_mb(Ls, 1024, 16) - 32.0) < 1e-6)
    ck("ANE upper crossover beyond spill point", all(e >= Ls for _, e in rng))
    ck("ANE loses at long L", _ane_minus_gpu(16384, 1024, 16, 24, chip, ns) > 0)
    ck("spill grows quadratically", encoder_ws_mb(4096, 1024, 16) > 3.5 * encoder_ws_mb(2048, 1024, 16))
    # TB5: closed forms vs simulation.
    for n in (2, 3, 4, 8):
        a1 = ring_allreduce_s(n, 1 << 20, 9e-6, 7e9)
        a2 = ring_allreduce_sim(n, 1 << 20, 9e-6, 7e9)
        ck(f"ring n={n}", abs(a1 - a2) < 1e-12)
        for m in (1, 3, 9):
            p1 = pp_makespan_s(n, m, 2e-3, 5e-5)
            p2 = pp_makespan_sim(n, m, 2e-3, 5e-5)
            ck(f"pp n={n} m={m}", abs(p1 - p2) < 1e-12)
    ck("ring n=1 free", ring_allreduce_s(1, 1e6, 1e-5, 1e9) == 0)
    # Decode TP/PP break-even alpha: TP step == PP round exactly there.
    ns_t = build_parser().parse_args(["tb5-cluster", "--chip", "m3ultra", "--nodes", "3",
                                      "--model-gb", "300"])
    d = cmd_tb5(ns_t)["decode"]
    ns_t.alpha_us = d["alpha_breakeven_us"]
    d2 = cmd_tb5(ns_t)["decode"]
    ck("tb5 alpha breakeven", abs(d2["tp_step_ms"] - d2["pp_step_ms"]) < 1e-2)
    # MoE: decode reads only active weights, so the TP alpha budget shrinks with them.
    ns_m = build_parser().parse_args(["tb5-cluster", "--chip", "m3ultra", "--nodes", "3",
                                      "--model-gb", "300", "--active-gb", "20"])
    dm = cmd_tb5(ns_m)["decode"]
    ck("tb5 MoE active-gb shrinks alpha budget",
       dm["t_single_node_ms"] < d["t_single_node_ms"]
       and dm["alpha_breakeven_us"] < d["alpha_breakeven_us"])

    def pf(link):
        return cmd_tb5(build_parser().parse_args(
            ["tb5-cluster", "--chip", "m3ultra", "--nodes", "4", "--model-gb", "300",
             "--prefill-tokens", "8192", "--gflop-per-token", "74", "--alpha-us", "0",
             "--link-gbs", str(link)]))["prefill"]
    fast, slow = pf(1e6), pf(0.5)
    ck("prefill: ideal link -> TP (PP keeps (n-1)/c bubble)", fast["winner"] == "TP"
       and abs(fast["pp_ms"] / fast["tp_ms"] - (8 + 3) / 8) < 1e-3)
    ck("prefill: slow link -> PP", slow["winner"] == "PP" and slow["tp_link_bound"])
    # Error paths.
    for fn, args in ((get_chip, ("m9",)), (need_frac, ("hit_rate", 1.5)),
                     (need_pos, ("nodes", 0))):
        try:
            fn(*args)
            ck(f"error {fn.__name__}", False)
        except AdvisorError as e:
            ck(f"error {fn.__name__} actionable", len(str(e)) > 30)
    # End-to-end CLI smoke (JSON parses).
    for argv in (["matmul-moe", "--chip", "m5max", "--M", "1", "--experts", "128",
                  "--topk", "8", "--batch", "16", "--contiguous-bytes", "512"],
                 ["uma-residency", "--chip", "m4pro", "--model-gb", "11.5",
                  "--expert-gb-tok", "1.6", "--dense-gb-tok", "10.1", "--hit-rate", "0.6"],
                 ["multimodal-ane", "--chip", "m4max", "--tokens", "1024"],
                 ["tb5-cluster", "--chip", "m3ultra", "--nodes", "4", "--model-gb", "400",
                  "--prefill-tokens", "4096", "--gflop-per-token", "74"]):
        try:
            res = run(build_parser().parse_args(argv + ["--json"]), emit=False)
            ck(f"cli {argv[0]}", isinstance(json.loads(json.dumps(res)), dict))
        except Exception as e:  # noqa: BLE001
            print(f"  cli {argv[0]} raised {e!r}", file=sys.stderr)
            ck(f"cli {argv[0]}", False)

    failed = [n for n, ok in checks if not ok]
    for n, ok in checks:
        if not ok:
            print(f"FAIL {n}")
    print(f"self-test: {len(checks) - len(failed)}/{len(checks)} passed")
    return 1 if failed else 0


# --------------------------------------------------------------------------
# CLI.
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--self-test", action="store_true", help="run built-in checks")
    sub = p.add_subparsers(dest="cmd")

    def common(sp):
        sp.add_argument("--chip", default="m4max", help=f"one of {', '.join(CHIPS)}")
        sp.add_argument("--bw-gbs", type=float, default=None, help="override DRAM GB/s")
        sp.add_argument("--json", action="store_true")

    m = sub.add_parser("matmul-moe", help="MLX qmm/MoE kernel selector")
    common(m)
    m.add_argument("--os", type=float, default=26.2, help="macOS/iOS version (NAX needs 26.2)")
    m.add_argument("--M", type=int, default=1, help="rows (B*L) for dense matmul")
    m.add_argument("--N", type=int, default=4096)
    m.add_argument("--K", type=int, default=4096)
    m.add_argument("--bits", type=int, default=4)
    m.add_argument("--group", type=int, default=64)
    m.add_argument("--mode", default="affine")
    m.add_argument("--dtype", default="bf16", choices=["f16", "bf16", "f32"])
    m.add_argument("--no-int8-qmm", action="store_true", help="disable public MPP INT8 qmm_int_nax")
    m.add_argument("--experts", type=int, default=0)
    m.add_argument("--topk", type=int, default=8)
    m.add_argument("--batch", type=int, default=1)
    m.add_argument("--seq", type=int, default=1)
    m.add_argument("--contiguous-bytes", type=int, default=0,
                   help="bytes read contiguously per stream/row (cache-policy check)")
    m.add_argument("--reused", action="store_true", help="data re-read within the dispatch")
    m.add_argument("--working-set-mb", type=float, default=0.0)

    u = sub.add_parser("uma-residency", help="residency, wired, out-of-core, offload")
    common(u)
    u.add_argument("--ram-gb", type=float, default=None)
    u.add_argument("--rec-ws-gb", type=float, default=None,
                   help="recommendedMaxWorkingSetSize (assumption: 2/3 or 3/4 RAM)")
    u.add_argument("--wired-limit-mb", type=float, default=0.0)
    u.add_argument("--model-gb", type=float, default=8.0, help="resident weights")
    u.add_argument("--kv-gb", type=float, default=1.0)
    u.add_argument("--allocations", type=int, default=600, help="buffer count")
    u.add_argument("--idle-ms", type=float, default=0.0)
    u.add_argument("--refresh-ms", type=float, default=0.0)
    u.add_argument("--expert-gb-tok", type=float, default=0.0, help="expert bytes per token")
    u.add_argument("--dense-gb-tok", type=float, default=0.0, help="dense bytes per token")
    u.add_argument("--hit-rate", type=float, default=0.8, help="expert arena hit rate")
    u.add_argument("--overlap", type=float, default=0.7, help="read-ahead overlap fraction")
    u.add_argument("--ssd-gbs", type=float, default=6.0, help="assumption: internal NVMe")
    u.add_argument("--ssd-lat-us", type=float, default=80.0, help="assumption")
    u.add_argument("--chunk-kib", type=float, default=1024.0)
    u.add_argument("--qd", type=int, default=8, help="pread threads")
    u.add_argument("--page-kib", type=float, default=16.0)
    u.add_argument("--fault-us", type=float, default=60.0, help="assumption: fault cost")
    u.add_argument("--mmap-qd", type=int, default=1)
    u.add_argument("--decode-gb", type=float, default=4.0, help="bytes per decode step")
    u.add_argument("--decode-gflop", type=float, default=8.0)
    u.add_argument("--cpu-frac", type=float, default=0.2, help="fraction moved to CPU")
    u.add_argument("--cpu-bw-gbs", type=float, default=120.0, help="assumption")
    u.add_argument("--cpu-tflops", type=float, default=1.5, help="assumption: SME2/NEON")
    u.add_argument("--sync-ms", type=float, default=0.15)

    v = sub.add_parser("multimodal-ane", help="ANE vs GPU encoder routing")
    common(v)
    v.add_argument("--tokens", type=int, default=1024, help="encoder sequence (patches/frames)")
    v.add_argument("--dim", type=int, default=1024)
    v.add_argument("--heads", type=int, default=16)
    v.add_argument("--layers", type=int, default=24)
    v.add_argument("--gpu-eff", type=float, default=0.5)
    v.add_argument("--ane-eff", type=float, default=0.5)
    v.add_argument("--ane-tflops", type=float, default=None)
    v.add_argument("--ane-sram-mb", type=float, default=32.0, help="assumption; calibrate")
    v.add_argument("--ane-bw-gbs", type=float, default=None, help="assumption")
    v.add_argument("--handoff-ms", type=float, default=0.5)
    v.add_argument("--decode-tok-s", type=float, default=40.0)
    v.add_argument("--fp16-ok", action="store_true")
    v.add_argument("--ane-weight-gb", type=float, default=0.0)
    v.add_argument("--model-gb", type=float, default=0.0)
    v.add_argument("--ram-gb", type=float, default=0.0)

    t = sub.add_parser("tb5-cluster", help="TB5 RDMA TP vs PP")
    common(t)
    t.add_argument("--nodes", type=int, default=2)
    t.add_argument("--model-gb", type=float, default=200.0, help="resident weights")
    t.add_argument("--active-gb", type=float, default=0.0,
                   help="weights read per decode step (MoE active); default = --model-gb")
    t.add_argument("--ram-gb", type=float, default=None)
    t.add_argument("--layers", type=int, default=60)
    t.add_argument("--hidden", type=int, default=7168)
    t.add_argument("--dtype-bytes", type=int, default=2)
    t.add_argument("--streams", type=int, default=1, help="concurrent decode streams (batch)")
    t.add_argument("--allreduces-per-layer", type=int, default=2)
    t.add_argument("--alpha-us", type=float, default=10.0, help="assumption: RDMA latency")
    t.add_argument("--link-gbs", type=float, default=7.0, help="assumption: TB5 payload")
    t.add_argument("--prefill-tokens", type=int, default=0)
    t.add_argument("--prefill-chunks", type=int, default=8, help="PP micro-batches")
    t.add_argument("--gflop-per-token", type=float, default=0.0,
                   help="2 x active params (G); required with --prefill-tokens")
    t.add_argument("--prefill-eff", type=float, default=0.5, help="assumption: GPU MFU")
    return p


def run(a, emit: bool = True) -> dict:
    handlers = {"matmul-moe": cmd_matmul_moe, "uma-residency": cmd_uma,
                "multimodal-ane": cmd_multimodal, "tb5-cluster": cmd_tb5}
    res = handlers[a.cmd](a)
    if emit:
        if a.json:
            print(json.dumps(res, indent=2))
        else:
            _pretty(res)
    return res


def _pretty(d, indent=0):
    for k, v in d.items():
        if isinstance(v, dict):
            print(" " * indent + f"{k}:")
            _pretty(v, indent + 2)
        elif isinstance(v, list) and v and isinstance(v[0], str):
            print(" " * indent + f"{k}:")
            for s in v:
                print(" " * (indent + 2) + f"- {s}")
        else:
            print(" " * indent + f"{k}: {v}")


def main(argv=None) -> int:
    p = build_parser()
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not a.cmd:
        p.print_help()
        return 2
    try:
        run(a)
    except AdvisorError as e:
        print(f"[FAIL:INVALID_PARAMETER] {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
