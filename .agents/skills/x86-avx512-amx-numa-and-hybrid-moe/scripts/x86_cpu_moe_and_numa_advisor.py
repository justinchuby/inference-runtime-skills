#!/usr/bin/env python3
"""x86-64 CPU inference advisor: ISA regime, hybrid GPU+CPU MoE, NUMA/CCD placement, multimodal pipeline.

Stdlib only, Python 3.10+. Every number is a model output: presets are nominal datasheet/microarchitecture
values; replace them with measured ones (STREAM-read GB/s, a GEMM microbench, a PCIe copy probe) before
acting on a verdict.

Subcommands
  isa-regime       AVX2 / AVX-VNNI / AVX-512 / AMX cost per M for one K x N weight GEMM; the AMX-vs-vector
                   crossover M* = (c_stage + c_amx) / c_vec and the memory/compute ridge per path.
  hybrid-moe       GPU + x86: stream a missed expert over PCIe (A) or compute it in place on the CPU (B).
                   Closed-form marginal crossover M_e* = b_w / (2 BW_pcie (1/F_cpu - 1/F_gpu)), the standalone
                   crossover with doorbell + activation transfer, and the two-server decode split L / (L + R).
  numa-plan        Worker placement (no SMT siblings, E-core rule, reserved GPU-submit cores), CCDs needed to
                   saturate DDR, flat vs hierarchical barrier cost, TP vs EP vs DP across sockets.
  multimodal-pipe  ViT/SigLIP encoder FLOPs and regime, CPU (AMX/AVX-512/AVX2) vs GPU time, patch-embed K
                   padding for AMX, JPEG decode/preprocess core budget, PLE gather cost.

Global flags: --json (machine-readable output), --self-test (runs the built-in checks and exits).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
from dataclasses import dataclass


class AdvisorError(ValueError):
    """An input problem the user can fix; the message says what is wrong and what to pass instead."""


def _req(name: str, value: float, *, allow_zero: bool = False, hint: str = "") -> float:
    bad = value is None or (isinstance(value, float) and math.isnan(value)) or value < 0 or (value == 0 and not allow_zero)
    if bad:
        bound = ">= 0" if allow_zero else "> 0"
        extra = f" {hint}" if hint else ""
        raise AdvisorError(f"{name}={value!r} is invalid: it must be {bound}.{extra}")
    return value


def _int_list(name: str, text: str) -> list[int]:
    try:
        vals = [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise AdvisorError(f"{name}={text!r} is not a comma-separated list of integers (example: 1,2,4,8).") from None
    if not vals or any(v <= 0 for v in vals):
        raise AdvisorError(f"{name}={text!r} must list at least one positive integer (example: 1,2,4,8).")
    return vals


# --------------------------------------------------------------------------------------------------------------
# CPU presets (per socket). Nominal values; override with --cores/--ghz/--ddr-gbs/--per-core-gbs.
# --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Cpu:
    key: str
    name: str
    vendor: str
    cores: int                 # physical big cores per socket (P-cores on a hybrid part)
    ghz: float                 # sustained all-core clock under vector load
    ddr_gbs: float             # theoretical DDR read bandwidth per socket (channels x MT/s x 8 B)
    isa: frozenset
    e_cores: int = 0           # Intel E-cores (Gracemont/Skymont) per socket
    e_speed: float = 0.5       # E-core int8/bf16 throughput relative to a P-core
    smt: int = 2               # hardware threads per big core (Lion Cove client: 1)
    ccds: int = 1              # L3 domains per socket (AMD CCD); 1 = monolithic mesh/ring
    cores_per_ccd: int = 0
    l3_mb_per_ccd: float = 0.0
    ccd_gbs: float = 0.0       # read bandwidth one CCD can pull through its GMI link (0 = no CCD cap)
    zmm_freq: float = 1.0      # clock factor while running 512-bit code (Skylake/Cascade Lake license drop)
    double_pump: bool = False  # 512-bit ops execute as 2 x 256-bit (Zen 4; Zen 5 mobile)
    per_core_gbs: float = 12.0 # single-core achievable DRAM read GB/s (assumed; measure with STREAM-read)
    note: str = ""


_INTEL_SRV = {"avx2", "fma", "avx512f", "avx512bw", "avx512vl"}
CPUS: dict[str, Cpu] = {c.key: c for c in [
    Cpu("skx", "Skylake-SP (Xeon Gold 6148)", "intel", 20, 2.4, 128.0, frozenset(_INTEL_SRV), zmm_freq=0.8,
        note="AVX-512 without VNNI/VBMI; heavy 512-bit code drops the clock (license 2)."),
    Cpu("clx", "Cascade Lake (Xeon Platinum 8280)", "intel", 28, 2.7, 140.8,
        frozenset(_INTEL_SRV | {"avx512_vnni"}), zmm_freq=0.8, note="First VNNI Xeon; still no VBMI."),
    Cpu("icx", "Ice Lake-SP (Xeon Platinum 8352V)", "intel", 36, 2.1, 204.8,
        frozenset(_INTEL_SRV | {"avx512_vnni", "avx512_vbmi"}), note="VBMI (vpermb) arrives; small 512-bit clock drop."),
    Cpu("spr", "Sapphire Rapids (Xeon Platinum 8480+)", "intel", 56, 2.0, 307.2,
        frozenset(_INTEL_SRV | {"avx512_vnni", "avx512_vbmi", "avx512_bf16", "avx512_fp16", "avx_vnni", "amx_int8", "amx_bf16"}),
        note="AMX-INT8/BF16: 8 x 1 KB tiles; needs ARCH_REQ_XCOMP_PERM on Linux."),
    Cpu("emr", "Emerald Rapids (Xeon Platinum 8592+)", "intel", 64, 1.9, 358.4,
        frozenset(_INTEL_SRV | {"avx512_vnni", "avx512_vbmi", "avx512_bf16", "avx512_fp16", "avx_vnni", "amx_int8", "amx_bf16"})),
    Cpu("gnr", "Granite Rapids-AP (Xeon 6980P)", "intel", 128, 2.0, 614.4,
        frozenset(_INTEL_SRV | {"avx512_vnni", "avx512_vbmi", "avx512_bf16", "avx512_fp16", "avx_vnni", "amx_int8", "amx_bf16", "amx_fp16"}),
        note="12ch DDR5-6400 (MRDIMM-8800 raises it to ~845 GB/s); SNC3 sub-NUMA clusters."),
    Cpu("rpl", "Raptor Lake (Core i9-13900K)", "intel", 8, 5.0, 89.6, frozenset({"avx2", "fma", "avx_vnni"}),
        e_cores=16, e_speed=0.5, per_core_gbs=25.0, note="AVX-512 fused off; 256-bit AVX-VNNI only. P+E hybrid."),
    Cpu("arl", "Arrow Lake (Core Ultra 9 285K)", "intel", 8, 5.0, 102.4,
        frozenset({"avx2", "fma", "avx_vnni", "avx_vnni_int8"}), e_cores=16, e_speed=0.6, smt=1, per_core_gbs=25.0,
        note="No SMT on Lion Cove; AVX-VNNI-INT8 (vpdpbssd) removes the s8 x s8 sign trick."),
    Cpu("zen4-epyc", "Zen 4 EPYC 9654 (Genoa)", "amd", 96, 2.4, 460.8,
        frozenset({"avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512_vbmi", "avx512_bf16"}),
        ccds=12, cores_per_ccd=8, l3_mb_per_ccd=32.0, ccd_gbs=60.0, double_pump=True, per_core_gbs=30.0,
        note="512-bit ops double-pumped on 256-bit units: same peak as EVEX-256; no clock penalty."),
    Cpu("zen4-desktop", "Zen 4 Ryzen 9 7950X", "amd", 16, 4.5, 96.0,
        frozenset({"avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512_vbmi", "avx512_bf16"}),
        ccds=2, cores_per_ccd=8, l3_mb_per_ccd=32.0, ccd_gbs=60.0, double_pump=True, per_core_gbs=30.0),
    Cpu("zen5-epyc", "Zen 5 EPYC 9755 (Turin)", "amd", 128, 2.7, 576.0,
        frozenset({"avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512_vbmi", "avx512_bf16", "avx_vnni"}),
        ccds=16, cores_per_ccd=8, l3_mb_per_ccd=32.0, ccd_gbs=60.0, per_core_gbs=30.0,
        note="Full 512-bit datapath (server and Granite Ridge desktop; Strix Point mobile stays double-pumped)."),
    Cpu("zen5-desktop", "Zen 5 Ryzen 9 9950X", "amd", 16, 4.3, 89.6,
        frozenset({"avx2", "fma", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512_vbmi", "avx512_bf16", "avx_vnni"}),
        ccds=2, cores_per_ccd=8, l3_mb_per_ccd=32.0, ccd_gbs=60.0, per_core_gbs=30.0),
]}


def get_cpu(key: str) -> Cpu:
    if key not in CPUS:
        raise AdvisorError(f"--cpu {key!r} is not a known preset. Choose one of: {', '.join(sorted(CPUS))}; "
                           "then override --cores/--ghz/--ddr-gbs with your part's values.")
    return CPUS[key]


# --------------------------------------------------------------------------------------------------------------
# isa-regime
# Cost unit: core cycles per 64 weights. Vector paths pay c_vec per row (each row re-runs the dot product);
# AMX pays c_amx per 16-row block (one TDP* op handles 16 rows) plus c_stage to write the dequantized panel
# into VNNI tile layout. c_unpack (nibble/scale decode) is paid once per weight in both.
#   int8: AVX2 maddubs+madd ~32 MAC/clk -> 2.0; AVX-VNNI ymm 64 -> 1.0; AVX-512 VNNI zmm x2 ports 128 -> 0.5;
#         AMX TDPBSSD 16x16x64 per 16 clk = 1024 MAC/clk -> 1.0 per 64 weights per 16 rows.
#   bf16: AVX2 cvt+FMA 16 MAC/clk -> 4.0; AVX-512 VDPBF16PS 64 -> 1.0; AMX TDPBF16PS 512 MAC/clk -> 2.0.
# --------------------------------------------------------------------------------------------------------------
PATHS = {
    #  name               kind   dtype   c     required ISA
    "avx2_int8":        ("vec", "int8", 2.0, "avx2"),
    "avx_vnni_int8":    ("vec", "int8", 1.0, "avx_vnni"),
    "avx512_vnni_int8": ("vec", "int8", 0.5, "avx512_vnni"),
    "avx2_fp32":        ("vec", "bf16", 4.0, "avx2"),
    "avx512_bf16":      ("vec", "bf16", 1.0, "avx512_bf16"),
    "amx_int8":         ("amx", "int8", 1.0, "amx_int8"),
    "amx_bf16":         ("amx", "bf16", 2.0, "amx_bf16"),
}
SIGN_TRICK_FACTOR = 1.5  # two vpsignb per dot op when s8 x s8 is emulated on u8 x s8 hardware


def path_cost(cpu: Cpu, path: str, s8s8: str = "comp") -> tuple[float, float]:
    """Return (cycles-per-64-weight unit, clock factor) for a path on a CPU."""
    kind, dtype, c, _need = PATHS[path]
    freq = 1.0
    if path.startswith("avx512"):
        freq = cpu.zmm_freq
        if cpu.double_pump:
            c *= 2.0
    if kind == "vec" and dtype == "int8" and s8s8 == "sign":
        if not (path == "avx_vnni_int8" and "avx_vnni_int8" in cpu.isa):
            c *= SIGN_TRICK_FACTOR
    return c, freq


def available_paths(cpu: Cpu, dtype: str) -> list[str]:
    return [p for p, (_k, d, _c, need) in PATHS.items() if d == dtype and need in cpu.isa]


def maddubs_hazard(act_min: int, act_max: int, w_min: int, w_max: int, sign_trick: bool) -> dict:
    """vpmaddubsw multiplies u8 x s8 and adds adjacent pairs into a *saturating* int16.

    With the sign trick (u = |a|, v = sign(w, a)) the u8 operand is |a| <= 128 and v = -w can wrap at w = -128.
    """
    if sign_trick:
        u_max = max(abs(act_min), abs(act_max))
        v_max = max(abs(w_min), abs(w_max))
        wrap = (w_min <= -128) and (act_min < 0)
    else:
        if act_min < 0:
            raise AdvisorError("--act-min is negative but the u8 x s8 path (no sign trick) needs unsigned activations: "
                               "shift activations by +128 (and precompute 128*colsum(W) compensation) or pass --sign-trick.")
        u_max, v_max, wrap = act_max, max(abs(w_min), abs(w_max)), False
    pair = 2 * u_max * v_max
    return {"max_pair_sum": pair, "int16_max": 32767, "saturates": pair > 32767, "sign_wrap": wrap,
            "safe": pair <= 32767 and not wrap,
            "fix": ("safe" if pair <= 32767 and not wrap else
                    "clamp activations and weights to [-127, 127] (Q8 quantizers do) or use 7-bit activations "
                    "(reduce_range); VNNI vpdpbusd/vpdpbssd accumulate in int32 and do not saturate")}


def isa_regime(cpu: Cpu, *, K: int, N: int, w_bits: float, dtype: str, m_list: list[int], ddr_eff: float,
               unpack_cpw: float, stage_cpw: float, s8s8: str, cores: int | None = None, ghz: float | None = None,
               ddr_gbs: float | None = None) -> dict:
    _req("--K", K); _req("--N", N); _req("--w-bits", w_bits, hint="Use 4.5 for Q4_K, 8.5 for Q8_0, 16 for BF16.")
    _req("--ddr-eff", ddr_eff); _req("--unpack-cpw", unpack_cpw, allow_zero=True); _req("--stage-cpw", stage_cpw, allow_zero=True)
    if dtype not in ("int8", "bf16"):
        raise AdvisorError(f"--dtype {dtype!r} must be int8 or bf16 (the compute type the weights are expanded to).")
    n_cores = cores or cpu.cores
    clk = (ghz or cpu.ghz) * 1e9
    bw = (ddr_gbs or cpu.ddr_gbs) * 1e9 * ddr_eff
    paths = available_paths(cpu, dtype)
    if not paths:
        raise AdvisorError(f"{cpu.name} has no {dtype} path in this model; pick --dtype int8 or a CPU preset with the ISA.")
    units = K * N / 64.0
    t_mem = K * N * w_bits / 8.0 / bw
    rows = []
    for m in m_list:
        row = {"M": m, "t_mem_us": t_mem * 1e6, "paths": {}}
        best, best_t = None, math.inf
        for p in paths:
            kind = PATHS[p][0]
            c, f = path_cost(cpu, p, s8s8)
            cyc = unpack_cpw + (stage_cpw + math.ceil(m / 16) * c if kind == "amx" else m * c)
            t_comp = units * cyc / (n_cores * clk * f)
            t = max(t_comp, t_mem)
            row["paths"][p] = {"t_compute_us": t_comp * 1e6, "t_us": t * 1e6,
                               "bound": "memory" if t_mem >= t_comp else "compute"}
            if t_comp < best_t:
                best, best_t = p, t_comp
        row["fastest_compute_path"] = best
        row["memory_bound_all"] = all(v["bound"] == "memory" for v in row["paths"].values())
        rows.append(row)
    vec = [p for p in paths if PATHS[p][0] == "vec"]
    amx = [p for p in paths if PATHS[p][0] == "amx"]
    best_vec = min(vec, key=lambda p: path_cost(cpu, p, s8s8)[0] / path_cost(cpu, p, s8s8)[1]) if vec else None
    crossover = None
    if best_vec and amx:
        cv, fv = path_cost(cpu, best_vec, s8s8)
        ca, fa = path_cost(cpu, amx[0], s8s8)
        closed = (stage_cpw + ca) / cv  # valid while M <= 16 (one AMX row block)
        exact = next((m for m in range(1, 4097)
                      if (unpack_cpw + stage_cpw + math.ceil(m / 16) * ca) / fa < (unpack_cpw + m * cv) / fv), None)
        crossover = {"vector_path": best_vec, "amx_path": amx[0], "closed_form_M_star": closed,
                     "amx_wins_from_M": exact,
                     "rule": f"dispatch AMX when M > {closed:.2f} (rows per weight panel / tokens per expert)"}
    ridge = {}
    for p in paths:
        c, f = path_cost(cpu, p, s8s8)
        kind = PATHS[p][0]
        ridge[p] = next((m for m in range(1, 65537)
                         if units * (unpack_cpw + (stage_cpw + math.ceil(m / 16) * c if kind == "amx" else m * c))
                         / (n_cores * clk * f) >= t_mem), None)
    width_note = None
    if cpu.double_pump and "avx512_vnni" in cpu.isa:
        width_note = ("double-pumped 512-bit: zmm and EVEX-256 ymm have the same VNNI/BF16 peak, so the win over AVX2 "
                      "comes from the AVX-512 ISA (VNNI, masks, 32 regs via VL, vpermb) not from width; the zmm-only "
                      "wins are 64-entry vpermb LUTs and half the uops per byte (front-end bound loops)")
    return {"cpu": cpu.name, "cores": n_cores, "ghz": clk / 1e9, "ddr_eff_gbs": bw / 1e9, "K": K, "N": N,
            "w_bits": w_bits, "dtype": dtype, "paths": paths, "rows": rows, "crossover": crossover,
            "compute_ridge_M": ridge, "zen_width_note": width_note, "cpu_note": cpu.note}


# --------------------------------------------------------------------------------------------------------------
# hybrid-moe
# One missed (not GPU-resident) expert, M_e tokens routed to it, SwiGLU expert with gate/up/down of H x I:
#   B_e   = 3 H I b_w                     bytes of the expert's weights
#   FLOPs = 6 M_e H I
#   (A) PCIe weight DMA, GPU compute:   T_A = B_e / BW_pcie + 6 M_e H I / F_gpu
#   (B) CPU computes in place:          T_B = t_fixed + max(B_e / BW_ddr, 6 M_e H I / F_cpu)
#       t_fixed = doorbell round trip + activation in/out (2 M_e H b_act / BW_pcie, or the WC-BAR read cost)
# Marginal law (activation/doorbell already paid for the layer; CPU compute-bound at the crossing, which holds
# whenever BW_ddr > BW_pcie (1 - F_cpu/F_gpu)):
#   M_e* = b_w / (2 BW_pcie (1/F_cpu - 1/F_gpu))  ~=  F_cpu b_w / (2 BW_pcie)     -- H, I and BW_ddr cancel.
# --------------------------------------------------------------------------------------------------------------
PCIE_LANE_GBS = {3: 0.985, 4: 1.969, 5: 3.938, 6: 7.563}  # per lane, per direction, raw


def pcie_gbs(gen: int, lanes: int, eff: float) -> float:
    if gen not in PCIE_LANE_GBS:
        raise AdvisorError(f"--pcie-gen {gen} is not supported; use 3, 4, 5 or 6 (or pass --pcie-gbs from a copy probe).")
    _req("--pcie-lanes", lanes); _req("--pcie-eff", eff)
    return PCIE_LANE_GBS[gen] * lanes * eff


@dataclass
class MoeCfg:
    H: int
    I: int
    b_w: float          # bytes per weight incl. scales (Q4_K = 0.5625)
    b_act: float        # bytes per activation element over the link
    bw_pcie: float      # B/s
    bw_ddr: float       # B/s the CPU pool reaches on expert weights
    f_cpu: float        # FLOP/s (or OP/s) the CPU expert kernel sustains
    f_gpu: float
    t_db: float         # s, doorbell / completion round trip
    act_path: str = "pinned"   # pinned | bar-uncached | bar-stream
    bar_ns_per_load: float = 63.0
    bar_ns_per_line: float = 63.0

    def validate(self) -> None:
        for n, v in (("--hidden", self.H), ("--inter", self.I), ("--w-bits", self.b_w), ("--act-bytes", self.b_act),
                     ("PCIe GB/s", self.bw_pcie), ("DDR GB/s", self.bw_ddr), ("--cpu-tflops", self.f_cpu),
                     ("--gpu-tflops", self.f_gpu)):
            _req(n, v)
        _req("--doorbell-us", self.t_db, allow_zero=True)
        if self.act_path not in ("pinned", "bar-uncached", "bar-stream"):
            raise AdvisorError(f"--act-path {self.act_path!r} must be pinned, bar-uncached or bar-stream.")

    @property
    def B_e(self) -> float:
        return 3.0 * self.H * self.I * self.b_w

    def act_time(self, m: float) -> float:
        nbytes = m * self.H * self.b_act
        back = nbytes / self.bw_pcie  # CPU writes results to GPU-visible memory: posted writes, link speed
        if self.act_path == "pinned":       # GPU writes into pinned host RAM, CPU reads local DRAM
            inbound = nbytes / self.bw_pcie
        elif self.act_path == "bar-uncached":  # CPU loads 4 B at a time from a WC/UC BAR: each a non-posted read
            inbound = nbytes / 4.0 * self.bar_ns_per_load * 1e-9
        else:                                # MOVNTDQA: one 64 B line per read transaction
            inbound = nbytes / 64.0 * self.bar_ns_per_line * 1e-9
        return inbound + back

    def t_a(self, m: float) -> float:
        return self.B_e / self.bw_pcie + 6.0 * m * self.H * self.I / self.f_gpu

    def t_b(self, m: float, standalone: bool = True) -> float:
        fixed = (self.t_db + self.act_time(m)) if standalone else 0.0
        return fixed + max(self.B_e / self.bw_ddr, 6.0 * m * self.H * self.I / self.f_cpu)

    def marginal_m_star(self) -> float:
        inv = 1.0 / self.f_cpu - 1.0 / self.f_gpu
        return math.inf if inv <= 0 else self.b_w / (2.0 * self.bw_pcie * inv)

    def cpu_ridge(self) -> float:
        """M_e where the CPU expert turns compute-bound: b_w F_cpu / (2 BW_ddr)."""
        return self.b_w * self.f_cpu / (2.0 * self.bw_ddr)

    def standalone_m_star(self) -> float:
        """Exact crossing of T_B(standalone) and T_A (both piecewise linear in M); 0 if the CPU never wins."""
        if self.t_b(1e-9) >= self.t_a(1e-9):
            return 0.0
        hi = 1.0
        while self.t_b(hi) < self.t_a(hi):
            hi *= 2.0
            if hi > 1e9:
                return math.inf
        lo = hi / 2.0 if hi > 1.0 else 0.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if self.t_b(mid) < self.t_a(mid):
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def plan_misses(cfg: MoeCfg, miss_tokens: list[int], gpu_busy: float, batch_tokens: int) -> dict:
    """Two-server makespan: misses go to PCIe DMA (overlaps GPU hot-expert compute) or to the CPU pool.

    GPU side: max(gpu_busy, sum DMA) + sum GPU compute of DMA'd experts.  CPU side: t_db + activation(batch)
    + sum per-expert CPU time.  Greedy: move experts to the CPU cheapest-first while the makespan drops.
    """
    order = sorted(range(len(miss_tokens)), key=lambda i: miss_tokens[i])
    on_cpu: set[int] = set()

    def makespan(cpu_set: set[int]) -> tuple[float, float]:
        dma = sum(cfg.B_e / cfg.bw_pcie for i in range(len(miss_tokens)) if i not in cpu_set)
        gcomp = sum(6.0 * miss_tokens[i] * cfg.H * cfg.I / cfg.f_gpu for i in range(len(miss_tokens)) if i not in cpu_set)
        t_gpu = max(gpu_busy, dma) + gcomp
        t_cpu = 0.0
        if cpu_set:
            t_cpu = cfg.t_db + cfg.act_time(batch_tokens) + sum(cfg.t_b(miss_tokens[i], standalone=False) for i in cpu_set)
        return t_gpu, t_cpu

    best = max(makespan(on_cpu))
    for i in order:
        trial = on_cpu | {i}
        t = max(makespan(trial))
        if t < best:
            on_cpu, best = trial, t
    if len(miss_tokens) <= 64:  # local search: single moves and pair swaps until no improvement
        improved = True
        while improved:
            improved = False
            n = len(miss_tokens)
            cands = [on_cpu ^ {i} for i in range(n)]
            cands += [(on_cpu - {a}) | {b} for a in on_cpu for b in range(n) if b not in on_cpu]
            for c in cands:
                t = max(makespan(c))
                if t < best * (1 - 1e-12):
                    on_cpu, best, improved = set(c), t, True
                    break
    t_gpu, t_cpu = makespan(on_cpu)
    all_gpu = max(makespan(set()))
    all_cpu = max(makespan(set(range(len(miss_tokens)))))
    return {"cpu_experts_tokens": sorted(miss_tokens[i] for i in on_cpu),
            "gpu_dma_experts_tokens": sorted(miss_tokens[i] for i in range(len(miss_tokens)) if i not in on_cpu),
            "t_gpu_us": t_gpu * 1e6, "t_cpu_us": t_cpu * 1e6, "makespan_us": best * 1e6,
            "all_pcie_us": all_gpu * 1e6, "all_cpu_us": all_cpu * 1e6,
            "speedup_vs_all_pcie": all_gpu / best if best > 0 else math.inf,
            "speedup_vs_all_cpu": all_cpu / best if best > 0 else math.inf}


def decode_split_fraction(cfg: MoeCfg) -> float:
    """Share of M_e = 1 misses to send over PCIe so both servers finish together: L / (L + R)."""
    L = cfg.bw_pcie
    R = cfg.B_e / cfg.t_b(1, standalone=False)  # CPU pool's expert-byte rate
    return L / (L + R)


def hybrid_moe(cfg: MoeCfg, me_list: list[int], miss_tokens: list[int] | None, gpu_busy_us: float,
               batch_tokens: int | None) -> dict:
    cfg.validate()
    rows = []
    for m in me_list:
        ta, tb, tbm = cfg.t_a(m), cfg.t_b(m), cfg.t_b(m, standalone=False)
        rows.append({"M_e": m, "T_A_pcie_us": ta * 1e6, "T_B_cpu_standalone_us": tb * 1e6,
                     "T_B_cpu_marginal_us": tbm * 1e6, "winner_standalone": "cpu" if tb < ta else "pcie",
                     "winner_marginal": "cpu" if tbm < ta else "pcie"})
    out = {"B_e_MB": cfg.B_e / 1e6, "bw_pcie_gbs": cfg.bw_pcie / 1e9, "bw_ddr_gbs": cfg.bw_ddr / 1e9,
           "f_cpu_tflops": cfg.f_cpu / 1e12, "f_gpu_tflops": cfg.f_gpu / 1e12, "act_path": cfg.act_path,
           "t_dma_per_expert_us": cfg.B_e / cfg.bw_pcie * 1e6, "t_cpu_floor_per_expert_us": cfg.B_e / cfg.bw_ddr * 1e6,
           "cpu_ridge_M_e": cfg.cpu_ridge(), "M_e_star_marginal": cfg.marginal_m_star(),
           "M_e_star_marginal_approx": cfg.f_cpu * cfg.b_w / (2.0 * cfg.bw_pcie),
           "M_e_star_standalone": cfg.standalone_m_star(),
           "decode_pcie_share": decode_split_fraction(cfg), "rows": rows,
           "law": "M_e* = b_w / (2 BW_pcie (1/F_cpu - 1/F_gpu)); BW_ddr only sets the CPU floor below the ridge"}
    if cfg.act_path != "pinned":
        out["act_warning"] = (f"activation read over a BAR ({cfg.act_path}) costs {cfg.act_time(1) * 1e6:.1f} us per token "
                              "vs pinned-host; let the GPU write activations into pinned host memory (posted writes) "
                              "and keep BAR mappings for doorbells only")
    if miss_tokens:
        bt = batch_tokens or max(miss_tokens)
        out["plan"] = plan_misses(cfg, miss_tokens, gpu_busy_us * 1e-6, bt)
    return out


# --------------------------------------------------------------------------------------------------------------
# numa-plan
# --------------------------------------------------------------------------------------------------------------
def ep_imbalance(sockets: int, n_experts: int, topk: int, tokens: int, seed: int = 1234) -> float:
    """E[max per-socket distinct experts] / E[mean]: the decode slowdown of expert parallelism from routing skew.

    Uniform routing, experts striped e % sockets. Exact hypergeometric for 2 sockets and 1 token, else Monte Carlo.
    """
    if topk > n_experts:
        raise AdvisorError(f"--topk {topk} exceeds --n-experts {n_experts}; a token cannot pick more distinct experts than exist.")
    if sockets == 1:
        return 1.0
    if sockets == 2 and tokens == 1 and n_experts % 2 == 0:
        half = n_experts // 2
        tot = math.comb(n_experts, topk)
        e_max = sum(math.comb(half, k) * math.comb(half, topk - k) / tot * max(k, topk - k) for k in range(topk + 1))
        return e_max / (topk / 2.0)
    rng = random.Random(seed)
    trials = max(400, 20000 // tokens)
    s_max = s_mean = 0.0
    for _ in range(trials):
        sets = [set() for _ in range(sockets)]
        for _t in range(tokens):
            for e in rng.sample(range(n_experts), topk):
                sets[e % sockets].add(e)
        loads = [len(s) for s in sets]
        s_max += max(loads)
        s_mean += sum(loads) / sockets
    return s_max / s_mean


def numa_plan(cpu: Cpu, *, sockets: int, nps: int, gpus: int, use_smt: bool, chunking: str, ddr_eff: float,
              per_core_gbs: float | None, ccd_gbs: float | None, lat_intra_ns: float, lat_cross_ns: float,
              lat_socket_ns: float, barriers_per_layer: int, layers: int, active_gb: float, hidden: int, tokens: int,
              xsocket_gbs: float, coll_lat_us: float, coll_per_layer: int, topk: int, n_experts: int, moe_frac: float,
              ar_bytes: float, cores: int | None = None, ddr_gbs: float | None = None) -> dict:
    for n, v in (("--sockets", sockets), ("--nps", nps), ("--layers", layers), ("--active-gb", active_gb),
                 ("--hidden", hidden), ("--tokens", tokens), ("--xsocket-gbs", xsocket_gbs), ("--ddr-eff", ddr_eff)):
        _req(n, v)
    _req("--gpus", gpus, allow_zero=True)
    if not 0.0 <= moe_frac <= 1.0:
        raise AdvisorError(f"--moe-frac {moe_frac} must be in [0, 1]: the share of active bytes per token held in routed experts.")
    if chunking not in ("static", "dynamic"):
        raise AdvisorError(f"--chunking {chunking!r} must be static (equal pre-split) or dynamic (atomic work counter).")
    P = cores or cpu.cores
    pc = per_core_gbs or cpu.per_core_gbs
    ccd_bw = cpu.ccd_gbs if ccd_gbs is None else ccd_gbs
    bw_sock = (ddr_gbs or cpu.ddr_gbs) * ddr_eff
    reserved0 = 1 + gpus
    if reserved0 >= P:
        raise AdvisorError(f"{reserved0} reserved cores (1 host + {gpus} GPU submit) leave no workers on {P}-core socket 0; "
                           "lower --gpus or pass --cores for the real part.")
    workers = [P - reserved0] + [P] * (sockets - 1)
    # SMT: siblings share the FMA/AMX ports and L1/L2; a barrier team gets no throughput and gains stragglers.
    smt_rule = ("1 worker per physical core; SMT siblings host aux threads only (driver, tokenizer, image decode)"
                if cpu.smt > 1 and not use_smt else
                ("SMT requested: expect <= 5% on compute-bound AMX/AVX-512 loops and lower DRAM GB/s on decode"
                 if cpu.smt > 1 else "no SMT on this part"))
    e_rule = None
    if cpu.e_cores:
        E, r = cpu.e_cores, cpu.e_speed
        Pw = workers[0]
        comp_static = (Pw + E) * r / Pw
        comp_dyn = (Pw + E * r) / Pw
        bw_p = min(bw_sock, Pw * pc)
        mem_static = min(bw_sock, (Pw + E) * pc * r) / bw_p
        mem_dyn = min(bw_sock, Pw * pc + E * pc * r) / bw_p
        comp_gain = comp_static if chunking == "static" else comp_dyn
        mem_gain = mem_static if chunking == "static" else mem_dyn
        e_rule = {"e_cores": E, "e_speed": r, "compute_gain_with_e": comp_gain, "decode_bw_gain_with_e": mem_gain,
                  "include_in_prefill_team": comp_gain > 1.05,
                  "include_in_decode_team": mem_gain > 1.05,
                  "law": "static split: E-cores help only if (P+E)*r > P; dynamic chunks: (P+E*r)/P; decode gains "
                         "nothing once P-cores alone saturate DDR (P * per_core_GBs >= BW)"}
    ccds_needed = math.ceil(bw_sock / ccd_bw) if ccd_bw else 1
    cores_needed = math.ceil(bw_sock / pc)
    ccd = None
    if cpu.ccds > 1:
        span = min(cpu.ccds, max(ccds_needed, 1))
        ccd = {"ccds": cpu.ccds, "cores_per_ccd": cpu.cores_per_ccd, "l3_mb_per_ccd": cpu.l3_mb_per_ccd,
               "ccd_gbs": ccd_bw, "ccds_needed_to_saturate_ddr": ccds_needed,
               "rule": f"weight-streaming GEMV teams spread round-robin over >= {span} CCDs (one CCD tops out at "
                       f"{ccd_bw:.0f} GB/s); latency-bound small ops (norms, router top-k, sampling) stay on one CCD",
               "moe_decode": (f"{topk} active experts over {cpu.ccds} CCDs: give each expert a CCD-local group of "
                              f"{max(1, cpu.ccds // topk)} CCD(s) with its own barrier instead of running experts "
                              "sequentially with the whole-socket team")}
    n = workers[0]
    lat_line = lat_cross_ns if (cpu.ccds > 1 or n > 8) else lat_intra_ns
    flat_ns = n * lat_line
    if cpu.ccds > 1 and cpu.cores_per_ccd:
        groups = math.ceil(n / cpu.cores_per_ccd)
        hier_ns = min(n, cpu.cores_per_ccd) * lat_intra_ns + groups * lat_cross_ns
    else:
        g = max(1, round(math.sqrt(n)))
        hier_ns = g * lat_line + math.ceil(n / g) * lat_line
    if sockets > 1:
        flat_ns_x = sum(workers) * lat_socket_ns
        hier_ns += sockets * lat_socket_ns
    else:
        flat_ns_x = flat_ns
    per_tok = layers * barriers_per_layer
    barrier = {"team": n, "flat_counter_ns": flat_ns, "flat_counter_cross_socket_ns": flat_ns_x,
               "hierarchical_ns": hier_ns, "per_token_flat_us": per_tok * flat_ns_x / 1e3,
               "per_token_hier_us": per_tok * hier_ns / 1e3,
               "rule": "a single seq_cst counter serializes one cache-line RFO per arrival (O(n) x line latency); "
                       "use per-CCD/per-node counters then one cross-group stage; spin with PAUSE <= ~2 ms, then "
                       "UMWAIT/TPAUSE (WAITPKG) or futex so idle teams stop stealing GPU-submit cores"}
    A = active_gb * 1e9
    t1 = A / (bw_sock * 1e9)
    msg = tokens * hidden * ar_bytes
    coll = coll_lat_us * 1e-6 + msg / (xsocket_gbs * 1e9)
    sock = None
    if sockets > 1:
        imb = ep_imbalance(sockets, n_experts, topk, tokens)
        t_tp = A / (sockets * bw_sock * 1e9) + layers * coll_per_layer * coll
        a2a = coll_lat_us * 1e-6 + tokens * topk * hidden * ar_bytes / sockets / (xsocket_gbs * 1e9)
        t_ep = (1 - moe_frac) * A / (bw_sock * 1e9) + moe_frac * A * imb / (sockets * bw_sock * 1e9) + layers * 2 * a2a
        best = min((("tp", t_tp), ("ep", t_ep), ("single-socket", t1)), key=lambda kv: kv[1])[0]
        sock = {"single_socket_ms": t1 * 1e3, "tp_ms": t_tp * 1e3, "ep_ms": t_ep * 1e3, "ep_imbalance": imb,
                "dp_ms_per_request": t1 * 1e3, "dp_throughput_x": sockets, "dp_memory_x": sockets,
                "collective_us": coll * 1e6, "best_latency": best,
                "rule": "decode: TP with each expert's intermediate dim split per node (every expert balanced, one "
                        "reduction per MoE layer) beats EP, whose max-loaded socket sets the step; DP replicas only "
                        "for throughput when 2x memory fits"}
    nps_note = None
    if nps > 1:
        nps_note = (f"NPS{nps}: each node owns {bw_sock / nps:.0f} GB/s. Unpartitioned weights with round-robin "
                    f"threads read {(nps - 1) / nps:.0%} of bytes from remote nodes; use NPS>1 only with node-sharded "
                    "weights (first-touch by the owning team or mbind) and one barrier team per node, else NPS1")
    return {"cpu": cpu.name, "sockets": sockets, "workers_per_socket": workers, "reserved_on_socket0": reserved0,
            "smt_rule": smt_rule, "e_core_rule": e_rule, "cores_to_saturate_ddr": cores_needed,
            "socket_ddr_eff_gbs": bw_sock, "ccd": ccd, "barrier": barrier, "sockets_strategy": sock,
            "nps_note": nps_note, "numa_balancing": "disable kernel NUMA balancing (it migrates pinned weight pages)"}


# --------------------------------------------------------------------------------------------------------------
# multimodal-pipe
# ViT FLOPs per image: 2 P params (all dense GEMMs incl. patch embed) + attention 4 P P_ctx d per layer.
# Weight-byte intensity = 2P / b_w FLOP/B, which for P >= 256 is far above any CPU ridge (F/BW ~ 100-250):
# the encoder is compute-bound even at batch 1, so AMX / AVX-512 BF16 matter and DDR bandwidth does not.
# --------------------------------------------------------------------------------------------------------------
def multimodal_pipe(*, width: int, height: int, patch: int, merge: int, temporal: int, channels: int,
                    vit_params_m: float, layers: int, dim: int, window_patches: int, full_layers: int,
                    cpu_tflops: float, cpu_ddr_gbs: float, gpu_tflops: float, pcie: float, llm_hidden: int,
                    images_per_s: float, cache_hit: float, src_mp: float | None, decode_mps: float,
                    pre_mps: float, phys_cores: int, gpus: int, moe_busy_cores: int, gpu_busy_frac: float,
                    vit_threads: int | None, ple_dim: int, ple_layers: int, ple_bytes: float, ple_tokens: int,
                    ple_storage: str, dram_ns: float, ssd_us: float, mlp_depth: int, per_core_gbs: float) -> dict:
    for n, v in (("--width", width), ("--height", height), ("--patch", patch), ("--merge", merge),
                 ("--temporal", temporal), ("--vit-params-m", vit_params_m), ("--layers", layers), ("--dim", dim),
                 ("--cpu-tflops", cpu_tflops), ("--gpu-tflops", gpu_tflops), ("--pcie-gbs", pcie),
                 ("--decode-mps", decode_mps), ("--pre-mps", pre_mps), ("--phys-cores", phys_cores)):
        _req(n, v)
    if not 0.0 <= cache_hit < 1.0:
        raise AdvisorError(f"--cache-hit {cache_hit} must be in [0, 1): the share of images whose vision tokens are "
                           "served from an mm_hash cache.")
    if width < patch or height < patch:
        raise AdvisorError(f"image {width}x{height} is smaller than one {patch}px patch; resize to at least "
                           f"{patch * merge}x{patch * merge} before encoding.")
    gh, gw = height // patch, width // patch
    if gh % merge or gw % merge:
        raise AdvisorError(f"patch grid {gw}x{gh} is not divisible by --merge {merge}; resize to a multiple of "
                           f"{patch * merge} px per side (Qwen2-VL smart_resize does this).")
    P = gh * gw
    tokens = P // (merge * merge)
    K = channels * patch * patch * temporal
    K_amx_bf16 = math.ceil(K / 32) * 32      # TDPBF16PS consumes K in 32-element (64 B) rows
    K_amx_int8 = math.ceil(K / 64) * 64
    params = vit_params_m * 1e6
    ctx = min(P, window_patches) if window_patches else P
    attn = (layers - full_layers) * 4.0 * P * ctx * dim + full_layers * 4.0 * P * P * dim
    flops = 2.0 * P * params + attn
    intensity = 2.0 * P / 2.0  # BF16 weights
    ridge = cpu_tflops * 1e12 / (cpu_ddr_gbs * 1e9)
    t_cpu = flops / (cpu_tflops * 1e12)
    t_gpu = flops / (gpu_tflops * 1e12)
    pix_bytes = width * height * 3.0
    emb_bytes = tokens * llm_hidden * 2.0
    eff_ips = images_per_s * (1.0 - cache_hit)
    mp = src_mp if src_mp else width * height / 1e6
    decode_cores = eff_ips * mp / decode_mps + eff_ips * (width * height / 1e6) / pre_mps
    reserved = 1 + gpus + math.ceil(decode_cores)
    free = phys_cores - reserved - moe_busy_cores
    vit_team = vit_threads if vit_threads else max(0, free)
    cpu_vit_ips = (vit_team / phys_cores) * cpu_tflops * 1e12 / flops if vit_team > 0 else 0.0
    gpu_vit_cost = eff_ips * t_gpu  # fraction of GPU time the encoder would steal from LLM decode
    verdict = []
    if free <= 0:
        verdict.append(f"no free cores: {reserved} reserved (host + {gpus} GPU submit + {math.ceil(decode_cores)} "
                       f"decode/preprocess) + {moe_busy_cores} MoE workers >= {phys_cores}; keep ViT on the GPU and "
                       "cap decode threads")
    elif vit_threads and vit_threads > free:
        verdict.append(f"--vit-threads {vit_threads} oversubscribes the {free} free cores: the ViT team will preempt "
                       "GPU-submit/MoE threads (OpenMP thread explosion); cap it at the free count with a passive wait")
    if cpu_vit_ips >= eff_ips and gpu_busy_frac + gpu_vit_cost > 1.0:
        place = "cpu"
    elif cpu_vit_ips >= eff_ips and gpu_busy_frac >= 0.8:
        place = "cpu"
    else:
        place = "gpu" if gpus else "cpu"
    if place == "cpu" and cpu_vit_ips < eff_ips:
        verdict.append(f"CPU ViT capacity {cpu_vit_ips:.2f} img/s < demand {eff_ips:.2f} img/s: queue grows")
    out = {"grid": [gw, gh], "patches": P, "llm_tokens": tokens, "patch_embed_K": K, "K_pad_amx_bf16": K_amx_bf16,
           "K_pad_amx_int8": K_amx_int8, "gflops_per_image": flops / 1e9, "attn_share": attn / flops,
           "intensity_flop_per_weight_byte": intensity, "cpu_ridge_flop_per_byte": ridge,
           "regime": "compute-bound" if intensity > ridge else "memory-bound",
           "t_cpu_ms": t_cpu * 1e3, "t_gpu_ms": t_gpu * 1e3,
           "pcie_pixels_ms": pix_bytes / (pcie * 1e9) * 1e3, "pcie_embeddings_ms": emb_bytes / (pcie * 1e9) * 1e3,
           "effective_images_per_s": eff_ips, "decode_preprocess_cores": decode_cores, "reserved_cores": reserved,
           "free_cores_for_vit": free, "vit_team": vit_team, "cpu_vit_images_per_s": cpu_vit_ips,
           "gpu_time_fraction_for_vit": gpu_vit_cost, "placement": place, "warnings": verdict,
           "patchify_rule": "stride == kernel: patch embed is a reshape + GEMM [P, K] x [K, D]; pack pixels straight "
                            "into the VNNI A-panel (no im2col buffer) and zero-pad K to the AMX tile multiple"}
    if ple_dim and ple_layers:
        row = ple_dim * ple_layers * ple_bytes
        lines = math.ceil(row / 64)
        if ple_storage == "dram":
            per_tok_noprefetch = dram_ns * 1e-9 + row / (per_core_gbs * 1e9)
            per_tok_prefetch = max(dram_ns * 1e-9 / max(1, mlp_depth), row / (per_core_gbs * 1e9))
        elif ple_storage == "ssd":
            pages = math.ceil(row / 4096)
            per_tok_noprefetch = ssd_us * 1e-6 * pages
            per_tok_prefetch = ssd_us * 1e-6 * pages / max(1, mlp_depth)
        else:
            raise AdvisorError(f"--ple-storage {ple_storage!r} must be dram or ssd.")
        out["ple"] = {"row_bytes": row, "cache_lines": lines, "tokens": ple_tokens,
                      "gather_mb": row * ple_tokens / 1e6,
                      "t_serial_ms": per_tok_noprefetch * ple_tokens * 1e3,
                      "t_prefetched_ms": per_tok_prefetch * ple_tokens * 1e3,
                      "rule": "rows are contiguous: issue _mm_prefetch (DRAM) or madvise/io_uring reads (SSD) for "
                              "token t+d while copying t; at decode the row is one token, so hide it behind the "
                              "previous layer instead"}
    return out


def zmm_over_ymm_gain(cpu: Cpu) -> float | None:
    """int8 dot-product throughput of zmm VNNI over EVEX/VEX-256 VNNI on the same core (1.0 = width buys nothing)."""
    if "avx512_vnni" not in cpu.isa:
        return None
    c512, f512 = path_cost(cpu, "avx512_vnni_int8")
    return (1.0 / 1.0) / (c512 / f512)  # ymm VNNI: 1.0 cycle per 64 MACs per row at base clock


# --------------------------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------------------------
def _fmt(v) -> str:
    if isinstance(v, float):
        if math.isinf(v):
            return "inf"
        return f"{v:.4g}" if abs(v) < 1e5 else f"{v:.3e}"
    return str(v)


def _flatten_row(row: dict, prefix: str = "") -> dict:
    flat = {}
    for k, v in row.items():
        if isinstance(v, dict) and "t_us" in v and "bound" in v:
            flat[f"{prefix}{k}"] = f"{_fmt(v['t_us'])}{v['bound'][0]}"
        elif isinstance(v, dict):
            flat.update(_flatten_row(v, "" if k == "paths" else f"{prefix}{k}."))
        else:
            flat[f"{prefix}{k}"] = v
    return flat


def print_text(obj: dict, indent: int = 0) -> None:
    pad = "  " * indent
    for k, v in obj.items():
        if v is None:
            continue
        if isinstance(v, dict):
            print(f"{pad}{k}:")
            print_text(v, indent + 1)
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            rows = [_flatten_row(r) for r in v]
            cols = list(rows[0].keys())
            print(f"{pad}{k}:" + ("  (path cells: time_us + m=memory-bound / c=compute-bound)"
                                  if any(isinstance(x, str) and x[-1:] in "mc" and x[:-1].replace('.', '').isdigit()
                                         for x in rows[0].values()) else ""))
            widths = [max(len(c), *(len(_fmt(r.get(c, ""))) for r in rows)) for c in cols]
            print(pad + "  " + "  ".join(c.rjust(w) for c, w in zip(cols, widths)))
            for r in rows:
                print(pad + "  " + "  ".join(_fmt(r.get(c, "")).rjust(w) for c, w in zip(cols, widths)))
        elif isinstance(v, list):
            print(f"{pad}{k}: {', '.join(_fmt(x) for x in v) if v else '-'}")
        else:
            print(f"{pad}{k}: {_fmt(v)}")


# --------------------------------------------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------------------------------------------
def _moe_cfg(**kw) -> MoeCfg:
    base = dict(H=7168, I=2048, b_w=4.5 / 8, b_act=2.0, bw_pcie=pcie_gbs(4, 16, 0.8) * 1e9, bw_ddr=345.6e9,
                f_cpu=20e12, f_gpu=400e12, t_db=10e-6)
    base.update(kw)
    return MoeCfg(**base)


def _bisect_marginal(cfg: MoeCfg) -> float:
    lo, hi = 0.0, 1.0
    while cfg.t_b(hi, standalone=False) < cfg.t_a(hi):
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if cfg.t_b(mid, standalone=False) < cfg.t_a(mid):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def self_test() -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    # 1. maddubs saturation trap
    h = maddubs_hazard(0, 255, -128, 127, sign_trick=False)
    check("maddubs u8[0,255] x s8 saturates int16", h["saturates"] and not h["safe"], str(h["max_pair_sum"]))
    h = maddubs_hazard(-127, 127, -127, 127, sign_trick=True)
    check("sign trick safe at +-127", h["safe"], str(h["max_pair_sum"]))
    h = maddubs_hazard(-127, 127, -128, 127, sign_trick=True)
    check("sign trick wraps when w=-128", h["sign_wrap"] and not h["safe"])
    check("Q4 nibble weights safe", maddubs_hazard(-127, 127, -8, 7, sign_trick=True)["safe"])
    try:
        maddubs_hazard(-5, 10, -8, 7, sign_trick=False)
        check("negative u8 activations rejected", False)
    except AdvisorError as e:
        check("negative u8 activations rejected", "+128" in str(e))

    # 2. ISA regime on Sapphire Rapids
    spr = get_cpu("spr")
    r = isa_regime(spr, K=7168, N=2048, w_bits=4.5, dtype="int8", m_list=[1, 2, 4, 8, 64], ddr_eff=0.75,
                   unpack_cpw=1.0, stage_cpw=0.5, s8s8="comp")
    x = r["crossover"]
    check("SPR AMX crossover M* in [2,4]", x and 2 <= x["closed_form_M_star"] <= 4, _fmt(x and x["closed_form_M_star"]))
    check("SPR AMX wins from M=4 with staging", x and x["amx_wins_from_M"] == 4, str(x and x["amx_wins_from_M"]))
    r0 = isa_regime(spr, K=7168, N=2048, w_bits=4.5, dtype="int8", m_list=[1], ddr_eff=0.75, unpack_cpw=0.0,
                    stage_cpw=0.0, s8s8="comp")
    check("prepacked AMX crossover = 2", abs(r0["crossover"]["closed_form_M_star"] - 2.0) < 1e-9)
    check("M=1 Q4 GEMV memory-bound on every SPR path", r["rows"][0]["memory_bound_all"])
    check("M=64 compute path is AMX", r["rows"][-1]["fastest_compute_path"] == "amx_int8")
    rs = isa_regime(get_cpu("rpl"), K=4096, N=4096, w_bits=8.5, dtype="int8", m_list=[1], ddr_eff=0.75,
                    unpack_cpw=1.0, stage_cpw=0.5, s8s8="sign")
    check("AVX-VNNI path present on Raptor Lake, no AMX", "avx_vnni_int8" in rs["paths"] and rs["crossover"] is None)
    check("Zen 4 zmm/ymm gain = 1.0", abs(zmm_over_ymm_gain(get_cpu("zen4-epyc")) - 1.0) < 1e-9)
    check("Zen 5 zmm/ymm gain = 2.0", abs(zmm_over_ymm_gain(get_cpu("zen5-epyc")) - 2.0) < 1e-9)
    check("Cascade Lake zmm gain clipped by license drop", abs(zmm_over_ymm_gain(get_cpu("clx")) - 1.6) < 1e-9)

    # 3. Hybrid MoE law
    cfg = _moe_cfg()
    ms, mb = cfg.marginal_m_star(), _bisect_marginal(cfg)
    check("closed-form M_e* == bisection", abs(ms - mb) / mb < 1e-6, f"{ms:.3f} vs {mb:.3f}")
    check("DeepSeek-V3 PCIe4 x16 M_e* ~ 235", 200 < ms < 260, _fmt(ms))
    same = [_moe_cfg(H=4096, I=1408).marginal_m_star(), _bisect_marginal(_moe_cfg(H=2048, I=768)),
            _bisect_marginal(_moe_cfg(bw_ddr=100e9)), _bisect_marginal(_moe_cfg(bw_ddr=500e9))]
    check("M_e* invariant to H, I and DDR BW", all(abs(s - ms) / ms < 1e-6 for s in same), ", ".join(_fmt(s) for s in same))
    m5 = _moe_cfg(bw_pcie=pcie_gbs(5, 16, 0.8) * 1e9).marginal_m_star()
    check("M_e* halves on PCIe5", abs(m5 / ms - 0.5) < 0.01, _fmt(m5))
    check("CPU ridge below M_e* when DDR > PCIe", cfg.cpu_ridge() < ms)
    sa = cfg.standalone_m_star()
    check("standalone M_e* < marginal M_e*", 0 < sa < ms, _fmt(sa))
    avx2 = _moe_cfg(f_cpu=1.5e12).marginal_m_star()
    check("AVX2-class CPU M_e* ~ 17", 14 < avx2 < 19, _fmt(avx2))
    bar = _moe_cfg(act_path="bar-uncached")
    check("uncached BAR activation read >> pinned", bar.act_time(1) > 50 * cfg.act_time(1))
    c0 = _moe_cfg(t_db=0.0)
    plan = plan_misses(c0, [1] * 60, 0.0, 1)
    frac = len(plan["gpu_dma_experts_tokens"]) / 60
    target = decode_split_fraction(c0)
    check("decode split ~ L/(L+R)", abs(frac - target) < 0.04, f"{frac:.3f} vs {target:.3f}")
    rng = random.Random(7)
    worst = 0.0
    for _ in range(25):
        n = rng.randint(3, 10)
        toks = [rng.choice([1, 1, 2, 3, 5, 8, 20, 64, 300]) for _ in range(n)]
        busy = rng.choice([0.0, 500e-6, 3e-3])
        g = plan_misses(cfg, toks, busy, max(toks))["makespan_us"]
        best = math.inf
        for mask in range(1 << n):
            sel = {i for i in range(n) if mask >> i & 1}
            dma = sum(cfg.B_e / cfg.bw_pcie for i in range(n) if i not in sel)
            gc = sum(6.0 * toks[i] * cfg.H * cfg.I / cfg.f_gpu for i in range(n) if i not in sel)
            tc = (cfg.t_db + cfg.act_time(max(toks)) + sum(cfg.t_b(toks[i], False) for i in sel)) if sel else 0.0
            best = min(best, max(max(busy, dma) + gc, tc))
        worst = max(worst, g * 1e-6 / best - 1.0)
    check("greedy planner within 5% of brute force", worst <= 0.05, f"worst {worst:.2%}")

    # 4. NUMA plan
    p = numa_plan(spr, sockets=1, nps=1, gpus=1, use_smt=False, chunking="dynamic", ddr_eff=0.75, per_core_gbs=None,
                  ccd_gbs=None, lat_intra_ns=20, lat_cross_ns=80, lat_socket_ns=180, barriers_per_layer=4, layers=61,
                  active_gb=20.8, hidden=7168, tokens=1, xsocket_gbs=60, coll_lat_us=5, coll_per_layer=2, topk=8,
                  n_experts=256, moe_frac=0.85, ar_bytes=4)
    check("SPR + 1 GPU: 54 workers, 2 reserved", p["workers_per_socket"] == [54] and p["reserved_on_socket0"] == 2)
    z = numa_plan(get_cpu("zen4-epyc"), sockets=2, nps=1, gpus=0, use_smt=False, chunking="dynamic", ddr_eff=0.75,
                  per_core_gbs=None, ccd_gbs=None, lat_intra_ns=20, lat_cross_ns=80, lat_socket_ns=180,
                  barriers_per_layer=4, layers=61, active_gb=20.8, hidden=7168, tokens=1, xsocket_gbs=60,
                  coll_lat_us=5, coll_per_layer=2, topk=8, n_experts=256, moe_frac=0.85, ar_bytes=4)
    check("Genoa needs 6 CCDs to saturate DDR", z["ccd"]["ccds_needed_to_saturate_ddr"] == 6)
    check("hierarchical barrier < flat", z["barrier"]["hierarchical_ns"] < z["barrier"]["flat_counter_ns"])
    check("EP imbalance 2 sockets top-8 ~ 1.27", abs(z["sockets_strategy"]["ep_imbalance"] - 1.273) < 0.01,
          _fmt(z["sockets_strategy"]["ep_imbalance"]))
    check("2-socket decode: TP beats EP", z["sockets_strategy"]["best_latency"] == "tp")
    mc = ep_imbalance(2, 256, 8, 3)
    check("EP imbalance shrinks with more tokens", 1.0 < mc < 1.27, _fmt(mc))
    r_ = numa_plan(get_cpu("rpl"), sockets=1, nps=1, gpus=1, use_smt=False, chunking="static", ddr_eff=0.75,
                   per_core_gbs=None, ccd_gbs=None, lat_intra_ns=20, lat_cross_ns=80, lat_socket_ns=180,
                   barriers_per_layer=4, layers=32, active_gb=4, hidden=4096, tokens=1, xsocket_gbs=60,
                   coll_lat_us=5, coll_per_layer=2, topk=8, n_experts=64, moe_frac=0.85, ar_bytes=4)
    check("Raptor Lake decode: E-cores add no bandwidth", not r_["e_core_rule"]["include_in_decode_team"])
    try:
        numa_plan(get_cpu("rpl"), sockets=1, nps=1, gpus=8, use_smt=False, chunking="static", ddr_eff=0.75,
                  per_core_gbs=None, ccd_gbs=None, lat_intra_ns=20, lat_cross_ns=80, lat_socket_ns=180,
                  barriers_per_layer=4, layers=32, active_gb=4, hidden=4096, tokens=1, xsocket_gbs=60, coll_lat_us=5,
                  coll_per_layer=2, topk=8, n_experts=64, moe_frac=0.85, ar_bytes=4)
        check("too many reserved cores rejected", False)
    except AdvisorError as e:
        check("too many reserved cores rejected", "--gpus" in str(e))

    # 5. Multimodal
    mm_kw = dict(width=1024, height=1024, patch=14, merge=1, temporal=1, channels=3, vit_params_m=400, layers=27,
                 dim=1152, window_patches=0, full_layers=0, cpu_tflops=30, cpu_ddr_gbs=230, gpu_tflops=300, pcie=25,
                 llm_hidden=3584, images_per_s=1, cache_hit=0.0, src_mp=None, decode_mps=100, pre_mps=200,
                 phys_cores=56, gpus=1, moe_busy_cores=0, gpu_busy_frac=0.5, vit_threads=None, ple_dim=0,
                 ple_layers=0, ple_bytes=2, ple_tokens=1, ple_storage="dram", dram_ns=100, ssd_us=80, mlp_depth=10,
                 per_core_gbs=12)
    mm = multimodal_pipe(**mm_kw)
    check("1024^2 @ p14 -> 73^2 = 5329 patches", mm["patches"] == 5329)
    check("patch K 588 -> AMX pad 608", mm["patch_embed_K"] == 588 and mm["K_pad_amx_bf16"] == 608)
    check("ViT compute-bound at batch 1", mm["regime"] == "compute-bound")
    q = multimodal_pipe(**{**mm_kw, "width": 1008, "height": 1008, "merge": 2, "temporal": 2})
    check("Qwen2-VL temporal K 1176 -> 1184", q["patch_embed_K"] == 1176 and q["K_pad_amx_bf16"] == 1184)
    check("Qwen2-VL 1008^2 -> 1296 LLM tokens", q["llm_tokens"] == 1296)
    s = multimodal_pipe(**{**mm_kw, "moe_busy_cores": 52, "vit_threads": 16})
    check("oversubscribed ViT team flagged", any("oversubscribes" in w or "no free" in w for w in s["warnings"]))
    pl = multimodal_pipe(**{**mm_kw, "ple_dim": 256, "ple_layers": 35, "ple_tokens": 1024})
    check("PLE prefetch beats serial gather", pl["ple"]["t_prefetched_ms"] < pl["ple"]["t_serial_ms"])
    try:
        multimodal_pipe(**{**mm_kw, "merge": 2})
        check("odd grid with merge 2 rejected", False)
    except AdvisorError as e:
        check("odd grid with merge 2 rejected", "multiple of 28" in str(e))
    try:
        get_cpu("m3max")
        check("unknown preset rejected", False)
    except AdvisorError as e:
        check("unknown preset rejected", "spr" in str(e))

    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' (' + detail + ')') if detail else ''}")
    print(f"{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="x86_cpu_moe_and_numa_advisor.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="emit JSON")
    ap.add_argument("--self-test", action="store_true", help="run built-in checks and exit")
    sub = ap.add_subparsers(dest="cmd")

    def cpu_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--cpu", default="spr", help=f"preset: {', '.join(sorted(CPUS))}")
        p.add_argument("--cores", type=int, help="override physical (P-)cores per socket")
        p.add_argument("--ddr-gbs", type=float, help="override theoretical DDR GB/s per socket")
        p.add_argument("--ddr-eff", type=float, default=0.75, help="achievable fraction of DDR GB/s (STREAM-read)")

    p = sub.add_parser("isa-regime", help="AVX2 / AVX-VNNI / AVX-512 / AMX cost vs M and the AMX crossover")
    cpu_args(p)
    p.add_argument("--ghz", type=float, help="override sustained all-core GHz")
    p.add_argument("--K", type=int, default=7168, help="reduction dim (hidden size for gate/up)")
    p.add_argument("--N", type=int, default=2048, help="output dim (expert intermediate size)")
    p.add_argument("--w-bits", type=float, default=4.5, help="stored bits per weight incl. scales")
    p.add_argument("--dtype", default="int8", choices=["int8", "bf16"], help="compute dtype after dequant")
    p.add_argument("--m", default="1,2,3,4,5,8,16,32,64,256", help="rows (tokens per expert) to evaluate")
    p.add_argument("--unpack-cpw", type=float, default=1.0, help="cycles per 64 weights to dequant (0 = prepacked)")
    p.add_argument("--stage-cpw", type=float, default=0.5, help="cycles per 64 weights to store an AMX VNNI panel")
    p.add_argument("--s8s8", default="comp", choices=["comp", "sign", "native"],
                   help="s8 x s8 on u8 x s8 hardware: +128 compensation, sign trick, or native vpdpbssd")
    p.add_argument("--act-min", type=int); p.add_argument("--act-max", type=int)
    p.add_argument("--w-min", type=int); p.add_argument("--w-max", type=int)
    p.add_argument("--sign-trick", action="store_true", help="hazard check assumes the vpsignb trick")

    p = sub.add_parser("hybrid-moe", help="GPU+CPU: PCIe weight DMA vs in-place CPU expert compute")
    p.add_argument("--hidden", type=int, default=7168); p.add_argument("--inter", type=int, default=2048)
    p.add_argument("--w-bits", type=float, default=4.5); p.add_argument("--act-bytes", type=float, default=2.0)
    p.add_argument("--pcie-gen", type=int, default=4); p.add_argument("--pcie-lanes", type=int, default=16)
    p.add_argument("--pcie-eff", type=float, default=0.8); p.add_argument("--pcie-gbs", type=float,
                                                                          help="measured pinned H2D GB/s (overrides gen/lanes)")
    p.add_argument("--ddr-channels", type=int, default=8); p.add_argument("--ddr-mts", type=int, default=4800)
    p.add_argument("--ddr-eff", type=float, default=0.75); p.add_argument("--ddr-gbs", type=float,
                                                                          help="measured CPU-pool expert read GB/s")
    p.add_argument("--cpu-tflops", type=float, default=20.0, help="sustained CPU expert-kernel TOPS (AMX ~20-40, AVX2 ~1-2)")
    p.add_argument("--gpu-tflops", type=float, default=400.0)
    p.add_argument("--doorbell-us", type=float, default=10.0, help="CPU<->GPU signal round trip")
    p.add_argument("--act-path", default="pinned", choices=["pinned", "bar-uncached", "bar-stream"])
    p.add_argument("--me", default="1,2,4,8,16,32,64,128,256,512", help="tokens per missed expert to tabulate")
    p.add_argument("--miss-tokens", default="", help="plan one step: tokens routed to each missed expert, e.g. 1,1,3,9,40")
    p.add_argument("--gpu-busy-us", type=float, default=0.0, help="GPU hot/shared-expert time the DMA can hide behind")
    p.add_argument("--batch-tokens", type=int, help="tokens whose activations cross the link (default max miss)")

    p = sub.add_parser("numa-plan", help="worker placement, CCD span, barrier, TP vs EP vs DP across sockets")
    cpu_args(p)
    p.add_argument("--sockets", type=int, default=1); p.add_argument("--nps", type=int, default=1)
    p.add_argument("--gpus", type=int, default=0, help="GPUs whose submit threads need a dedicated core")
    p.add_argument("--use-smt", action="store_true"); p.add_argument("--chunking", default="dynamic", choices=["static", "dynamic"])
    p.add_argument("--per-core-gbs", type=float); p.add_argument("--ccd-gbs", type=float)
    p.add_argument("--lat-intra-ns", type=float, default=20.0, help="cache-line transfer inside one L3/CCD")
    p.add_argument("--lat-cross-ns", type=float, default=80.0, help="cache-line transfer across CCDs/mesh")
    p.add_argument("--lat-socket-ns", type=float, default=180.0, help="cache-line transfer across sockets")
    p.add_argument("--barriers-per-layer", type=int, default=4); p.add_argument("--layers", type=int, default=61)
    p.add_argument("--active-gb", type=float, default=20.8, help="weight bytes read per decode token (GB)")
    p.add_argument("--hidden", type=int, default=7168); p.add_argument("--tokens", type=int, default=1)
    p.add_argument("--xsocket-gbs", type=float, default=60.0); p.add_argument("--collective-lat-us", type=float, default=5.0)
    p.add_argument("--coll-per-layer", type=int, default=2); p.add_argument("--ar-bytes", type=float, default=4.0)
    p.add_argument("--topk", type=int, default=8); p.add_argument("--n-experts", type=int, default=256)
    p.add_argument("--moe-frac", type=float, default=0.85)

    p = sub.add_parser("multimodal-pipe", help="ViT regime, CPU vs GPU encoder, decode cores, PLE gather")
    p.add_argument("--width", type=int, default=1008); p.add_argument("--height", type=int, default=1008)
    p.add_argument("--patch", type=int, default=14); p.add_argument("--merge", type=int, default=2)
    p.add_argument("--temporal", type=int, default=2); p.add_argument("--channels", type=int, default=3)
    p.add_argument("--vit-params-m", type=float, default=675.0); p.add_argument("--layers", type=int, default=32)
    p.add_argument("--dim", type=int, default=1280); p.add_argument("--window-patches", type=int, default=0)
    p.add_argument("--full-layers", type=int, default=0, help="layers with full attention when windowed")
    p.add_argument("--cpu-tflops", type=float, default=30.0, help="sustained AMX-BF16 TFLOPS")
    p.add_argument("--avx512-tflops", type=float, default=8.0); p.add_argument("--avx2-tflops", type=float, default=2.0)
    p.add_argument("--cpu-ddr-gbs", type=float, default=230.0); p.add_argument("--gpu-tflops", type=float, default=300.0)
    p.add_argument("--pcie-gbs", type=float, default=25.0); p.add_argument("--llm-hidden", type=int, default=3584)
    p.add_argument("--images-per-s", type=float, default=1.0); p.add_argument("--cache-hit", type=float, default=0.0)
    p.add_argument("--src-mp", type=float, help="source image megapixels before resize")
    p.add_argument("--decode-mps", type=float, default=100.0, help="JPEG decode MP/s per core (libjpeg-turbo SIMD)")
    p.add_argument("--pre-mps", type=float, default=200.0, help="resize+normalize MP/s per core")
    p.add_argument("--phys-cores", type=int, default=56); p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--moe-busy-cores", type=int, default=0); p.add_argument("--gpu-busy-frac", type=float, default=0.5)
    p.add_argument("--vit-threads", type=int)
    p.add_argument("--ple-dim", type=int, default=0); p.add_argument("--ple-layers", type=int, default=0)
    p.add_argument("--ple-bytes", type=float, default=2.0); p.add_argument("--ple-tokens", type=int, default=1024)
    p.add_argument("--ple-storage", default="dram", choices=["dram", "ssd"])
    p.add_argument("--dram-ns", type=float, default=100.0); p.add_argument("--ssd-us", type=float, default=80.0)
    p.add_argument("--mlp-depth", type=int, default=10, help="outstanding prefetches per gather thread")
    p.add_argument("--per-core-gbs", type=float, default=12.0)
    for sp in sub.choices.values():
        sp.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="emit JSON")
    return ap


def run(args: argparse.Namespace) -> dict:
    if args.cmd == "isa-regime":
        cpu = get_cpu(args.cpu)
        out = isa_regime(cpu, K=args.K, N=args.N, w_bits=args.w_bits, dtype=args.dtype, m_list=_int_list("--m", args.m),
                         ddr_eff=args.ddr_eff, unpack_cpw=args.unpack_cpw, stage_cpw=args.stage_cpw, s8s8=args.s8s8,
                         cores=args.cores, ghz=args.ghz, ddr_gbs=args.ddr_gbs)
        out["zmm_over_ymm_int8_gain"] = zmm_over_ymm_gain(cpu)
        hz = (args.act_min, args.act_max, args.w_min, args.w_max)
        if any(v is not None for v in hz):
            if any(v is None for v in hz):
                raise AdvisorError("the maddubs hazard check needs all of --act-min --act-max --w-min --w-max.")
            out["maddubs_hazard"] = maddubs_hazard(*hz, sign_trick=args.sign_trick)
        return out
    if args.cmd == "hybrid-moe":
        bw_p = (args.pcie_gbs if args.pcie_gbs else pcie_gbs(args.pcie_gen, args.pcie_lanes, args.pcie_eff)) * 1e9
        bw_d = (args.ddr_gbs if args.ddr_gbs else args.ddr_channels * args.ddr_mts * 8 / 1000 * args.ddr_eff) * 1e9
        cfg = MoeCfg(H=args.hidden, I=args.inter, b_w=args.w_bits / 8.0, b_act=args.act_bytes, bw_pcie=bw_p,
                     bw_ddr=bw_d, f_cpu=args.cpu_tflops * 1e12, f_gpu=args.gpu_tflops * 1e12,
                     t_db=args.doorbell_us * 1e-6, act_path=args.act_path)
        miss = _int_list("--miss-tokens", args.miss_tokens) if args.miss_tokens else None
        return hybrid_moe(cfg, _int_list("--me", args.me), miss, args.gpu_busy_us, args.batch_tokens)
    if args.cmd == "numa-plan":
        return numa_plan(get_cpu(args.cpu), sockets=args.sockets, nps=args.nps, gpus=args.gpus, use_smt=args.use_smt,
                         chunking=args.chunking, ddr_eff=args.ddr_eff, per_core_gbs=args.per_core_gbs,
                         ccd_gbs=args.ccd_gbs, lat_intra_ns=args.lat_intra_ns, lat_cross_ns=args.lat_cross_ns,
                         lat_socket_ns=args.lat_socket_ns, barriers_per_layer=args.barriers_per_layer,
                         layers=args.layers, active_gb=args.active_gb, hidden=args.hidden, tokens=args.tokens,
                         xsocket_gbs=args.xsocket_gbs, coll_lat_us=args.collective_lat_us,
                         coll_per_layer=args.coll_per_layer, topk=args.topk, n_experts=args.n_experts,
                         moe_frac=args.moe_frac, ar_bytes=args.ar_bytes, cores=args.cores, ddr_gbs=args.ddr_gbs)
    if args.cmd == "multimodal-pipe":
        out = multimodal_pipe(width=args.width, height=args.height, patch=args.patch, merge=args.merge,
                              temporal=args.temporal, channels=args.channels, vit_params_m=args.vit_params_m,
                              layers=args.layers, dim=args.dim, window_patches=args.window_patches,
                              full_layers=args.full_layers, cpu_tflops=args.cpu_tflops, cpu_ddr_gbs=args.cpu_ddr_gbs,
                              gpu_tflops=args.gpu_tflops, pcie=args.pcie_gbs, llm_hidden=args.llm_hidden,
                              images_per_s=args.images_per_s, cache_hit=args.cache_hit, src_mp=args.src_mp,
                              decode_mps=args.decode_mps, pre_mps=args.pre_mps, phys_cores=args.phys_cores,
                              gpus=args.gpus, moe_busy_cores=args.moe_busy_cores, gpu_busy_frac=args.gpu_busy_frac,
                              vit_threads=args.vit_threads, ple_dim=args.ple_dim, ple_layers=args.ple_layers,
                              ple_bytes=args.ple_bytes, ple_tokens=args.ple_tokens, ple_storage=args.ple_storage,
                              dram_ns=args.dram_ns, ssd_us=args.ssd_us, mlp_depth=args.mlp_depth,
                              per_core_gbs=args.per_core_gbs)
        g = out["gflops_per_image"] * 1e9
        _req("--avx512-tflops", args.avx512_tflops); _req("--avx2-tflops", args.avx2_tflops)
        out["t_cpu_avx512_bf16_ms"] = g / (args.avx512_tflops * 1e12) * 1e3
        out["t_cpu_avx2_fp32_ms"] = g / (args.avx2_tflops * 1e12) * 1e3
        return out
    raise AdvisorError("no subcommand given: choose isa-regime, hybrid-moe, numa-plan or multimodal-pipe "
                       "(or pass --self-test).")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    try:
        out = run(args)
    except AdvisorError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(out, indent=2, default=lambda o: None if isinstance(o, float) and math.isinf(o) else str(o)))
    else:
        print_text(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
