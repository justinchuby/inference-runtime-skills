#!/usr/bin/env python3
"""Auto-detect host hardware, UMA memory quadrant, and recommended skill load order.

Stdlib-only diagnostic router for `inference-runtime-skills`. Probes CPU ISA/topology,
NVIDIA CUDA (`nvidia-smi`), Apple Silicon Metal (`sysctl`), AMD ROCm (`rocminfo`),
Vulkan (`vulkaninfo`), and NPU runtime hints—or evaluates deterministic `--simulate`
profiles—and emits the exact `skills/common/*` + `skills/platforms/*` execution plan.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Sequence

SYMPTOM_TO_COMMON_SKILLS: dict[str, list[str]] = {
    "auto": [
        "skills/common/m-regime-matmul-and-quant-ladders/SKILL.md",
        "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md",
        "skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md",
        "skills/common/five-gate-verification-and-negative-results/SKILL.md",
    ],
    "bw": [
        "skills/common/m-regime-matmul-and-quant-ladders/SKILL.md",
        "skills/common/kv-quantization-and-tail-accuracy/SKILL.md",
        "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md",
        "skills/common/adaptive-speculative-decoding/SKILL.md",
    ],
    "launch": [
        "skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md",
        "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md",
    ],
    "compute": [
        "skills/common/m-regime-matmul-and-quant-ladders/SKILL.md",
        "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md",
        "skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md",
    ],
    "capacity": [
        "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md",
        "skills/common/kv-quantization-and-tail-accuracy/SKILL.md",
        "skills/common/moe-routing-and-out-of-core-streaming/SKILL.md",
        "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md",
    ],
    "cold-start": [
        "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md",
        "skills/common/determinism-batch-invariance-and-autotuning/SKILL.md",
    ],
    "speculative": [
        "skills/common/adaptive-speculative-decoding/SKILL.md",
        "skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md",
        "skills/common/determinism-batch-invariance-and-autotuning/SKILL.md",
    ],
    "moe": [
        "skills/common/moe-routing-and-out-of-core-streaming/SKILL.md",
        "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md",
        "skills/common/m-regime-matmul-and-quant-ladders/SKILL.md",
    ],
    "hybrid": [
        "skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md",
        "skills/common/radix-kv-prefix-and-split-kv/SKILL.md"
        if False
        else "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md",
    ],
    "kv-quant": [
        "skills/common/kv-quantization-and-tail-accuracy/SKILL.md",
        "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md",
    ],
    "attention": [
        "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md",
        "skills/common/kv-quantization-and-tail-accuracy/SKILL.md",
    ],
    "determinism": [
        "skills/common/determinism-batch-invariance-and-autotuning/SKILL.md",
        "skills/common/five-gate-verification-and-negative-results/SKILL.md",
    ],
    "tp": [
        "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md",
        "skills/common/moe-routing-and-out-of-core-streaming/SKILL.md",
    ],
    "memory-arbiter": [
        "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md",
        "skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md",
    ],
    "io-streaming": [
        "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md",
        "skills/common/moe-routing-and-out-of-core-streaming/SKILL.md",
    ],
    "multi-agent": [
        "skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md",
        "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md",
        "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md",
    ],
    "tool-wait": [
        "skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md",
        "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md",
    ],
    "multi-model": [
        "skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md",
        "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md",
    ],
    "lora-skew": [
        "skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md",
        "skills/common/m-regime-matmul-and-quant-ladders/SKILL.md",
    ],
    "multi-tenant-leak": [
        "skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md",
        "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md",
    ],
    "multimodal": [
        "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md",
        "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md",
        "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md",
    ],
    "vlm": [
        "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md",
        "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md",
    ],
    "vision": [
        "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md",
        "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md",
    ],
    "audio": [
        "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md",
        "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md",
    ],
    "omni": [
        "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md",
        "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md",
        "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md",
    ],
    "tts": [
        "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md",
        "skills/common/adaptive-speculative-decoding/SKILL.md",
    ],
    "ple": [
        "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md",
        "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md",
    ],
    "accuracy": [
        "skills/common/new-model-bring-up-and-golden-parity/SKILL.md",
        "skills/common/positional-encoding-and-numerical-stability/SKILL.md",
        "skills/common/five-gate-verification-and-negative-results/SKILL.md",
        "skills/common/kv-quantization-and-tail-accuracy/SKILL.md",
        "skills/common/determinism-batch-invariance-and-autotuning/SKILL.md",
    ],
    "bring-up": [
        "skills/common/new-model-bring-up-and-golden-parity/SKILL.md",
        "skills/common/positional-encoding-and-numerical-stability/SKILL.md",
        "skills/common/tokenizer-template-and-streaming-text-io/SKILL.md",
    ],
    "parity": [
        "skills/common/new-model-bring-up-and-golden-parity/SKILL.md",
        "skills/common/positional-encoding-and-numerical-stability/SKILL.md",
        "skills/common/tokenizer-template-and-streaming-text-io/SKILL.md",
    ],
    "tokenizer": [
        "skills/common/tokenizer-template-and-streaming-text-io/SKILL.md",
        "skills/common/constrained-decoding-and-logit-processors/SKILL.md",
    ],
    "text-io": [
        "skills/common/tokenizer-template-and-streaming-text-io/SKILL.md",
        "skills/common/constrained-decoding-and-logit-processors/SKILL.md",
    ],
    "template": [
        "skills/common/tokenizer-template-and-streaming-text-io/SKILL.md",
        "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md",
    ],
    "rope": [
        "skills/common/positional-encoding-and-numerical-stability/SKILL.md",
        "skills/common/kv-quantization-and-tail-accuracy/SKILL.md",
    ],
    "numerics": [
        "skills/common/positional-encoding-and-numerical-stability/SKILL.md",
        "skills/common/determinism-batch-invariance-and-autotuning/SKILL.md",
    ],
    "calibration": [
        "skills/common/offline-quantization-and-calibration/SKILL.md",
        "skills/common/m-regime-matmul-and-quant-ladders/SKILL.md",
    ],
    "quantize": [
        "skills/common/offline-quantization-and-calibration/SKILL.md",
        "skills/common/m-regime-matmul-and-quant-ladders/SKILL.md",
    ],
    "serving": [
        "skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md",
        "skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md",
    ],
    "admission": [
        "skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md",
        "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md",
    ],
    "disconnect": [
        "skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md",
        "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md",
    ],
    "pd-disagg": [
        "skills/common/cluster-pd-and-epd-disaggregation/SKILL.md",
        "skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md",
    ],
    "epd": [
        "skills/common/cluster-pd-and-epd-disaggregation/SKILL.md",
        "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md",
    ],
    "grammar": [
        "skills/common/constrained-decoding-and-logit-processors/SKILL.md",
        "skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md",
    ],
    "structured-output": [
        "skills/common/constrained-decoding-and-logit-processors/SKILL.md",
        "skills/common/tokenizer-template-and-streaming-text-io/SKILL.md",
    ],
    "embedding": [
        "skills/common/embedding-rerank-and-pooling-serving/SKILL.md",
        "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md",
    ],
    "rerank": [
        "skills/common/embedding-rerank-and-pooling-serving/SKILL.md",
        "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md",
    ],
    "sustained-edge": [
        "skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md",
        "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md",
    ],
    "thermal": [
        "skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md",
        "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md",
    ],
    "untrusted-loader": [
        "skills/common/new-model-bring-up-and-golden-parity/SKILL.md",
        "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md",
    ],
}


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    cpu_brand: str
    logical_cores: int
    accelerator_track: str  # cuda-nvidia | apple-silicon-metal | amd-rocm-hip | vulkan-intel-xpu-webgpu | mobile-npu-arm-cpu | x86-cpu
    accelerator_detail: str
    uma_quadrant: str  # Discrete | Q1-Apple-UMA | Q2-Coherent-iGPU-UMA | Q3-NonCoherent-Tegra-UMA | Q4-Mobile-Hetero-UMA
    x86_isa_flags: list[str] = field(default_factory=list)
    numa_nodes: int = 1
    llc_ccd_groups: int = 1
    hybrid_pe_cores: bool = False
    key_warnings: list[str] = field(default_factory=list)
    recommended_common_skills: list[str] = field(default_factory=list)
    recommended_platform_skills: list[str] = field(default_factory=list)
    recommended_composites: list[str] = field(default_factory=list)


def _run_probe(cmd: list[str], timeout: float = 3.0) -> str:
    exe = shutil.which(cmd[0])
    if not exe:
        return ""
    try:
        proc = subprocess.run(
            [exe, *cmd[1:]],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return (proc.stdout or "").strip() if proc.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _probe_x86_cpu_topology(os_name: str, arch: str, cpu_brand: str) -> tuple[list[str], int, int, bool]:
    """Probe x86-64 ISA flags (AVX2/VNNI/AVX-512/AMX), NUMA nodes, LLC/CCD groups, and hybrid P/E cores."""
    arch_low = arch.lower()
    if "x86" not in arch_low and "amd64" not in arch_low:
        return [], 1, 1, False

    wanted_flags = (
        "avx2",
        "avx_vnni",
        "avx512f",
        "avx512_vnni",
        "avx512_bf16",
        "avx512_vbmi",
        "avx512_vbmi2",
        "amx_tile",
        "amx_int8",
        "amx_bf16",
    )
    found: set[str] = set()
    numa_nodes = 1
    llc_groups = 1
    hybrid_pe = False

    if os_name == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                cpuinfo = fh.read().lower()
            tokens = set(re.findall(r"[a-z0-9_]+", cpuinfo))
            for f in wanted_flags:
                if f in tokens:
                    found.add(f)
        except OSError:
            pass
        try:
            node_dirs = [d for d in os.listdir("/sys/devices/system/node") if re.fullmatch(r"node\d+", d)]
            if node_dirs:
                numa_nodes = len(node_dirs)
        except OSError:
            pass
        try:
            l3_sets: set[str] = set()
            cpu_root = "/sys/devices/system/cpu"
            for entry in os.listdir(cpu_root):
                if not re.fullmatch(r"cpu\d+", entry):
                    continue
                l3_path = os.path.join(cpu_root, entry, "cache", "index3", "shared_cpu_list")
                if os.path.isfile(l3_path):
                    with open(l3_path, encoding="utf-8", errors="replace") as fh:
                        l3_sets.add(fh.read().strip())
            if l3_sets:
                llc_groups = len(l3_sets)
        except OSError:
            pass
        hybrid_pe = os.path.isdir("/sys/devices/cpu_atom") and os.path.isdir("/sys/devices/cpu_core")
    elif os_name == "Windows":
        brand_low = cpu_brand.lower()
        if any(k in brand_low for k in ("xeon", "epyc", "ryzen", "core", "intel", "amd")):
            found.add("avx2")
        if any(k in brand_low for k in ("12th", "13th", "14th", "core ultra")):
            hybrid_pe = True
            found.add("avx_vnni")

    return sorted(found), max(1, numa_nodes), max(1, llc_groups), hybrid_pe


def build_recommendations(
    os_name: str,
    arch: str,
    cpu_brand: str,
    logical_cores: int,
    gpu_names: list[str],
    compute_caps: list[str],
    rocm_archs: list[str],
    has_npu_hint: bool,
    symptom: str,
    x86_isa_flags: list[str] | None = None,
    numa_nodes: int = 1,
    llc_ccd_groups: int = 1,
    hybrid_pe_cores: bool = False,
) -> HardwareProfile:
    warnings: list[str] = []
    plat_skills: list[str] = []
    composites: list[str] = []
    isa_flags = sorted(set(x86_isa_flags or []))

    arch_low = arch.lower()
    os_low = os_name.lower()
    is_x86_host = ("x86" in arch_low) or ("amd64" in arch_low)
    joined_gpus = ", ".join(gpu_names)
    joined_gpus_low = joined_gpus.lower()

    # 1. Apple Silicon Metal
    if os_low == "darwin" and ("arm" in arch_low or "aarch64" in arch_low):
        track = "apple-silicon-metal"
        uma = "Q1-Apple-UMA"
        detail = cpu_brand or "Apple Silicon GPU (Metal)"
        plat_skills = [
            "skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md",
            "skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md",
        ]
        warnings.append("Shard MTLResidencySet into <= 32 sets (never thousands of per-buffer sets; 56.3x regression at 300+ GB).")
        if "m5" in detail.lower() or "m6" in detail.lower():
            warnings.append("M5+ (applegpu_g17+): enable Metal 4 MPP/NAX tensor ops for prefill and qmv_nax for M in [3,16].")
        else:
            warnings.append("M1/M2 (g13/g14) lack Dynamic Caching: enforce strict loop-unroll & register-spill diet.")
        composites = ["SVH-VCA", "Elastic-Quadrant-VMM", "Fused-TQ4-DP4A"]

    # 2. NVIDIA CUDA
    elif gpu_names and any(
        cap or any(k in joined_gpus_low for k in ("nvidia", "geforce", "rtx", "tesla", "a100", "h100", "b200", "thor", "orin", "gb10", "spark"))
        for cap in (compute_caps or [""])
    ):
        track = "cuda-nvidia"
        detail = f"{joined_gpus} (CC: {','.join(compute_caps) or 'unknown'})"
        plat_skills = [
            "skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md",
            "skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md",
        ]
        if len(gpu_names) > 1 or symptom == "tp":
            plat_skills.append("skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md")

        if any(k in joined_gpus_low for k in ("orin", "thor", "tegra", "jetson")):
            uma = "Q3-NonCoherent-Tegra-UMA"
            warnings.append("Jetson Orin/Thor UMA: never attach multi-pass `ncu` to a full-model server (OS hang); use cudaMalloc + fread + <16KB pinned metadata.")
        elif any(k in joined_gpus_low for k in ("gb10", "spark", "grace")):
            uma = "Q2-Coherent-iGPU-UMA"
            warnings.append("DGX/RTX Spark (SM121 UMA): disable host mmap double-allocation; isolate <16KB metadata from cudaMallocAsync.")
        else:
            uma = "Discrete"

        for cc in compute_caps:
            if cc.startswith(("12.", "120", "121")):
                warnings.append(f"Compute Capability {cc} (SM120/121): NO TMEM and NO tcgen05 UMMA -- route to register mma.sync.aligned.block_scale.")
                if any(k in joined_gpus_low for k in ("geforce", "rtx 50", "laptop")):
                    warnings.append("Consumer GeForce Blackwell halves FP32-accumulate throughput: gate FP16-acc via NVML PCI-bus check + numerical guard.")
            elif cc.startswith(("10.", "11.", "100", "103", "110")):
                warnings.append(f"Compute Capability {cc} (SM100/110): use tcgen05 + TMEM, enforce >=2KB TMA row boxes, and pass -DCUTLASS_ENABLE_GDC_FOR_SM100=1.")
        if "aarch64" in arch_low or "arm64" in arch_low:
            warnings.append("ARM64 ptxas ASLR hazard: wrap nvcc builds in `setarch $(uname -m) -R` for deterministic register allocation.")
        composites = ["CAPE-Spec", "ZeroClone-HybridRadix", "PC-PMML", "SVH-VCA"]

    # 3. AMD ROCm / HIP
    elif rocm_archs or any(k in joined_gpus_low for k in ("radeon", "instinct", "mi300", "mi325", "strix")):
        track = "amd-rocm-hip"
        detail = f"{joined_gpus or 'AMD GPU'} ({','.join(rocm_archs) or 'ROCm/Vulkan'})"
        is_apu = any(k in joined_gpus_low for k in ("strix", "ryzen ai", "radeon 890m", "radeon 8060s")) or any(
            g in ("gfx1150", "gfx1151") for g in rocm_archs
        )
        uma = "Q2-Coherent-iGPU-UMA" if is_apu else "Discrete"
        plat_skills = [
            "skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md",
            "skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md",
        ]
        if is_apu:
            warnings.append("AMD Strix Halo / APU UMA (Q2): disable GGUF/weight host mmap to prevent 2x RAM double-allocation.")
        warnings.append("Enforce 0 VGPR spills (-Rpass-analysis=kernel-resource-usage) and guard BF16 WMMA 1-ULP drift on hybrid recurrent states.")
        composites = ["PC-PMML", "Elastic-Quadrant-VMM", "TS-SWC"]

    # 4. Intel XPU / Arc / Vulkan
    elif any(k in joined_gpus_low for k in ("intel", "arc", "uhd", "xe")):
        track = "vulkan-intel-xpu-webgpu"
        detail = joined_gpus
        is_igpu = not any(k in joined_gpus_low for k in ("b580", "b570", "a770", "a750"))
        uma = "Q2-Coherent-iGPU-UMA" if is_igpu else "Discrete"
        plat_skills = [
            "skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md",
            "skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md",
        ]
        if has_npu_hint:
            plat_skills.append("skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md")
            warnings.append("Intel Core Ultra NPU detected: share weights across Prefill & KV-Entry graphs via NPUW_WEIGHTS_BANK.")
        if is_igpu:
            warnings.append("Intel iGPU UMA (Q2): disable host mmap double-allocation; keep Vulkan command buffers open across >= 128 dispatches.")
        warnings.append("On Xe2 (Lunar Lake / Battlemage): use (rows, heads, slices) L2-hot KV grids and SIMD16 subgroup reductions.")
        composites = ["Fused-TQ4-DP4A", "Elastic-Quadrant-VMM"]

    # 5. x86-64 CPU (Xeon / EPYC / Ryzen / Core without discrete/iGPU accelerator)
    elif is_x86_host and not has_npu_hint:
        track = "x86-cpu"
        uma = "Discrete"
        isa_summary = ",".join(isa_flags) if isa_flags else "AVX2/AVX-512/AMX"
        detail = f"{cpu_brand or arch} ({isa_summary}; NUMA={numa_nodes}, LLC/CCD={llc_ccd_groups})"
        plat_skills = [
            "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md",
        ]
        if any(f.startswith("amx") for f in isa_flags):
            warnings.append("Intel AMX detected: request ARCH_REQ_XCOMP_PERM once at init, gate AMX at M > M*_AMX, and issue TILERELEASE before thread yield.")
        if "avx512_bf16" in isa_flags or "epyc" in (cpu_brand or "").lower() or "zen" in (cpu_brand or "").lower():
            warnings.append("AMD Zen 4/5 or AVX-512 BF16: prefer VDPBF16PS + >= ceil(BW_DDR/BW_GMI) CCD span and 1.5 us hierarchical barriers (Gate G12).")
        if hybrid_pe_cores:
            warnings.append("Hybrid P/E-core x86 detected: exclude Atom E-cores from spin-barrier GEMM/MoE thread teams.")
        if numa_nodes > 1:
            warnings.append(f"Multi-socket NUMA ({numa_nodes} nodes): prefer sub-numa weight replication + shm_allreduce TP below 1 MiB payload.")
        composites = ["D8: CCD-Tiled-Hybrid-Expert-Fabric", "D4: AssociativeSplitK-Trellis"]

    # 6. Mobile NPU / ARM CPU / NPU-assisted CPU
    else:
        track = "mobile-npu-arm-cpu"
        uma = "Q4-Mobile-Hetero-UMA" if (has_npu_hint or "arm" in arch_low or "aarch64" in arch_low) else "Discrete"
        detail = f"{cpu_brand or arch} ({'with NPU hints' if has_npu_hint else 'CPU/SIMD'})"
        plat_skills = [
            "skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md",
        ]
        if is_x86_host:
            plat_skills.append("skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md")
        if has_npu_hint or symptom == "cold-start":
            plat_skills.insert(
                0,
                "skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md",
            )
        if "arm" in arch_low or "aarch64" in arch_low:
            warnings.append("ARMv9/big.LITTLE: cap SME threads to physical SMCU count (smidr_el1) and exclude little cores (A510/A520) from GEMM barriers.")
        warnings.append("Never call MADV_DONTNEED on dirty MAP_PRIVATE pages after prime-shape tensor patching (silent revert to disk bytes).")
        composites = ["PC-PMML", "Elastic-Quadrant-VMM"]

    # Co-recommend x86-64 hybrid MoE skill on discrete GPU + x86_64 hosts when MoE / capacity / IO streaming / PLE is active
    if is_x86_host and uma == "Discrete" and track != "x86-cpu" and symptom in ("capacity", "moe", "io-streaming", "ple", "vlm", "multimodal"):
        x86_skill = "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md"
        if x86_skill not in plat_skills:
            plat_skills.append(x86_skill)
        if "D8: CCD-Tiled-Hybrid-Expert-Fabric" not in composites:
            composites.append("D8: CCD-Tiled-Hybrid-Expert-Fabric")
        warnings.append("Discrete GPU + x86_64 host MoE: compute cold experts with M_e <= M_e* on pinned host P-cores rather than stalling PCIe.")

    if symptom in ("multimodal", "vlm", "vision", "audio", "omni", "tts", "ple"):
        if "D10: Disaggregated-ZeroCopy-Omni-PLE" not in composites:
            composites.insert(0, "D10: Disaggregated-ZeroCopy-Omni-PLE")
        warnings.append("Gate G14: preserve un-compacted 3D-mRoPE (t,h,w) coords when pruning visual tokens and prefetch PLE rows via mapped host / unique-ID dedup.")

    common = list(SYMPTOM_TO_COMMON_SKILLS[symptom])
    if symptom in ("capacity", "cold-start", "moe", "io-streaming", "tool-wait", "multi-model") or uma != "Discrete" or os_low == "windows":
        io_skill = "skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md"
        if io_skill not in plat_skills:
            plat_skills.append(io_skill)
    gate_skill = "skills/common/five-gate-verification-and-negative-results/SKILL.md"
    if gate_skill not in common:
        common.append(gate_skill)

    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        cpu_brand=cpu_brand,
        logical_cores=logical_cores,
        accelerator_track=track,
        accelerator_detail=detail,
        uma_quadrant=uma,
        x86_isa_flags=isa_flags,
        numa_nodes=numa_nodes,
        llc_ccd_groups=llc_ccd_groups,
        hybrid_pe_cores=hybrid_pe_cores,
        key_warnings=warnings,
        recommended_common_skills=common,
        recommended_platform_skills=plat_skills,
        recommended_composites=composites,
    )


SIMULATION_PROFILES: dict[str, dict[str, object]] = {
    "rtx5090": {
        "os_name": "Linux",
        "arch": "x86_64",
        "cpu_brand": "AMD EPYC",
        "logical_cores": 64,
        "gpu_names": ["NVIDIA GeForce RTX 5090"],
        "compute_caps": ["12.0"],
        "rocm_archs": [],
        "has_npu_hint": False,
    },
    "jetson-thor": {
        "os_name": "Linux",
        "arch": "aarch64",
        "cpu_brand": "ARM Neoverse-V3AE",
        "logical_cores": 14,
        "gpu_names": ["NVIDIA Jetson Thor"],
        "compute_caps": ["11.0"],
        "rocm_archs": [],
        "has_npu_hint": False,
    },
    "apple-m5-max": {
        "os_name": "Darwin",
        "arch": "arm64",
        "cpu_brand": "Apple M5 Max",
        "logical_cores": 16,
        "gpu_names": [],
        "compute_caps": [],
        "rocm_archs": [],
        "has_npu_hint": True,
    },
    "strix-halo": {
        "os_name": "Linux",
        "arch": "x86_64",
        "cpu_brand": "AMD Ryzen AI Max+ 395",
        "logical_cores": 32,
        "gpu_names": ["AMD Radeon 8060S Strix Halo"],
        "compute_caps": [],
        "rocm_archs": ["gfx1151"],
        "has_npu_hint": True,
    },
    "android-snapdragon": {
        "os_name": "Linux",
        "arch": "aarch64",
        "cpu_brand": "Snapdragon 8 Elite Oryon",
        "logical_cores": 8,
        "gpu_names": [],
        "compute_caps": [],
        "rocm_archs": [],
        "has_npu_hint": True,
    },
    "xeon-spr-amx": {
        "os_name": "Linux",
        "arch": "x86_64",
        "cpu_brand": "Intel Xeon Platinum 8480+ (Sapphire Rapids)",
        "logical_cores": 112,
        "gpu_names": [],
        "compute_caps": [],
        "rocm_archs": [],
        "has_npu_hint": False,
        "x86_isa_flags": ["avx2", "avx512f", "avx512_vnni", "avx512_bf16", "amx_tile", "amx_int8", "amx_bf16"],
        "numa_nodes": 2,
        "llc_ccd_groups": 2,
        "hybrid_pe_cores": False,
    },
    "epyc-genoa": {
        "os_name": "Linux",
        "arch": "x86_64",
        "cpu_brand": "AMD EPYC 9654 96-Core Processor (Zen 4)",
        "logical_cores": 192,
        "gpu_names": [],
        "compute_caps": [],
        "rocm_archs": [],
        "has_npu_hint": False,
        "x86_isa_flags": ["avx2", "avx512f", "avx512_vnni", "avx512_bf16", "avx512_vbmi"],
        "numa_nodes": 1,
        "llc_ccd_groups": 12,
        "hybrid_pe_cores": False,
    },
}


def detect_live_hardware(symptom: str) -> HardwareProfile:
    os_name = platform.system()
    arch = platform.machine()
    cpu_brand = platform.processor()
    logical_cores = os.cpu_count() or 1

    if os_name == "Darwin":
        sysctl_brand = _run_probe(["sysctl", "-n", "machdep.cpu.brand_string"])
        if sysctl_brand:
            cpu_brand = sysctl_brand

    gpu_names: list[str] = []
    compute_caps: list[str] = []
    nvsmi = _run_probe(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"])
    if nvsmi:
        for line in nvsmi.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if parts and parts[0]:
                gpu_names.append(parts[0])
            if len(parts) > 1 and parts[1]:
                compute_caps.append(parts[1])

    rocm_archs: list[str] = []
    rocminfo = _run_probe(["rocminfo"])
    if rocminfo:
        rocm_archs = sorted(set(re.findall(r"\bgfx[0-9a-f]{3,5}\b", rocminfo)))

    if not gpu_names and os_name == "Windows":
        wmi = _run_probe(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
            ]
        )
        if wmi:
            gpu_names.extend(
                line.strip()
                for line in wmi.splitlines()
                if line.strip() and "microsoft basic" not in line.lower() and "remote" not in line.lower()
            )

    has_npu_hint = any(
        os.environ.get(k) for k in ("QNN_SDK_ROOT", "OPENVINO_LIB_PATHS", "NEUROPILOT_SDK_ROOT")
    )
    x86_flags, numa_nodes, llc_groups, hybrid_pe = _probe_x86_cpu_topology(os_name, arch, cpu_brand)
    return build_recommendations(
        os_name=os_name,
        arch=arch,
        cpu_brand=cpu_brand,
        logical_cores=logical_cores,
        gpu_names=gpu_names,
        compute_caps=compute_caps,
        rocm_archs=rocm_archs,
        has_npu_hint=has_npu_hint,
        symptom=symptom,
        x86_isa_flags=x86_flags,
        numa_nodes=numa_nodes,
        llc_ccd_groups=llc_groups,
        hybrid_pe_cores=hybrid_pe,
    )


def run_self_test() -> int:
    rtx = build_recommendations(symptom="speculative", **SIMULATION_PROFILES["rtx5090"])  # type: ignore[arg-type]
    assert rtx.accelerator_track == "cuda-nvidia"
    assert rtx.uma_quadrant == "Discrete"
    assert any("NO TMEM" in w for w in rtx.key_warnings)
    assert any("GeForce" in w for w in rtx.key_warnings)

    rtx_moe = build_recommendations(symptom="moe", **SIMULATION_PROFILES["rtx5090"])  # type: ignore[arg-type]
    assert "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md" in rtx_moe.recommended_platform_skills
    assert "D8: CCD-Tiled-Hybrid-Expert-Fabric" in rtx_moe.recommended_composites

    spr = build_recommendations(symptom="moe", **SIMULATION_PROFILES["xeon-spr-amx"])  # type: ignore[arg-type]
    assert spr.accelerator_track == "x86-cpu"
    assert "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md" in spr.recommended_platform_skills
    assert any("AMX" in w for w in spr.key_warnings)

    epyc = build_recommendations(symptom="bw", **SIMULATION_PROFILES["epyc-genoa"])  # type: ignore[arg-type]
    assert epyc.accelerator_track == "x86-cpu"
    assert any("CCD" in w for w in epyc.key_warnings)

    thor = build_recommendations(symptom="bw", **SIMULATION_PROFILES["jetson-thor"])  # type: ignore[arg-type]
    assert thor.uma_quadrant == "Q3-NonCoherent-Tegra-UMA"
    assert any("SM100/110" in w for w in thor.key_warnings)
    assert any("setarch" in w for w in thor.key_warnings)

    m5 = build_recommendations(symptom="launch", **SIMULATION_PROFILES["apple-m5-max"])  # type: ignore[arg-type]
    assert m5.accelerator_track == "apple-silicon-metal"
    assert m5.uma_quadrant == "Q1-Apple-UMA"
    assert any("NAX" in w for w in m5.key_warnings)

    strix = build_recommendations(symptom="moe", **SIMULATION_PROFILES["strix-halo"])  # type: ignore[arg-type]
    assert strix.accelerator_track == "amd-rocm-hip"
    assert strix.uma_quadrant == "Q2-Coherent-iGPU-UMA"
    assert any("mmap" in w for w in strix.key_warnings)

    mob = build_recommendations(symptom="cold-start", **SIMULATION_PROFILES["android-snapdragon"])  # type: ignore[arg-type]
    assert mob.accelerator_track == "mobile-npu-arm-cpu"
    assert mob.uma_quadrant == "Q4-Mobile-Hetero-UMA"
    assert "heterogeneous-npu-disaggregation-and-zero-copy" in mob.recommended_platform_skills[0]

    ma = build_recommendations(symptom="multi-agent", **SIMULATION_PROFILES["rtx5090"])  # type: ignore[arg-type]
    assert "skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md" in ma.recommended_common_skills
    mm = build_recommendations(symptom="multi-model", **SIMULATION_PROFILES["rtx5090"])  # type: ignore[arg-type]
    assert "skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md" in mm.recommended_common_skills
    vlm = build_recommendations(symptom="vlm", **SIMULATION_PROFILES["apple-m5-max"])  # type: ignore[arg-type]
    assert "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md" in vlm.recommended_common_skills
    assert "D10: Disaggregated-ZeroCopy-Omni-PLE" in vlm.recommended_composites
    ple = build_recommendations(symptom="ple", **SIMULATION_PROFILES["rtx5090"])  # type: ignore[arg-type]
    assert "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md" in ple.recommended_common_skills

    print("OK: detect_hardware_and_runtime.py passed all 7 hardware/quadrant, multimodal/PLE & multi-agent/model self-tests.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Auto-detect hardware, UMA quadrant, and skill load order.")
    parser.add_argument(
        "--symptom",
        choices=sorted(SYMPTOM_TO_COMMON_SKILLS),
        default="auto",
        help="Observed bottleneck or subsystem to optimize (default: auto).",
    )
    parser.add_argument(
        "--simulate",
        choices=sorted(SIMULATION_PROFILES),
        help="Evaluate a deterministic hardware preset instead of probing the live host.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in routing self-tests.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.simulate:
        profile = build_recommendations(symptom=args.symptom, **SIMULATION_PROFILES[args.simulate])  # type: ignore[arg-type]
    else:
        profile = detect_live_hardware(symptom=args.symptom)

    if args.json:
        print(json.dumps(asdict(profile), indent=2))
        return 0

    print(f"Host:        {profile.os_name} / {profile.arch} ({profile.logical_cores} logical cores) -- {profile.cpu_brand}")
    print(f"Accelerator: {profile.accelerator_track} -> {profile.accelerator_detail}")
    print(f"UMA Law:     {profile.uma_quadrant}")
    print("\n1. Load Common Skill(s):")
    for s in profile.recommended_common_skills:
        print(f"   - {s}")
    print("\n2. Compose Platform Skill(s):")
    for s in profile.recommended_platform_skills:
        print(f"   - {s}")
    print("\n3. Hardware-Specific Trap Warnings:")
    for w in profile.key_warnings:
        print(f"   ! {w}")
    print(f"\n4. Relevant Beyond-SOTA Composites: {', '.join(profile.recommended_composites)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
