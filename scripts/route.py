#!/usr/bin/env python3
"""Programmatic 36-skill router over (vendor, driver, uma, arch, model_features, os, symptom).

Implements Opus D13 + Wave-4..9 B16..B59 + P0.1..P2.3: maps structured hardware, driver, OS, UMA,
model traits, and profiling/bring-up/serving symptoms directly to the minimal ordered set of
`skills/common/*` and `skills/platforms/*` skills plus Chimera composite blueprints (`D1..D10`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Sequence

ALL_36_SKILLS: tuple[str, ...] = (
    "skills/router/SKILL.md",
    "skills/common/m-regime-matmul-and-quant-ladders/SKILL.md",
    "skills/common/adaptive-speculative-decoding/SKILL.md",
    "skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md",
    "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md",
    "skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md",
    "skills/common/moe-routing-and-out-of-core-streaming/SKILL.md",
    "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md",
    "skills/common/five-gate-verification-and-negative-results/SKILL.md",
    "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md",
    "skills/common/kv-quantization-and-tail-accuracy/SKILL.md",
    "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md",
    "skills/common/determinism-batch-invariance-and-autotuning/SKILL.md",
    "skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md",
    "skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md",
    "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md",
    "skills/common/new-model-bring-up-and-golden-parity/SKILL.md",
    "skills/common/tokenizer-template-and-streaming-text-io/SKILL.md",
    "skills/common/positional-encoding-and-numerical-stability/SKILL.md",
    "skills/common/offline-quantization-and-calibration/SKILL.md",
    "skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md",
    "skills/common/cluster-pd-and-epd-disaggregation/SKILL.md",
    "skills/common/constrained-decoding-and-logit-processors/SKILL.md",
    "skills/common/embedding-rerank-and-pooling-serving/SKILL.md",
    "skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md",
    "skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md",
    "skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md",
    "skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md",
    "skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md",
    "skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md",
    "skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md",
    "skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md",
    "skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md",
    "skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md",
    "skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md",
    "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md",
)
ALL_28_SKILLS = ALL_36_SKILLS
ALL_27_SKILLS = ALL_36_SKILLS
ALL_26_SKILLS = ALL_36_SKILLS

X86_CPU_ARCH_HINTS = (
    "x86",
    "x86_64",
    "amd64",
    "spr",
    "emr",
    "gnr",
    "srf",
    "icx",
    "clx",
    "skx",
    "rpl",
    "arl",
    "zen4",
    "zen5",
    "epyc",
    "xeon",
    "ryzen",
    "amx",
    "avx512",
    "vnni",
)

VALID_VENDORS = ("nvidia", "apple", "amd", "intel", "x86", "qualcomm", "arm", "riscv", "webgpu", "auto")
VALID_SYMPTOMS = (
    "bw",
    "decode",
    "launch",
    "compute",
    "prefill",
    "capacity",
    "cold-start",
    "speculative",
    "moe",
    "hybrid",
    "kv-quant",
    "attention",
    "memory-arbiter",
    "determinism",
    "tp",
    "io-stream",
    "io-streaming",
    "accuracy",
    "multi-agent",
    "tool-wait",
    "multi-model",
    "lora-skew",
    "multi-tenant-leak",
    "multimodal",
    "vlm",
    "vision",
    "audio",
    "omni",
    "tts",
    "ple",
    "bring-up",
    "parity",
    "tokenizer",
    "text-io",
    "template",
    "rope",
    "numerics",
    "calibration",
    "quantize",
    "serving",
    "admission",
    "disconnect",
    "pd-disagg",
    "epd",
    "grammar",
    "structured-output",
    "embedding",
    "rerank",
    "sustained-edge",
    "thermal",
    "untrusted-loader",
)


def _add(acc: list[str], item: str) -> None:
    if item not in acc:
        acc.append(item)


_SURPRISE_CACHE: dict[str, dict[str, object]] | None = None


def _load_surprise_index() -> dict[str, dict[str, object]]:
    global _SURPRISE_CACHE
    if _SURPRISE_CACHE is not None:
        return _SURPRISE_CACHE
    registry_path = pathlib.Path(__file__).resolve().parent.parent / "skills" / "surprise_scores.json"
    if not registry_path.is_file():
        _SURPRISE_CACHE = {}
        return _SURPRISE_CACHE
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    _SURPRISE_CACHE = {
        str(entry["source_path"]).replace("\\", "/"): {
            "surprise_score": float(entry["surprise_score"]),
            "surprise_tier": int(entry["surprise_tier"]),
            "effectiveness_score": float(entry.get("effectiveness_score", 0.0)),
            "effectiveness_tier": int(entry.get("effectiveness_tier", 1)),
            "quadrant": str(entry.get("quadrant", "")),
            "flagship_callout": str(entry.get("flagship_callout", "")),
        }
        for entry in payload.get("skills", [])
    }
    return _SURPRISE_CACHE


def route_skills(
    vendor: str = "auto",
    driver: str = "auto",
    uma: bool = False,
    arch: str = "",
    model_features: Sequence[str] = (),
    os_name: str = "linux",
    symptom: str = "bw",
) -> dict[str, object]:
    v = vendor.lower().strip()
    d = driver.lower().strip()
    a = arch.lower().strip()
    o = os_name.lower().strip()
    s = symptom.lower().strip()
    feats = {f.lower().strip() for f in model_features if f.strip()}

    if v not in VALID_VENDORS:
        raise ValueError(
            f"[FAIL:invalid-vendor] Unknown --vendor '{vendor}'. "
            f"Supported values: {', '.join(VALID_VENDORS)}."
        )
    if s not in VALID_SYMPTOMS:
        raise ValueError(
            f"[FAIL:invalid-symptom] Unknown --symptom '{symptom}'. "
            f"Supported values: {', '.join(VALID_SYMPTOMS)}."
        )

    common: list[str] = []
    platform_skills: list[str] = []
    guardrails: list[str] = []
    chimeras: list[str] = []

    # 1. Symptom -> Common skills
    if s in ("bw", "decode"):
        _add(common, "skills/common/m-regime-matmul-and-quant-ladders/SKILL.md")
        _add(common, "skills/common/kv-quantization-and-tail-accuracy/SKILL.md")
        _add(common, "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md")
    elif s == "launch":
        _add(common, "skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md")
        _add(common, "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md")
    elif s in ("compute", "prefill"):
        _add(common, "skills/common/m-regime-matmul-and-quant-ladders/SKILL.md")
        _add(common, "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md")
    elif s == "capacity":
        _add(common, "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md")
        _add(common, "skills/common/kv-quantization-and-tail-accuracy/SKILL.md")
        _add(common, "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md")
    elif s == "cold-start":
        _add(common, "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md")
        _add(common, "skills/common/determinism-batch-invariance-and-autotuning/SKILL.md")
    elif s == "speculative":
        _add(common, "skills/common/adaptive-speculative-decoding/SKILL.md")
    elif s == "moe":
        _add(common, "skills/common/moe-routing-and-out-of-core-streaming/SKILL.md")
        _add(common, "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md")
    elif s == "hybrid":
        _add(common, "skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md")
        _add(common, "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md")
    elif s == "kv-quant":
        _add(common, "skills/common/kv-quantization-and-tail-accuracy/SKILL.md")
    elif s == "attention":
        _add(common, "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md")
    elif s == "determinism":
        _add(common, "skills/common/determinism-batch-invariance-and-autotuning/SKILL.md")
    elif s == "memory-arbiter":
        _add(common, "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md")
    elif s == "tp":
        _add(common, "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md")
    elif s in ("io-stream", "io-streaming"):
        _add(common, "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md")
        _add(common, "skills/common/moe-routing-and-out-of-core-streaming/SKILL.md")
    elif s in ("multi-agent", "tool-wait", "multi-tenant-leak"):
        _add(common, "skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md")
        _add(common, "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md")
        _add(common, "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md")
        _add(chimeras, "D7: CriticalPath-Agent-Fabric")
        if s == "multi-tenant-leak":
            guardrails.append("Enforce Gate G9 chained cache_salt + model_digest + weight_reload_epoch + canonical_adapter_uid across all KV/encoder/drafter caches.")
    elif s in ("multi-model", "lora-skew"):
        _add(common, "skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md")
        _add(common, "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md")
        _add(chimeras, "D6: ShadowPriced-Residency-Ladder")
        if s == "lora-skew":
            guardrails.append("Partition HBM adapter slots into discrete rank buckets {8,16,32,64} and prevent cold starvation via bounded-wait LoRADrainer.")
    elif s in ("multimodal", "vlm", "vision", "audio", "omni", "tts", "ple"):
        _add(common, "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md")
        _add(common, "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md")
        _add(common, "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md")
        _add(chimeras, "D10: Disaggregated-ZeroCopy-Omni-PLE")
        guardrails.append(
            "Gate G14: preserve un-compacted 3D-mRoPE (t,h,w) coords when pruning visual tokens, maintain exact conv1/conv2 audio chunk tails, "
            "and prefetch deterministic PLE rows via mapped host / unique-ID dedup rather than MoE LRU caches."
        )
    elif s == "accuracy":
        _add(common, "skills/common/new-model-bring-up-and-golden-parity/SKILL.md")
        _add(common, "skills/common/positional-encoding-and-numerical-stability/SKILL.md")
        _add(common, "skills/common/kv-quantization-and-tail-accuracy/SKILL.md")
        _add(common, "skills/common/determinism-batch-invariance-and-autotuning/SKILL.md")
    elif s in ("bring-up", "parity"):
        _add(common, "skills/common/new-model-bring-up-and-golden-parity/SKILL.md")
        _add(common, "skills/common/positional-encoding-and-numerical-stability/SKILL.md")
        _add(common, "skills/common/tokenizer-template-and-streaming-text-io/SKILL.md")
        guardrails.append(
            "Gate G16: localize first divergent layer/op with diff_inference_trace.py before performance tuning (docs/checklists/new-model-bring-up.md)."
        )
    elif s in ("tokenizer", "text-io", "template"):
        _add(common, "skills/common/tokenizer-template-and-streaming-text-io/SKILL.md")
        _add(common, "skills/common/constrained-decoding-and-logit-processors/SKILL.md")
        guardrails.append(
            "Gate G15: verify pretokenizer regex fingerprint, incomplete UTF-8 byte-fallback buffering, stop-string holdback, and Jinja prefix stability."
        )
    elif s in ("rope", "numerics"):
        _add(common, "skills/common/positional-encoding-and-numerical-stability/SKILL.md")
        _add(common, "skills/common/determinism-batch-invariance-and-autotuning/SKILL.md")
        _add(common, "skills/common/kv-quantization-and-tail-accuracy/SKILL.md")
        guardrails.append(
            "Gate G17: compute RoPE inv_freq * pos phase reduction in FP32 before sin/cos, verify NeoX half-rotated vs GPT-J interleaved layout, and guard FP16 residual/softcap overflow."
        )
    elif s in ("calibration", "quantize"):
        _add(common, "skills/common/offline-quantization-and-calibration/SKILL.md")
        _add(common, "skills/common/m-regime-matmul-and-quant-ladders/SKILL.md")
        _add(common, "skills/common/kv-quantization-and-tail-accuracy/SKILL.md")
        guardrails.append(
            "Gate G18: calibrate GPTQ/AWQ/imatrix/SpinQuant on chat-templated domain mix, protect outlier/router/sink channels, and verify Pareto KLD vs BPW."
        )
    elif s in ("serving", "admission", "disconnect"):
        _add(common, "skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md")
        _add(common, "skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md")
        _add(common, "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md")
        guardrails.append(
            "Gate G19: enforce credit-based KV/slot admission, coalesced SSE framing, and GPU fence completion before freeing cancelled/disconnected request pages (docs/checklists/serving-api-semantics.md)."
        )
    elif s in ("pd-disagg", "epd"):
        _add(common, "skills/common/cluster-pd-and-epd-disaggregation/SKILL.md")
        _add(common, "skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md")
        _add(common, "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md")
        if s == "epd":
            _add(common, "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md")
            _add(chimeras, "D10: Disaggregated-ZeroCopy-Omni-PLE")
        guardrails.append(
            "Gate G21: disaggregate P/D or E/P/D only when T_xfer < T_colocated_interference, bind versioned KV wire ABI headers, and enforce bounded lease TTL on remote KV blocks."
        )
    elif s in ("grammar", "structured-output"):
        _add(common, "skills/common/constrained-decoding-and-logit-processors/SKILL.md")
        _add(common, "skills/common/zero-bubble-async-pipeline-and-sampling/SKILL.md")
        _add(common, "skills/common/tokenizer-template-and-streaming-text-io/SKILL.md")
        guardrails.append(
            "Overlap CPU FSM bitmask generation with step t-1 GPU compute, pre-compile subword UTF-8 byte masks, and apply repetition/frequency penalties only along accepted speculative branches."
        )
    elif s in ("embedding", "rerank"):
        _add(common, "skills/common/embedding-rerank-and-pooling-serving/SKILL.md")
        _add(common, "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md")
        _add(common, "skills/common/m-regime-matmul-and-quant-ladders/SKILL.md")
        guardrails.append(
            "Disable causal masking for bidirectional encoders, pack ragged sequences (zero pad FLOPs), match exact pooling/L2-norm/Matryoshka slice order, and isolate embedding pools from decode SLOs."
        )
    elif s in ("sustained-edge", "thermal"):
        _add(common, "skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md")
        _add(common, "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md")
        guardrails.append(
            "Enforce sustained thermal/DVFS soak gates, battery/memory-pressure circuit breakers, and docs/checklists/sustained-edge-performance.md."
        )
    elif s == "untrusted-loader":
        _add(common, "skills/common/new-model-bring-up-and-golden-parity/SKILL.md")
        _add(common, "skills/common/liveness-safe-graph-fusion-and-arenas/SKILL.md")
        guardrails.append(
            "Gate G20: enforce all 40 container hardening rules (docs/checklists/untrusted-model-and-loader-hardening.md + scripts/safetensors_header_fuzz.py), reject pickle, and check 64-bit tensor offsets before mmap/read."
        )

    # 2. Model-feature enrichments
    if feats & {"multimodal", "vlm", "vision", "vit", "audio", "omni", "tts", "ple", "flow-matching"}:
        _add(common, "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md")
        _add(chimeras, "D10: Disaggregated-ZeroCopy-Omni-PLE")
        guardrails.append(
            "Gate G14: preserve un-compacted 3D-mRoPE (t,h,w) coords when pruning visual tokens, maintain exact conv1/conv2 audio chunk tails, "
            "and prefetch deterministic PLE rows via mapped host / unique-ID dedup rather than MoE LRU caches."
        )
        if "flow-matching" in feats:
            guardrails.append(
                "Flow-matching / DiT / TTS heads: fuse batched CFG or step-distilled ODE passes and pipeline causal vocoder chunks asynchronously (references/generative-output-heads.md)."
            )
    if feats & {"rope-scaling", "longrope", "yarn", "softcap"}:
        _add(common, "skills/common/positional-encoding-and-numerical-stability/SKILL.md")
        guardrails.append(
            "Gate G17: compute scaled RoPE/YaRN/LongRoPE phase in FP32, apply mscale attention temperature, and guard logit softcap tanh in FP32."
        )
    if feats & {"structured-output", "grammar"}:
        _add(common, "skills/common/constrained-decoding-and-logit-processors/SKILL.md")
        _add(common, "skills/common/tokenizer-template-and-streaming-text-io/SKILL.md")
    if feats & {"embedding", "rerank", "mrl"}:
        _add(common, "skills/common/embedding-rerank-and-pooling-serving/SKILL.md")
    if "diffusion-llm" in feats:
        _add(common, "skills/common/adaptive-speculative-decoding/SKILL.md")
        _add(common, "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md")
        guardrails.append(
            "Diffusion LLM decoding: gate parallel token unmasking via confidence/entropy thresholds and cache finalized prefix blocks (references/diffusion-llm-decoding.md)."
        )
    if feats & {"pd-disagg", "epd"}:
        _add(common, "skills/common/cluster-pd-and-epd-disaggregation/SKILL.md")
        _add(common, "skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md")
        if "epd" in feats:
            _add(common, "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md")
        guardrails.append(
            "Gate G21: verify KV wire ABI compatibility, overlap layer-wise RDMA/NIXL KV push with prefill compute, and bound remote KV lease TTLs."
        )
    if "hexagon" in feats:
        _add(platform_skills, "skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md")
        guardrails.append(
            "Qualcomm Hexagon CDSP/HMX: request unsigned PD once, reuse FastRPC domains, and tile weights into 8 MB VTCM (references/hexagon-cdsp-hmx-and-vtcm.md)."
        )
    if feats & {"moe", "out-of-core"}:
        _add(common, "skills/common/moe-routing-and-out-of-core-streaming/SKILL.md")
        _add(common, "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md")
        _add(chimeras, "D1: ShadowHeap-MoE-Spec")
        if s == "speculative" or "spec" in feats:
            guardrails.append("Price MoE speculative tree width via U(m) = E*(1 - (1 - k/E)^m) before enabling m > 4.")
    if feats & {"gdn", "mamba", "ssm", "hybrid", "mla", "dsa", "swa"}:
        _add(common, "skills/common/hybrid-recurrent-and-sparse-attention/SKILL.md")
        _add(common, "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md")
        _add(chimeras, "D3: SubtreeWY-SemanticRadix")
    if feats & {"think", "reasoning", "prefix"}:
        _add(common, "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md")
        _add(chimeras, "D3: SubtreeWY-SemanticRadix")
    if feats & {"agentic", "multi-agent", "tool-wait", "cascade"}:
        _add(common, "skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md")
        _add(common, "skills/common/radix-kv-prefix-and-swa-caching/SKILL.md")
        _add(chimeras, "D7: CriticalPath-Agent-Fabric")
    if feats & {"lora", "multi-lora", "multi-model", "sleep-wake"}:
        _add(common, "skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md")
        _add(common, "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md")
        _add(chimeras, "D6: ShadowPriced-Residency-Ladder")
    if feats & {"long-ctx", "128k", "1m", "kv-quant"}:
        _add(common, "skills/common/kv-quantization-and-tail-accuracy/SKILL.md")
        _add(common, "skills/common/attention-kernel-scheduling-and-split-kv/SKILL.md")
        _add(chimeras, "D2: RotAbsorb-LazyFA4")

    # 3. Vendor / Driver / Arch / UMA -> Platform skills
    is_riscv_target = v == "riscv" or any(k in a for k in ("riscv", "rv64", "rvv", "spacemit", "ime")) or ("riscv" in feats)
    is_x86_cpu_target = (
        not is_riscv_target
        and (
            v == "x86"
            or (
                d == "cpu"
                and v in ("intel", "amd", "x86", "auto")
                and not any(k in a for k in ("arm", "aarch64", "sve", "sme", "oryon", "neoverse"))
            )
            or (
                v in ("intel", "amd", "auto")
                and d not in ("cuda", "rocm", "hip", "sycl", "vulkan", "webgpu", "metal", "qnn", "npu", "hetero")
                and any(k in a for k in X86_CPU_ARCH_HINTS)
            )
        )
    )

    if is_riscv_target:
        _add(platform_skills, "skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md")
        _add(platform_skills, "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md")
        guardrails.append(
            "RISC-V RVV 1.0 & IME1/IME2: dispatch on runtime vlenb CSR (never hardcode VLEN=128/256), cap LMUL<=4 against spill, and follow docs/checklists/riscv-rvv-and-ime-checklist.md."
        )
    elif is_x86_cpu_target:
        _add(platform_skills, "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md")
        _add(chimeras, "D8: CCD-Tiled-Hybrid-Expert-Fabric")
        guardrails.append(
            "Gate AMX at M > M*_AMX with ARCH_REQ_XCOMP_PERM + TILERELEASE; span >= ceil(BW_DDR/BW_GMI) CCDs and exclude E-cores from barriers (Gate G12)."
        )
    elif v == "apple" or d == "metal" or o in ("macos", "darwin", "ios"):
        _add(platform_skills, "skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md")
        _add(platform_skills, "skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md")
        _add(chimeras, "D9: ZeroCopy-UMA-NAX-Engine")
        guardrails.append(
            "Gate G13: avoid software FP8 KV (-12%) and unfused 3-launch quantized SDPA (use RHT-INT8 + log2(v_scale) UINT8 PV); "
            "couple MoE do_sort == use_grouped_qmm (no [64, 4E) dead zone); keep <=32 first-fit MTLResidencySets + default-on keepalive "
            "and stream cold MoE via F_NOCACHE pread (never UMA CPU offload)."
        )
    elif v == "nvidia" or d == "cuda":
        _add(platform_skills, "skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md")
        _add(platform_skills, "skills/platforms/cuda-nvidia/cuda-graphs-pdl-and-virtual-kv/SKILL.md")
        if s in ("tp", "pd-disagg", "epd") or bool(feats & {"tp", "pd-disagg", "epd"}):
            _add(platform_skills, "skills/platforms/cuda-nvidia/sub-20us-pcie-roce-and-nvswitch-collectives/SKILL.md")
        if "120" in a or "121" in a:
            guardrails.append("SM120/121 lacks TMEM and tcgen05; use mma.sync + SASS ACQBULK PDL taint check.")
    elif v == "amd":
        if d == "vulkan" or (uma and o in ("windows", "linux") and "rocm" not in d and "hip" not in d):
            _add(platform_skills, "skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md")
            _add(platform_skills, "skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md")
            _add(chimeras, "D5: ZeroROCm-CoopMat-UMA")
        else:
            _add(platform_skills, "skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md")
            _add(platform_skills, "skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md")
        guardrails.append("Verify the selected AMD kernel for this architecture, driver, packing and row count before reusing tuning data.")
        if d in ("hip", "rocm"):
            guardrails.append("Map all HIP VMM granules before zeroing. Validate low-bit KV support and parity on the active backend.")
        if s == "moe" or "moe" in feats:
            guardrails.append("Compare per-expert padding under actual route skew with scripts/expert_tile_fill.py in the AMD skill.")
    elif v == "intel" and d in ("npu", "hetero"):
        _add(platform_skills, "skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md")
        _add(platform_skills, "skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md")
        guardrails.append("Verify OpenVINO HETERO eligibility on the exact graph. Measure boundary copies and validate recurrent state after padded prefill.")
    elif v in ("intel", "webgpu") or d in ("sycl", "vulkan", "webgpu"):
        _add(platform_skills, "skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md")
        _add(platform_skills, "skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md")
    elif v in ("qualcomm", "arm") or d in ("qnn", "npu", "cpu") or s in ("sustained-edge", "thermal"):
        _add(platform_skills, "skills/platforms/mobile-npu-arm-cpu/heterogeneous-npu-disaggregation-and-zero-copy/SKILL.md")
        _add(platform_skills, "skills/platforms/mobile-npu-arm-cpu/arm-kleidiai-sme-sve-and-big-little-scheduling/SKILL.md")
        if d == "vulkan" or v == "qualcomm":
            _add(platform_skills, "skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md")

    if o == "windows" and (d == "vulkan" or v in ("amd", "intel", "qualcomm", "nvidia")):
        guardrails.append(
            "Windows WDDM TDR safety: chunk long prefill dispatches under ~500 ms (<2 s TdrDelay) and handle VK_ERROR_DEVICE_LOST cleanly (references/windows-wddm-tdr-and-device-lost-recovery.md)."
        )

    # Co-recommend x86-64 hybrid MoE / multimodal host skill on discrete GPU + x86 hosts when out-of-core MoE/capacity/PLE applies
    is_non_x86_host = (
        is_riscv_target
        or any(k in a for k in ("arm", "aarch64", "thor", "orin", "grace", "apple"))
        or a.startswith(("m1", "m2", "m3", "m4", "m5", "m6"))
        or o in ("macos", "darwin", "ios", "android")
    )
    if (
        not is_x86_cpu_target
        and not uma
        and not is_non_x86_host
        and v in ("nvidia", "amd", "intel", "x86", "auto")
        and (s in ("capacity", "moe", "io-stream", "io-streaming") or bool(feats & {"moe", "out-of-core", "ple", "hybrid-moe", "vlm", "vit"}))
    ):
        _add(platform_skills, "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md")
        _add(chimeras, "D8: CCD-Tiled-Hybrid-Expert-Fabric")
        guardrails.append(
            "Hybrid GPU+x86 MoE law: execute experts with M_e <= M_e* on pinned P-cores (AMX/AVX-512) and stream only M_e > M_e* over PCIe (Gate G12)."
        )

    if uma or s in ("capacity", "cold-start", "io-stream", "io-streaming", "moe", "tool-wait", "multi-model") or o in ("windows", "wsl2") or ("out-of-core" in feats):
        _add(platform_skills, "skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md")
        if uma:
            guardrails.append("UMA shared-bus law: price CPU miss-experts + GPU + 2*NVMe_DMA against single BW_shared.")

    _add(common, "skills/common/five-gate-verification-and-negative-results/SKILL.md")
    _add(chimeras, "D4: AssociativeSplitK-Trellis")

    surprise_idx = _load_surprise_index()
    selected = [*common, *platform_skills]
    surprise_scores = {
        rel: surprise_idx[rel]["surprise_score"]
        for rel in selected
        if rel in surprise_idx
    }
    surprise_tiers = {
        rel: surprise_idx[rel]["surprise_tier"]
        for rel in selected
        if rel in surprise_idx
    }
    effectiveness_scores = {
        rel: surprise_idx[rel]["effectiveness_score"]
        for rel in selected
        if rel in surprise_idx
    }
    effectiveness_tiers = {
        rel: surprise_idx[rel]["effectiveness_tier"]
        for rel in selected
        if rel in surprise_idx
    }

    return {
        "query": {
            "vendor": v,
            "driver": d,
            "uma": uma,
            "arch": a,
            "model_features": sorted(feats),
            "os": o,
            "symptom": s,
        },
        "common_skills": common,
        "platform_skills": platform_skills,
        "surprise_scores": surprise_scores,
        "surprise_tiers": surprise_tiers,
        "effectiveness_scores": effectiveness_scores,
        "effectiveness_tiers": effectiveness_tiers,
        "chimera_blueprints": chimeras,
        "guardrails": guardrails,
    }


def run_self_test() -> int:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    assert len(ALL_36_SKILLS) == 36
    assert ALL_28_SKILLS == ALL_36_SKILLS
    surprise_idx = _load_surprise_index()
    assert len(surprise_idx) == 36, f"Expected 36 entries in skills/surprise_scores.json, got {len(surprise_idx)}"
    for rel in ALL_36_SKILLS:
        assert (repo_root / rel).is_file(), f"Missing skill in catalog: {rel}"
        assert rel in surprise_idx, f"Missing surprise score for skill: {rel}"

    # Verify every skill in ALL_36_SKILLS (except router itself) is reachable via routing queries
    reached: set[str] = {"skills/router/SKILL.md"}
    sample_queries = [
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm120", model_features=["moe", "spec"], os_name="linux", symptom="speculative"),
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm100", model_features=["tp", "mla"], os_name="linux", symptom="tp"),
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm100", model_features=["agentic"], os_name="linux", symptom="multi-agent"),
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm90", model_features=["lora"], os_name="linux", symptom="multi-model"),
        dict(vendor="apple", driver="metal", uma=True, arch="m5", model_features=["gdn", "think", "kv-quant", "vlm", "ple"], os_name="macos", symptom="vlm"),
        dict(vendor="amd", driver="vulkan", uma=True, arch="gfx1151", model_features=["moe", "out-of-core"], os_name="windows", symptom="capacity"),
        dict(vendor="intel", driver="sycl", uma=False, arch="xe2", model_features=["long-ctx"], os_name="linux", symptom="attention"),
        dict(vendor="qualcomm", driver="qnn", uma=True, arch="htp", model_features=["omni", "audio", "hexagon"], os_name="linux", symptom="cold-start"),
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm90", model_features=[], os_name="linux", symptom="launch"),
        dict(vendor="intel", driver="cpu", uma=False, arch="spr", model_features=["moe"], os_name="linux", symptom="moe"),
        dict(vendor="apple", driver="metal", uma=True, arch="m5", model_features=["kv-quant"], os_name="macos", symptom="bw"),
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm100", model_features=["rope-scaling", "softcap"], os_name="linux", symptom="bring-up"),
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm100", model_features=["structured-output"], os_name="linux", symptom="tokenizer"),
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm100", model_features=["longrope", "yarn"], os_name="linux", symptom="rope"),
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm100", model_features=[], os_name="linux", symptom="calibration"),
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm100", model_features=[], os_name="linux", symptom="serving"),
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm100", model_features=["epd"], os_name="linux", symptom="pd-disagg"),
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm100", model_features=["grammar"], os_name="linux", symptom="grammar"),
        dict(vendor="nvidia", driver="cuda", uma=False, arch="sm100", model_features=["mrl"], os_name="linux", symptom="embedding"),
        dict(vendor="riscv", driver="cpu", uma=False, arch="rv64gcv", model_features=["riscv", "diffusion-llm", "flow-matching"], os_name="linux", symptom="untrusted-loader"),
    ]
    for q in sample_queries:
        res = route_skills(**q)  # type: ignore[arg-type]
        reached.update(res["common_skills"])  # type: ignore[arg-type]
        reached.update(res["platform_skills"])  # type: ignore[arg-type]
        for s_rel in [*res["common_skills"], *res["platform_skills"]]:  # type: ignore[union-attr]
            assert s_rel in res["surprise_scores"]  # type: ignore[operator]
            assert s_rel in res["effectiveness_scores"]  # type: ignore[operator]

    # Verify Intel/AMD CPU routing does not misroute to GPU tracks and hybrid GPU+x86 co-routes x86 skill
    intel_cpu = route_skills(vendor="intel", driver="cpu", arch="spr", symptom="bw")
    assert "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md" in intel_cpu["platform_skills"]  # type: ignore[operator]
    assert "skills/platforms/vulkan-intel-xpu-webgpu/intel-xe2-sycl-and-webgpu-streaming/SKILL.md" not in intel_cpu["platform_skills"]  # type: ignore[operator]
    amd_cpu = route_skills(vendor="amd", driver="cpu", arch="zen5", symptom="moe")
    assert "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md" in amd_cpu["platform_skills"]  # type: ignore[operator]
    assert "skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline/SKILL.md" not in amd_cpu["platform_skills"]  # type: ignore[operator]
    hybrid_moe = route_skills(vendor="nvidia", driver="cuda", uma=False, arch="sm120", model_features=["moe", "out-of-core"], os_name="linux", symptom="moe")
    assert "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md" in hybrid_moe["platform_skills"]  # type: ignore[operator]
    assert "D8: CCD-Tiled-Hybrid-Expert-Fabric" in hybrid_moe["chimera_blueprints"]  # type: ignore[operator]
    apple_moe = route_skills(vendor="apple", driver="metal", uma=True, arch="m5", model_features=["moe", "out-of-core"], os_name="macos", symptom="capacity")
    assert "skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md" in apple_moe["platform_skills"]  # type: ignore[operator]
    assert "skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md" in apple_moe["platform_skills"]  # type: ignore[operator]
    assert "skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md" in apple_moe["platform_skills"]  # type: ignore[operator]
    assert "D9: ZeroCopy-UMA-NAX-Engine" in apple_moe["chimera_blueprints"]  # type: ignore[operator]
    vlm_ple = route_skills(vendor="nvidia", driver="cuda", uma=False, arch="sm100", model_features=["vlm", "ple"], os_name="linux", symptom="audio")
    assert "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md" in vlm_ple["common_skills"]  # type: ignore[operator]
    assert "D10: Disaggregated-ZeroCopy-Omni-PLE" in vlm_ple["chimera_blueprints"]  # type: ignore[operator]
    riscv_plan = route_skills(vendor="riscv", driver="cpu", arch="spacemit-k1", symptom="bw")
    assert any("riscv-rvv-and-ime-checklist.md" in g for g in riscv_plan["guardrails"])  # type: ignore[union-attr]

    missing = set(ALL_36_SKILLS) - reached
    assert not missing, f"Unreachable skills in route.py: {sorted(missing)}"
    print("OK: route.py --self-test passed (all 36 skills reachable and verified on disk).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="route.py",
        description="Route (vendor, driver, uma, arch, model_features, os, symptom) to exact skills/common and skills/platforms paths.",
    )
    p.add_argument("--vendor", default="auto", help=f"Hardware vendor ({', '.join(VALID_VENDORS)}).")
    p.add_argument("--driver", default="auto", help="Backend/driver (cuda, metal, hip, vulkan, sycl, webgpu, qnn, npu, hetero, cpu).")
    p.add_argument("--uma", action="store_true", help="Set when running on Unified Memory (Apple, Strix Halo, Spark, Tegra, SoC).")
    p.add_argument("--arch", default="", help="Microarchitecture string (e.g. sm100, sm120, gfx1151, gfx1201, m5, xe2, spr, zen5, rv64gcv).")
    p.add_argument(
        "--model-features",
        default="",
        help=(
            "Comma-separated model traits (moe,gdn,mla,dsa,swa,think,agentic,lora,multi-model,out-of-core,"
            "spec,tp,kv-quant,vlm,vision,audio,omni,tts,ple,rope-scaling,longrope,yarn,softcap,"
            "structured-output,grammar,embedding,rerank,mrl,diffusion-llm,flow-matching,pd-disagg,epd,riscv,hexagon)."
        ),
    )
    p.add_argument("--os", dest="os_name", default="linux", help="Target OS (linux, windows, wsl2, macos, ios, android).")
    p.add_argument("--symptom", default="bw", help=f"Primary profiling symptom ({', '.join(VALID_SYMPTOMS)}).")
    p.add_argument("--json", action="store_true", help="Emit JSON output.")
    p.add_argument("--self-test", action="store_true", help="Verify all 36 skills exist and are reachable.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()
    feats = [x.strip() for x in args.model_features.split(",") if x.strip()]
    try:
        plan = route_skills(
            vendor=args.vendor,
            driver=args.driver,
            uma=args.uma,
            arch=args.arch,
            model_features=feats,
            os_name=args.os_name,
            symptom=args.symptom,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(plan, indent=2))
    else:
        s_scores = plan["surprise_scores"]  # type: ignore[assignment]
        s_tiers = plan["surprise_tiers"]  # type: ignore[assignment]
        e_scores = plan["effectiveness_scores"]  # type: ignore[assignment]
        e_tiers = plan["effectiveness_tiers"]  # type: ignore[assignment]
        print("Recommended Common Skills:")
        for s in plan["common_skills"]:  # type: ignore[union-attr]
            tag = (
                f" [surprise {s_scores[s]:.1f}/10 T{s_tiers[s]} · effectiveness {e_scores[s]:.1f}/10 T{e_tiers[s]}]"  # type: ignore[index]
                if s in s_scores  # type: ignore[operator]
                else ""
            )
            print(f"  - {s}{tag}")
        print("Recommended Platform Skills:")
        for s in plan["platform_skills"]:  # type: ignore[union-attr]
            tag = (
                f" [surprise {s_scores[s]:.1f}/10 T{s_tiers[s]} · effectiveness {e_scores[s]:.1f}/10 T{e_tiers[s]}]"  # type: ignore[index]
                if s in s_scores  # type: ignore[operator]
                else ""
            )
            print(f"  - {s}{tag}")
        if plan["guardrails"]:
            print("Critical Hardware/OS Guardrails:")
            for g in plan["guardrails"]:  # type: ignore[union-attr]
                print(f"  ! {g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
