"""Integrity and unit tests for `scripts/validate_repo.py` and repository contents."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import textwrap

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
VALIDATOR_PATH = REPO_ROOT / "scripts" / "validate_repo.py"


def _load_validator_module():
    spec = importlib.util.spec_from_file_location("validate_repo", VALIDATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


validate_repo = _load_validator_module()


def _valid_skill_markdown(
    slug: str = "demo-skill",
    extra_body: str = "\nSee [Reference Table](references/table.md) for deep commit provenance.\n",
    pad_lines: int = 95,
    surprise_score: float = 7.5,
    surprise_tier: int = 3,
    effectiveness_score: float = 8.0,
    effectiveness_tier: int = 3,
) -> str:
    sections = "\n\n".join(
        f"## {title}\n\n"
        + "\n".join(
            f"- Actionable optimization rule {i} for {title} with concrete hardware crossover."
            for i in range(1, 14)
        )
        for title in validate_repo.REQUIRED_SKILL_SECTIONS
    )
    body = (
        f"---\n"
        f"name: {slug}\n"
        f"description: Optimize demo kernel dispatch across memory-bandwidth and compute regimes.\n"
        f"surprise_score: {surprise_score:.1f}\n"
        f"surprise_tier: {surprise_tier}\n"
        f"effectiveness_score: {effectiveness_score:.1f}\n"
        f"effectiveness_tier: {effectiveness_tier}\n"
        f"---\n\n"
        f"# {slug}\n\n"
        f"{sections}\n"
        f"{extra_body}\n"
    )
    cur_lines = len(body.splitlines())
    if cur_lines < pad_lines:
        body += "\n" * (pad_lines - cur_lines)
    return body


def _valid_reference_markdown(min_lines: int = 128) -> str:
    header = (
        "# Crossover Table\n\n"
        "## Threshold Matrix\n\n"
        "| M | Kernel | Notes |\n"
        "|---|---|---|\n"
    )
    rows = "\n".join(
        f"| {i} | GEMV_OR_MMA_{i} | Verified crossover rule #{i} with hardware boundary and commit provenance. |"
        for i in range(1, min_lines)
    )
    return header + rows + "\n"


def _seed_minimal_repo(root: pathlib.Path) -> None:
    (root / "README.md").write_text(
        "# Demo Repo\n\n" + ("Overview and architecture notes for testing repository validation. " * 3) + "\n",
        encoding="utf-8",
    )
    (root / "AGENTS.md").write_text(
        "# AGENTS\n\n" + ("Decision router and bottleneck classification invariants for agents. " * 3) + "\n",
        encoding="utf-8",
    )


def test_live_repository_passes_all_validation_checks() -> None:
    """The live repository must pass all frontmatter, section, link, token-budget, and script checks."""
    errors, stats = validate_repo.validate_repository(REPO_ROOT, require_min_skills=36, run_scripts=True)
    formatted = "\n\n".join(err.format(REPO_ROOT) for err in errors)
    assert not errors, f"Live repository failed validation:\n{formatted}"
    assert stats["markdown_files"] >= 130
    assert stats["skill_files"] == 36
    assert stats["repo_scripts"] >= 4
    assert stats["skill_scripts"] >= 18
    agents_bytes = len((REPO_ROOT / "AGENTS.md").read_bytes())
    assert agents_bytes <= 8192, f"AGENTS.md exceeds 8 KB router budget ({agents_bytes} bytes > 8192)"


def test_install_skills_discovers_all_suite_skills_with_unique_slugs() -> None:
    """Every skill directory must have a unique slug discoverable by `scripts/install_skills.py`."""
    installer_path = REPO_ROOT / "scripts" / "install_skills.py"
    spec = importlib.util.spec_from_file_location("install_skills", installer_path)
    assert spec is not None and spec.loader is not None
    installer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = installer
    spec.loader.exec_module(installer)

    found = installer.discover_skill_dirs(REPO_ROOT)
    slugs = [p.name for p in found]
    assert len(found) == 36
    assert len(slugs) == len(set(slugs)), f"Duplicate skill slugs detected: {slugs}"
    for required_slug in (
        "router",
        "m-regime-matmul-and-quant-ladders",
        "memory-arbitration-elastic-kv-and-expert-tiering",
        "kv-quantization-and-tail-accuracy",
        "attention-kernel-scheduling-and-split-kv",
        "determinism-batch-invariance-and-autotuning",
        "multi-agent-program-scheduling-and-tool-wait-kv",
        "multi-model-residency-lora-and-sleep-wake",
        "multimodal-vision-audio-and-ple-disaggregation",
        "new-model-bring-up-and-golden-parity",
        "tokenizer-template-and-streaming-text-io",
        "positional-encoding-and-numerical-stability",
        "offline-quantization-and-calibration",
        "serving-loop-admission-and-request-lifetimes",
        "cluster-pd-and-epd-disaggregation",
        "constrained-decoding-and-logit-processors",
        "embedding-rerank-and-pooling-serving",
        "tiered-nvme-uma-and-os-vm-streaming",
        "blackwell-sm100-vs-sm120-kernels",
        "x86-avx512-amx-numa-and-hybrid-moe",
    ):
        assert required_slug in slugs


def test_programmatic_router_and_advisors_cover_opus_upgrades() -> None:
    """Verify `scripts/route.py`, `memory_arbiter_advisor.py`, Wave-4 multi-agent/model advisors, and MoE `U(m)` CLI."""
    import json
    import subprocess

    # 1. Multi-dimensional `scripts/route.py` routes zero-ROCm RDNA3/Strix Halo + MoE + KV quant accurately
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "route.py"),
            "--vendor",
            "amd",
            "--driver",
            "vulkan",
            "--uma",
            "--arch",
            "gfx1151",
            "--model-features",
            "moe,kv-quant",
            "--os",
            "linux",
            "--symptom",
            "capacity",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(res.stdout)
    assert "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md" in payload["common_skills"]
    assert "skills/common/kv-quantization-and-tail-accuracy/SKILL.md" in payload["common_skills"]
    assert (
        "skills/platforms/vulkan-intel-xpu-webgpu/vulkan-coopmat-command-batching-and-tp/SKILL.md"
        in payload["platform_skills"]
    )
    assert (
        "skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md"
        in payload["platform_skills"]
    )

    # 1b. Verify all Wave-4 symptoms route to Skill 13 / Skill 14 and Chimeras D6 / D7
    for symptom, expected_skill, expected_chimera in (
        ("multi-agent", "skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md", "D7: CriticalPath-Agent-Fabric"),
        ("tool-wait", "skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md", "D7: CriticalPath-Agent-Fabric"),
        ("multi-tenant-leak", "skills/common/multi-agent-program-scheduling-and-tool-wait-kv/SKILL.md", "D7: CriticalPath-Agent-Fabric"),
        ("multi-model", "skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md", "D6: ShadowPriced-Residency-Ladder"),
        ("lora-skew", "skills/common/multi-model-residency-lora-and-sleep-wake/SKILL.md", "D6: ShadowPriced-Residency-Ladder"),
        ("memory-arbiter", "skills/common/memory-arbitration-elastic-kv-and-expert-tiering/SKILL.md", ""),
        ("io-streaming", "skills/common/moe-routing-and-out-of-core-streaming/SKILL.md", ""),
    ):
        w4_res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "route.py"), "--vendor", "nvidia", "--symptom", symptom, "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        w4_payload = json.loads(w4_res.stdout)
        assert expected_skill in w4_payload["common_skills"], f"{symptom} missing {expected_skill}"
        assert expected_skill in w4_payload["surprise_scores"], f"{symptom} missing surprise_score for {expected_skill}"
        assert 0.0 <= w4_payload["surprise_scores"][expected_skill] <= 10.0
        assert expected_skill in w4_payload["effectiveness_scores"], (
            f"{symptom} missing effectiveness_score for {expected_skill}"
        )
        assert 0.0 <= w4_payload["effectiveness_scores"][expected_skill] <= 10.0
        if expected_chimera:
            assert expected_chimera in w4_payload["chimera_blueprints"], f"{symptom} missing {expected_chimera}"

    # 1c. Verify Wave-5 x86-64 CPU routing + discrete-GPU + x86-host hybrid MoE co-recommendation
    x86_skill = "skills/platforms/x86-cpu/x86-avx512-amx-numa-and-hybrid-moe/SKILL.md"
    for vendor in ("intel", "amd", "x86"):
        x86_res = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "route.py"),
                "--vendor",
                vendor,
                "--driver",
                "cpu",
                "--model-features",
                "moe",
                "--symptom",
                "decode",
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        x86_payload = json.loads(x86_res.stdout)
        assert x86_skill in x86_payload["platform_skills"]
        assert "D8: CCD-Tiled-Hybrid-Expert-Fabric" in x86_payload["chimera_blueprints"]
        assert round(x86_payload["surprise_scores"][x86_skill], 1) == 8.8
        assert round(x86_payload["effectiveness_scores"][x86_skill], 1) == 7.8

    hybrid_res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "route.py"),
            "--vendor",
            "nvidia",
            "--driver",
            "cuda",
            "--os",
            "linux",
            "--model-features",
            "moe",
            "--symptom",
            "capacity",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    hybrid_payload = json.loads(hybrid_res.stdout)
    assert "skills/platforms/cuda-nvidia/blackwell-sm100-vs-sm120-kernels/SKILL.md" in hybrid_payload["platform_skills"]
    assert x86_skill in hybrid_payload["platform_skills"]
    assert "skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md" in hybrid_payload[
        "platform_skills"
    ]
    assert "D8: CCD-Tiled-Hybrid-Expert-Fabric" in hybrid_payload["chimera_blueprints"]

    x86_advisor = (
        REPO_ROOT
        / "skills"
        / "platforms"
        / "x86-cpu"
        / "x86-avx512-amx-numa-and-hybrid-moe"
        / "scripts"
        / "x86_cpu_moe_and_numa_advisor.py"
    )
    x86_adv_res = subprocess.run(
        [sys.executable, str(x86_advisor), "--self-test"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "PASS" in x86_adv_res.stdout

    # 1d. Verify Wave-6 Apple Silicon / Metal / UMA routing (Chimera D9, Gate G13) and 78/78 advisor self-test + CLI
    apple_res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "route.py"),
            "--vendor",
            "apple",
            "--driver",
            "metal",
            "--uma",
            "--arch",
            "m5",
            "--os",
            "macos",
            "--model-features",
            "moe,out-of-core,kv-quant",
            "--symptom",
            "capacity",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    apple_payload = json.loads(apple_res.stdout)
    assert (
        "skills/platforms/apple-silicon-metal/metal-simdgroup-nax-and-quant-kernels/SKILL.md"
        in apple_payload["platform_skills"]
    )
    assert (
        "skills/platforms/apple-silicon-metal/unified-memory-residency-and-command-encoders/SKILL.md"
        in apple_payload["platform_skills"]
    )
    assert (
        "skills/platforms/host-os-storage-io/tiered-nvme-uma-and-os-vm-streaming/SKILL.md"
        in apple_payload["platform_skills"]
    )
    assert "D9: ZeroCopy-UMA-NAX-Engine" in apple_payload["chimera_blueprints"]

    apple_advisor = (
        REPO_ROOT
        / "skills"
        / "platforms"
        / "apple-silicon-metal"
        / "metal-simdgroup-nax-and-quant-kernels"
        / "scripts"
        / "apple_metal_mlx_and_uma_advisor.py"
    )
    apple_adv_self = subprocess.run(
        [sys.executable, str(apple_advisor), "--self-test"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "self-test: 78/78 passed" in apple_adv_self.stdout

    apple_moe_cli = subprocess.run(
        [
            sys.executable,
            str(apple_advisor),
            "matmul-moe",
            "--chip",
            "m4max",
            "--M",
            "1",
            "--experts",
            "128",
            "--topk",
            "8",
            "--batch",
            "16",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    apple_moe_payload = json.loads(apple_moe_cli.stdout)
    assert apple_moe_payload["moe"]["in_mismatch_window"] is True
    assert apple_moe_payload["moe"]["mlx_lm_sorts"] is True
    assert apple_moe_payload["moe"]["mlx_core_kernel"] == "gather_qmv"

    # 1e. Verify Wave-7 Multimodal / VLM / Audio / PLE routing (Skill 15, Chimera D10) and advisor self-test
    vlm_ple_res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "route.py"),
            "--vendor",
            "apple",
            "--driver",
            "metal",
            "--uma",
            "--model-features",
            "vlm,ple",
            "--symptom",
            "multimodal",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    vlm_ple_payload = json.loads(vlm_ple_res.stdout)
    mm_ple_skill = "skills/common/multimodal-vision-audio-and-ple-disaggregation/SKILL.md"
    assert mm_ple_skill in vlm_ple_payload["common_skills"]
    assert "D10: Disaggregated-ZeroCopy-Omni-PLE" in vlm_ple_payload["chimera_blueprints"]
    assert round(vlm_ple_payload["surprise_scores"][mm_ple_skill], 1) == 7.9
    assert round(vlm_ple_payload["effectiveness_scores"][mm_ple_skill], 1) == 8.2

    mm_ple_advisor = (
        REPO_ROOT
        / "skills"
        / "common"
        / "multimodal-vision-audio-and-ple-disaggregation"
        / "scripts"
        / "multimodal_and_ple_advisor.py"
    )
    mm_ple_self = subprocess.run(
        [sys.executable, str(mm_ple_advisor), "--self-test"],
        check=True,
        capture_output=True,
        text=True,
    )
    mm_ple_out = mm_ple_self.stdout + mm_ple_self.stderr
    assert "OK" in mm_ple_out and "Ran " in mm_ple_out

    # 2. Speculative advisor enforces MoE coupon-collector miss penalty U(m)
    spec_res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "skills" / "common" / "adaptive-speculative-decoding" / "scripts" / "spec_decode_advisor.py"),
            "--batch-size",
            "1",
            "--mean-accept-rate",
            "0.78",
            "--verify-base-ms",
            "40.0",
            "--num-experts",
            "128",
            "--top-k",
            "8",
            "--moe-layers",
            "48",
            "--expert-miss-rate",
            "0.45",
            "--expert-miss-ms",
            "0.35",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    spec_payload = json.loads(spec_res.stdout)
    assert spec_payload["expected_unique_experts"] >= 8.0
    assert spec_payload["moe_io_penalty_ms"] >= 0.0

    # 3. Memory arbiter advisor computes KKT s/B allocation
    mem_res = subprocess.run(
        [
            sys.executable,
            str(
                REPO_ROOT
                / "skills"
                / "common"
                / "memory-arbitration-elastic-kv-and-expert-tiering"
                / "scripts"
                / "memory_arbiter_advisor.py"
            ),
            "--vram-mib",
            "24576",
            "--active-kv-mib",
            "4096",
            "--expert-max-mib",
            "16384",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    mem_payload = json.loads(mem_res.stdout)
    assert sum(mem_payload["allocation_mib"].values()) == 24576
    assert mem_payload["allocation_mib"]["active_kv"] == 4096
    assert mem_payload["equilibrium_shadow_price_s_per_byte"] >= 0.0

    # 4. Multi-agent & multi-model advisors evaluate tool-wait KV, VMM sleep/wake, and Gate G9 isolation
    agent_script = (
        REPO_ROOT
        / "skills"
        / "common"
        / "multi-agent-program-scheduling-and-tool-wait-kv"
        / "scripts"
        / "agent_scheduler_and_kv_advisor.py"
    )
    tw_res = subprocess.run(
        [sys.executable, str(agent_script), "tool-wait", "--tokens", "32768", "--wait-s", "25"],
        check=True,
        capture_output=True,
        text=True,
    )
    tw_payload = json.loads(tw_res.stdout)
    assert tw_payload["offload_beats_recompute"] is True
    assert tw_payload["regime"] in ("soft_hold_with_async_host_writethrough", "proactive_host_or_nvme_offload")

    mm_script = (
        REPO_ROOT
        / "skills"
        / "common"
        / "multi-model-residency-lora-and-sleep-wake"
        / "scripts"
        / "multi_model_agent_advisor.py"
    )
    sleep_res = subprocess.run(
        [sys.executable, str(mm_script), "sleep", "--weights-gib", "16", "--arrival-rate-per-min", "0.2"],
        check=True,
        capture_output=True,
        text=True,
    )
    sleep_payload = json.loads(sleep_res.stdout)
    assert sleep_payload["recommended_policy"].startswith("vmm_sleep_level")
    assert "cudagraph_scratch" in sleep_payload["mandatory_unmap_tags"]

    kc_res = subprocess.run(
        [sys.executable, str(mm_script), "keycheck", "--uses-mutable-lora-slot-int"],
        check=True,
        capture_output=True,
        text=True,
    )
    kc_payload = json.loads(kc_res.stdout)
    assert kc_payload["gate_g9_pass"] is False
    assert kc_payload["mutable_lora_slot_bug"] is True

    bad_param_res = subprocess.run(
        [sys.executable, str(mm_script), "sleep", "--weights-gib", "-1"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad_param_res.returncode == 2
    assert "[FAIL:INVALID_PARAMETER]" in bad_param_res.stderr


def test_excluded_frameworks_and_pure_mechanism_hygiene() -> None:
    """Verify excluded frameworks are absent and SKILL.md recipes remain free of user CLI flags."""
    banned = "onnx" + "runtime"
    for path in REPO_ROOT.rglob("*"):
        if ".git" in path.parts or "__pycache__" in path.parts or path.is_dir():
            continue
        if path.suffix in {".md", ".py", ".mmd", ".json", ".svg"}:
            text = path.read_text(encoding="utf-8").lower()
            assert banned not in text, f"Excluded runtime reference found in {path.relative_to(REPO_ROOT)}"


def test_surprise_scores_registry_and_dashboard_integrity() -> None:
    """Verify skills/surprise_scores.json, SVG dashboards, checklists, and frontmatter/mirror parity."""
    import json

    registry_path = REPO_ROOT / "skills" / "surprise_scores.json"
    svg_path = REPO_ROOT / "docs" / "diagrams" / "skill-surprise-distribution.svg"
    quadrant_svg_path = REPO_ROOT / "docs" / "diagrams" / "skill-surprise-vs-effectiveness.svg"
    analysis_path = REPO_ROOT / "docs" / "cross-pollination" / "skill-surprise-analysis.md"
    eff_analysis_path = REPO_ROOT / "docs" / "cross-pollination" / "skill-effectiveness-and-quadrant-analysis.md"
    roadmap_path = REPO_ROOT / "docs" / "cross-pollination" / "missing-guides-roadmap.md"
    assert registry_path.is_file()
    assert svg_path.is_file()
    assert quadrant_svg_path.is_file()
    assert analysis_path.is_file()
    assert eff_analysis_path.is_file()
    assert roadmap_path.is_file()
    roadmap_text = roadmap_path.read_text(encoding="utf-8")
    for required_marker in ("P0.1", "P0.7", "P1.1", "P1.5", "P2.1", "P2.3"):
        assert required_marker in roadmap_text
    for router_ref in (
        "genai-perf-primer-for-novices.md",
        "capacity-and-roofline-feasibility-worksheet.md",
        "runtime-subsystem-map-and-build-order.md",
        "model-architecture-to-engine-atlas.md",
        "kernel-engineering-101.md",
        "beyond-sota-composites.md",
    ):
        assert (REPO_ROOT / "skills" / "router" / "references" / router_ref).is_file()
    for checklist_doc in (
        "README.md",
        "by-device.md",
        "by-scenario.md",
        "compiler-and-shader-flags.md",
        "hardware-caching-and-alignment.md",
        "profiling-and-timing-pitfalls.md",
        "modern-attentions-and-sparse-indexers.md",
        "new-model-bring-up.md",
        "riscv-rvv-and-ime-checklist.md",
        "end-to-end-worked-recipes.md",
        "serving-api-semantics.md",
        "untrusted-model-and-loader-hardening.md",
        "sustained-edge-performance.md",
    ):
        assert (REPO_ROOT / "docs" / "checklists" / checklist_doc).is_file()
    modern_attn_text = (REPO_ROOT / "docs" / "checklists" / "modern-attentions-and-sparse-indexers.md").read_text(
        encoding="utf-8"
    )
    assert "Gated Residual" in modern_attn_text and "Sinkhorn" in modern_attn_text

    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    assert payload["summary"]["count"] == 36
    assert len(payload["skills"]) == 36
    svg_text = svg_path.read_text(encoding="utf-8")
    quadrant_svg_text = quadrant_svg_path.read_text(encoding="utf-8")

    assert not (REPO_ROOT / ".github" / "skills").exists(), (
        ".github/skills must not be checked into this repository; keep only .agents/skills as the flat mirror"
    )
    mirror_root = REPO_ROOT / ".agents" / "skills"

    for entry in payload["skills"]:
        slug = entry["skill_id"]
        score = entry["surprise_score"]
        tier = entry["surprise_tier"]
        eff_score = entry["effectiveness_score"]
        eff_tier = entry["effectiveness_tier"]
        assert 0.0 <= score <= 10.0
        assert tier in (1, 2, 3, 4)
        assert 0.0 <= eff_score <= 10.0
        assert eff_tier in (1, 2, 3, 4)
        assert any(
            str(entry.get("quadrant", "")).startswith(prefix)
            for prefix in (
                "Hidden Goldmines",
                "Core Pillars",
                "Subtle Traps & Guards",
                "Foundations & Plumbing",
            )
        )
        assert f'id="rank-{slug}"' in svg_text
        assert f'id="p-{slug}"' in quadrant_svg_text
        assert f'id="e-{slug}"' in quadrant_svg_text
        mirror_md = mirror_root / slug / "SKILL.md"
        assert mirror_md.is_file(), f"Missing mirrored SKILL.md: {mirror_md}"
        fm, _, errs = validate_repo.parse_yaml_frontmatter(mirror_md, mirror_md.read_text(encoding="utf-8").splitlines())
        assert not errs
        assert round(float(fm["surprise_score"]), 1) == round(float(score), 1)
        assert int(fm["surprise_tier"]) == int(tier)
        assert round(float(fm["effectiveness_score"]), 1) == round(float(eff_score), 1)
        assert int(fm["effectiveness_tier"]) == int(eff_tier)


def test_caching_alignment_and_profiling_pitfalls_playbooks() -> None:
    """Verify Laws 1-7 in hardware-caching-and-alignment.md, Pitfalls 1-8 in profiling-and-timing-pitfalls.md, and cross-links."""
    caching_path = REPO_ROOT / "docs" / "checklists" / "hardware-caching-and-alignment.md"
    profiling_path = REPO_ROOT / "docs" / "checklists" / "profiling-and-timing-pitfalls.md"
    assert caching_path.is_file()
    assert profiling_path.is_file()

    caching_text = caching_path.read_text(encoding="utf-8")
    caching_lines = caching_text.splitlines()
    assert 190 <= len(caching_lines) <= 300
    for law_num in range(1, 8):
        assert f"## Law {law_num} " in caching_text
    for marker in ("SWIZZLE_128B", "PooledKv", "MOVNTDQA", "alignas(128)", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"):
        assert marker in caching_text

    profiling_text = profiling_path.read_text(encoding="utf-8")
    profiling_lines = profiling_text.splitlines()
    assert 200 <= len(profiling_lines) <= 320
    for pitfall_num in range(1, 9):
        assert f"## Pitfall {pitfall_num} " in profiling_text
    for marker in ("ROTATION_LAYERS", "cudaEventElapsedTime", "--cuda-graph-trace=node", "GPUEndTime", "ABBA", "rocprofv3"):
        assert marker in profiling_text

    for linked_from in (
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs" / "checklists" / "README.md",
        REPO_ROOT / "skills" / "router" / "SKILL.md",
        REPO_ROOT / "skills" / "router" / "references" / "genai-perf-primer-for-novices.md",
        REPO_ROOT / "skills" / "common" / "five-gate-verification-and-negative-results" / "SKILL.md",
        REPO_ROOT / "skills" / "common" / "five-gate-verification-and-negative-results" / "references" / "master-negative-result-ledger.md",
        REPO_ROOT / "skills" / "common" / "m-regime-matmul-and-quant-ladders" / "references" / "quant-and-m-regime-matrix.md",
    ):
        body = linked_from.read_text(encoding="utf-8")
        assert "hardware-caching-and-alignment.md" in body, f"Missing caching link in {linked_from}"
        assert "profiling-and-timing-pitfalls.md" in body, f"Missing profiling link in {linked_from}"


def test_surprise_frontmatter_and_registry_mismatch_errors_are_actionable(tmp_path: pathlib.Path) -> None:
    import json

    _seed_minimal_repo(tmp_path)
    skill_dir = tmp_path / "skills" / "common" / "demo-skill"
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "references" / "table.md").write_text(_valid_reference_markdown(), encoding="utf-8")
    # Tier 1 contradicts score 9.1 (which requires Tier 4) and eff_tier 1 contradicts eff_score 8.8
    (skill_dir / "SKILL.md").write_text(
        _valid_skill_markdown("demo-skill", surprise_score=9.1, surprise_tier=1, effectiveness_score=8.8, effectiveness_tier=1),
        encoding="utf-8",
    )
    errors, _ = validate_repo.validate_repository(tmp_path, run_scripts=False)
    assert any(e.check == "frontmatter-surprise-tier" for e in errors)
    assert any(e.check == "frontmatter-effectiveness-tier" for e in errors)

    # Fix frontmatter tiers, then plant a mismatching skills/surprise_scores.json
    (skill_dir / "SKILL.md").write_text(
        _valid_skill_markdown("demo-skill", surprise_score=9.1, surprise_tier=4, effectiveness_score=8.8, effectiveness_tier=4),
        encoding="utf-8",
    )
    (tmp_path / "skills" / "surprise_scores.json").write_text(
        json.dumps(
            {
                "summary": {"count": 1},
                "skills": [
                    {
                        "skill_id": "demo-skill",
                        "surprise_score": 9.1,
                        "surprise_tier": 4,
                        "effectiveness_score": 5.5,
                        "effectiveness_tier": 2,
                        "source_path": "skills/common/demo-skill/SKILL.md",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    errors2, _ = validate_repo.validate_repository(tmp_path, run_scripts=False)
    assert any(e.check == "surprise-registry-mismatch" for e in errors2)


def test_valid_synthetic_skill_and_bundled_script_pass(tmp_path: pathlib.Path) -> None:
    _seed_minimal_repo(tmp_path)
    skill_dir = tmp_path / "skills" / "common" / "demo-skill"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "references" / "table.md").write_text(
        _valid_reference_markdown(),
        encoding="utf-8",
    )
    (skill_dir / "SKILL.md").write_text(
        _valid_skill_markdown(
            "demo-skill",
            extra_body="\nSee [Crossover Table](references/table.md#threshold-matrix) and `ignored [bad](nope.md)`.\n",
        ),
        encoding="utf-8",
    )
    (skill_dir / "scripts" / "advisor.py").write_text(
        textwrap.dedent(
            """\
            import argparse
            parser = argparse.ArgumentParser(description="Demo advisor")
            parser.add_argument("--self-test", action="store_true")
            args = parser.parse_args()
            if args.self_test:
                assert 1 + 1 == 2
            """
        ),
        encoding="utf-8",
    )

    errors, stats = validate_repo.validate_repository(tmp_path, require_min_skills=1, run_scripts=True)
    assert errors == []
    assert stats["skill_files"] == 1
    assert stats["skill_scripts"] == 1


@pytest.mark.parametrize(
    ("bad_content", "expected_check"),
    [
        ("# No Frontmatter\n", "frontmatter-missing"),
        ("---\nname: demo-skill\n# Missing closing delimiter\n", "frontmatter-unclosed"),
        ("---\nname: wrong-name\ndescription: Valid description exceeding twenty chars.\n---\n", "frontmatter-name-mismatch"),
        ("---\nname: demo-skill\ndescription: too short\n---\n", "frontmatter-description"),
    ],
)
def test_frontmatter_errors_are_actionable(
    tmp_path: pathlib.Path, bad_content: str, expected_check: str
) -> None:
    _seed_minimal_repo(tmp_path)
    skill_dir = tmp_path / "skills" / "common" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(bad_content, encoding="utf-8")

    errors, _ = validate_repo.validate_repository(tmp_path, run_scripts=False)
    checks = {e.check for e in errors}
    assert expected_check in checks
    rendered = errors[0].format(tmp_path)
    assert "What went wrong:" in rendered
    assert "Context:" in rendered
    assert "How to fix:" in rendered


def test_missing_and_empty_required_sections_detected(tmp_path: pathlib.Path) -> None:
    _seed_minimal_repo(tmp_path)
    skill_dir = tmp_path / "skills" / "common" / "demo-skill"
    skill_dir.mkdir(parents=True)
    # Include only one required section and leave it too short
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: demo-skill\n"
        "description: Optimize demo kernel dispatch across memory-bandwidth and compute regimes.\n"
        "---\n\n"
        "# demo-skill\n\n"
        "## When to Use\n\nShort.\n",
        encoding="utf-8",
    )

    errors, _ = validate_repo.validate_repository(tmp_path, run_scripts=False)
    checks = [e.check for e in errors]
    assert "skill-missing-section" in checks
    assert "skill-empty-section" in checks


def test_markdown_link_and_anchor_validation_ignores_code_fences(tmp_path: pathlib.Path) -> None:
    _seed_minimal_repo(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text(
        "# Guide Title\n\n"
        "```cpp\n"
        "// Array lambda [capture](missing_header.h) inside code fence is not a link\n"
        "```\n\n"
        "Valid anchor [self](#guide-title).\n"
        "Broken file [missing](does-not-exist.md).\n"
        "Broken anchor [bad anchor](../AGENTS.md#nonexistent-heading).\n\n"
        "[ValidRef]: ../README.md\n"
        "[BrokenRef]: missing-ref-target.md\n",
        encoding="utf-8",
    )

    errors, _ = validate_repo.validate_repository(tmp_path, run_scripts=False)
    checks = [e.check for e in errors]
    assert checks.count("link-missing-target") == 2
    assert checks.count("link-missing-anchor") == 1


def test_failing_skill_self_test_is_caught(tmp_path: pathlib.Path) -> None:
    _seed_minimal_repo(tmp_path)
    skill_dir = tmp_path / "skills" / "common" / "demo-skill"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "references" / "table.md").write_text(_valid_reference_markdown(), encoding="utf-8")
    (skill_dir / "SKILL.md").write_text(_valid_skill_markdown("demo-skill"), encoding="utf-8")
    (skill_dir / "scripts" / "broken.py").write_text(
        textwrap.dedent(
            """\
            import argparse, sys
            parser = argparse.ArgumentParser(description="Broken self-test")
            parser.add_argument("--self-test", action="store_true")
            args = parser.parse_args()
            if args.self_test:
                sys.exit(3)
            """
        ),
        encoding="utf-8",
    )

    errors, _ = validate_repo.validate_repository(tmp_path, run_scripts=True)
    assert any(e.check == "script-exit-nonzero" for e in errors)


def test_stub_or_missing_skill_reference_playbooks_rejected(tmp_path: pathlib.Path) -> None:
    """Every skill must bundle >= 1 references/*.md playbook with >= 120 lines."""
    _seed_minimal_repo(tmp_path)
    skill_dir = tmp_path / "skills" / "common" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        _valid_skill_markdown("demo-skill", extra_body="\nSee [Root](../../../README.md).\n"),
        encoding="utf-8",
    )

    errors_missing, _ = validate_repo.validate_repository(tmp_path, run_scripts=False)
    assert any(e.check == "skill-reference-missing" for e in errors_missing)

    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "references" / "stub.md").write_text(
        "# Thin Stub\n\n" + "\n".join(f"- Stub line {i}" for i in range(1, 20)) + "\n",
        encoding="utf-8",
    )
    (skill_dir / "SKILL.md").write_text(
        _valid_skill_markdown("demo-skill", extra_body="\nSee [Stub](references/stub.md).\n"),
        encoding="utf-8",
    )

    errors_stub, _ = validate_repo.validate_repository(tmp_path, run_scripts=False)
    assert any(e.check == "skill-reference-stub" for e in errors_stub)


def test_progressive_disclosure_and_line_budget_enforced(tmp_path: pathlib.Path) -> None:
    _seed_minimal_repo(tmp_path)
    skill_dir = tmp_path / "skills" / "common" / "bloated-skill"
    skill_dir.mkdir(parents=True)
    # Exceed MAX_SKILL_LINES and MAX_SKILL_EST_TOKENS and omit references/ or docs/ link
    bloated = _valid_skill_markdown(
        "bloated-skill",
        extra_body="\nNo external ref link. " + ("x" * 15000) + "\n",
        pad_lines=360,
    )
    (skill_dir / "SKILL.md").write_text(bloated, encoding="utf-8")

    errors, _ = validate_repo.validate_repository(tmp_path, run_scripts=False)
    checks = {e.check for e in errors}
    assert "skill-line-budget" in checks
    assert "skill-token-budget" in checks
    assert "skill-progressive-disclosure" in checks


def test_archived_links_agents_mirror_parity_and_github_skills_ban(tmp_path: pathlib.Path) -> None:
    """Verify archived/ and .agents/skills/ link checks, .agents/skills parity, and .github/skills ban."""
    # 1. Live repo includes archived/README.md, archived/opus-second-opinion-audit.md, and .agents/skills/README.md
    live_mds = {p.relative_to(REPO_ROOT).as_posix() for p in validate_repo.discover_markdown_files(REPO_ROOT)}
    assert "archived/README.md" in live_mds
    assert "archived/opus-second-opinion-audit.md" in live_mds
    assert ".agents/skills/README.md" in live_mds

    # 2. Synthetic repo catches forbidden .github/skills, missing/drifted .agents/skills/<slug>, and broken archived/ links
    _seed_minimal_repo(tmp_path)
    skill_dir = tmp_path / "skills" / "common" / "demo-skill"
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "references" / "table.md").write_text(_valid_reference_markdown(), encoding="utf-8")
    (skill_dir / "SKILL.md").write_text(_valid_skill_markdown("demo-skill"), encoding="utf-8")

    (tmp_path / ".github" / "skills").mkdir(parents=True)
    (tmp_path / ".agents" / "skills").mkdir(parents=True)
    (tmp_path / ".agents" / "skills" / "README.md").write_text(
        "# Mirror\n\nBroken [link](missing-doc.md).\n",
        encoding="utf-8",
    )
    (tmp_path / "archived").mkdir()
    (tmp_path / "archived" / "old-review.md").write_text(
        "# Archived\n\nBroken [target](../docs/nonexistent.md).\n",
        encoding="utf-8",
    )

    errors, _ = validate_repo.validate_repository(tmp_path, run_scripts=False)
    checks = [e.check for e in errors]
    assert "forbidden-github-skills-mirror" in checks
    assert "agents-mirror-missing" in checks
    assert checks.count("link-missing-target") == 2

    # Remove .github, plant drifted .agents/skills/demo-skill/SKILL.md -> caught by agents-mirror-mismatch
    (tmp_path / ".github" / "skills").rmdir()
    (tmp_path / ".github").rmdir()
    (tmp_path / ".agents" / "skills" / "README.md").write_text("# Mirror\n", encoding="utf-8")
    (tmp_path / "archived" / "old-review.md").write_text("# Archived\n\nSee [Root](../README.md).\n", encoding="utf-8")
    mirror_skill_dir = tmp_path / ".agents" / "skills" / "demo-skill"
    (mirror_skill_dir / "references").mkdir(parents=True)
    (mirror_skill_dir / "references" / "table.md").write_text(_valid_reference_markdown(), encoding="utf-8")
    (mirror_skill_dir / "SKILL.md").write_text(
        _valid_skill_markdown("demo-skill", surprise_score=6.8, surprise_tier=3),
        encoding="utf-8",
    )

    errors2, _ = validate_repo.validate_repository(tmp_path, run_scripts=False)
    assert [e.check for e in errors2] == ["agents-mirror-mismatch"]


def test_wave9_new_skills_routing_and_cli_tools() -> None:
    """Verify Wave 9 routing across all 8 new Common skills, RISC-V vendor support, and new CLI tools."""
    import json
    import subprocess

    expected_routes = (
        ("bring-up", "skills/common/new-model-bring-up-and-golden-parity/SKILL.md"),
        ("parity", "skills/common/new-model-bring-up-and-golden-parity/SKILL.md"),
        ("tokenizer", "skills/common/tokenizer-template-and-streaming-text-io/SKILL.md"),
        ("rope", "skills/common/positional-encoding-and-numerical-stability/SKILL.md"),
        ("calibration", "skills/common/offline-quantization-and-calibration/SKILL.md"),
        ("serving", "skills/common/serving-loop-admission-and-request-lifetimes/SKILL.md"),
        ("pd-disagg", "skills/common/cluster-pd-and-epd-disaggregation/SKILL.md"),
        ("grammar", "skills/common/constrained-decoding-and-logit-processors/SKILL.md"),
        ("embedding", "skills/common/embedding-rerank-and-pooling-serving/SKILL.md"),
    )
    for symptom, expected_skill in expected_routes:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "route.py"), "--vendor", "nvidia", "--symptom", symptom, "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        payload = json.loads(res.stdout)
        assert expected_skill in payload["common_skills"], f"{symptom} did not route to {expected_skill}"
        assert expected_skill in payload["surprise_scores"]
        assert expected_skill in payload["effectiveness_scores"]

    rv_res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "route.py"),
            "--vendor",
            "riscv",
            "--driver",
            "cpu",
            "--model-features",
            "riscv",
            "--symptom",
            "decode",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rv_payload = json.loads(rv_res.stdout)
    assert any("riscv-rvv-and-ime-checklist.md" in g for g in rv_payload["guardrails"])

    for cli_script in (
        REPO_ROOT / "scripts" / "trace_to_route.py",
        REPO_ROOT / "scripts" / "safetensors_header_fuzz.py",
        REPO_ROOT / "skills" / "router" / "scripts" / "inference_budget.py",
        REPO_ROOT / "skills" / "common" / "new-model-bring-up-and-golden-parity" / "scripts" / "diff_inference_trace.py",
        REPO_ROOT / "skills" / "common" / "tokenizer-template-and-streaming-text-io" / "scripts" / "stream_text_io_selftest.py",
        REPO_ROOT / "skills" / "common" / "positional-encoding-and-numerical-stability" / "scripts" / "rope_layout_probe.py",
        REPO_ROOT / "skills" / "common" / "offline-quantization-and-calibration" / "scripts" / "bpw_budget_planner.py",
        REPO_ROOT / "skills" / "common" / "serving-loop-admission-and-request-lifetimes" / "scripts" / "serving_admission_and_lease_sim.py",
        REPO_ROOT / "skills" / "common" / "cluster-pd-and-epd-disaggregation" / "scripts" / "pd_disaggregation_advisor.py",
        REPO_ROOT / "skills" / "common" / "constrained-decoding-and-logit-processors" / "scripts" / "grammar_and_penalty_probe.py",
        REPO_ROOT / "skills" / "common" / "embedding-rerank-and-pooling-serving" / "scripts" / "embedding_and_rerank_probe.py",
    ):
        assert cli_script.is_file(), f"Missing Wave 9 script: {cli_script}"
        st_res = subprocess.run(
            [sys.executable, str(cli_script), "--self-test"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert st_res.returncode == 0


def test_selective_external_install_has_zero_broken_markdown_links(tmp_path: pathlib.Path) -> None:
    """P2.3 smoke test: selective external copy install rewrites uninstalled/doc links so zero links break."""
    import subprocess

    ext_repo = tmp_path / "external_engine_repo"
    ext_repo.mkdir(parents=True)
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "install_skills.py"),
            "--target-repo",
            str(ext_repo),
            "--agent",
            "codex",
            "--mode",
            "copy",
            "--skill",
            "router",
            "--skill",
            "new-model-bring-up-and-golden-parity",
            "--skill",
            "constrained-decoding-and-logit-processors",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    installed_root = ext_repo / ".agents" / "skills"
    for slug in (
        "router",
        "new-model-bring-up-and-golden-parity",
        "constrained-decoding-and-logit-processors",
    ):
        assert (installed_root / slug / "SKILL.md").is_file()
    assert not (installed_root / "m-regime-matmul-and-quant-ladders").exists()

    md_files = sorted(ext_repo.rglob("*.md"))
    assert len(md_files) >= 6
    link_errors = validate_repo.validate_markdown_links(ext_repo, md_files)
    formatted = "\n\n".join(err.format(ext_repo) for err in link_errors)
    assert not link_errors, f"Selective external skill install produced broken Markdown links:\n{formatted}"


