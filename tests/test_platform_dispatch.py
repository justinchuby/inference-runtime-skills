"""Regression cases for heterogeneous routing and routed GEMM row accounting."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
AMD = ROOT / "skills/platforms/amd-rocm-hip/rdna-cdna-wmma-and-vgpr-discipline"
ESTIMATOR = AMD / "scripts/expert_tile_fill.py"


def route(vendor, driver, arch):
    return json.loads(subprocess.check_output([
        sys.executable, str(ROOT / "scripts/route.py"), "--vendor", vendor,
        "--driver", driver, "--arch", arch, "--symptom", "moe", "--json",
    ]))


@pytest.mark.parametrize("driver", ["npu", "hetero"])
def test_intel_accelerator_routing(driver):
    plan = route("intel", driver, "x86_64")
    paths = " ".join(plan["platform_skills"])
    assert "intel-xe2" in paths and "heterogeneous-npu" in paths
    assert "vulkan-coopmat" not in paths
    assert any("HETERO" in text for text in plan["guardrails"])


@pytest.mark.parametrize("driver,arch", [("hip", "gfx950"), ("vulkan", "gfx1151")])
def test_amd_guardrails(driver, arch):
    plan = route("amd", driver, arch)
    notes = " ".join(plan["guardrails"])
    assert "expert_tile_fill.py" in notes
    assert ("HIP VMM" in notes) == (driver == "hip")
    assert "Default RDNA4" not in notes


def test_expert_fill_cli(tmp_path):
    counts = tmp_path / "counts.json"
    cmd = [sys.executable, str(ESTIMATOR), str(counts), "--tiles", "8"]
    counts.write_text("[29,1,1,1]", encoding="utf-8")
    result = json.loads(subprocess.check_output(cmd))
    assert result["assignments"] == 32
    assert result["candidates"][0]["padding_rows"] == 24
    counts.write_text("[1,-1]", encoding="utf-8")
    failed = subprocess.run(cmd, text=True, capture_output=True)
    assert failed.returncode == 2
    assert "counts[1]" in failed.stderr and "nonnegative" in failed.stderr
