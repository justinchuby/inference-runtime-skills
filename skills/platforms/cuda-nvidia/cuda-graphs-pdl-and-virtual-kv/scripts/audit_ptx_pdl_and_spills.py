#!/usr/bin/env python3
"""Static Gate-1 auditor for CUDA PTX/SASS/ptxas logs: register spills, SM100 PDL wait presence, and hoisted ld.global.nc hazards."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any, Sequence

FUNC_DECL_RE = re.compile(r"(?:\.visible\s+\.entry\s+([A-Za-z0-9_$]+)|\.text\.([A-Za-z0-9_$]+):)")
LOCAL_MEM_RE = re.compile(r"\.local\s+\.align\s+\d+\s+\.b8\s+[A-Za-z0-9_$]+\[(\d+)\]")
PTXAS_SPILL_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
PDL_WAIT_RE = re.compile(r"\b(griddepcontrol\.wait|ACQBULK|CCTL\.IVALL|GDC\.WAIT)\b", re.IGNORECASE)
NONCOHERENT_LOAD_RE = re.compile(r"\b(ld\.global(?:\.[a-z0-9]+)*\.nc\b|LDG\.E(?:\.[A-Z0-9]+)*\.CONSTANT\b)")
SASS_PARAM_MOVE_RE = re.compile(r"\b(?:LDC|ULDC|IMAD\.MOV|MOV)(?:\.[A-Z0-9]+)*\s+(U?R\d+)\s*,.*\bc\[0x0\]\[(0x[0-9a-fA-F]+)\]")
SASS_GLOBAL_LOAD_RE = re.compile(r"\bLDG\.E(?:\.[A-Z0-9]+)*\s+U?R\d+\s*,\s*\[([^\]]+)\]")


def audit_ptx_or_sass_text(
    text: str,
    require_pdl_wait: bool = False,
    weight_param_substr: str = "weight",
    allowed_weight_param_offsets: Sequence[str] = (),
) -> dict[str, Any]:
    lines = text.splitlines()
    kernels: dict[str, dict[str, Any]] = {}
    current_kernel = "<global>"
    brace_depth = 0
    seen_wait_in_kernel = False
    tainted_param_regs: dict[str, str] = {}
    allowed_offsets = {off.lower() for off in allowed_weight_param_offsets}

    spill_stores_total = 0
    spill_loads_total = 0
    for m in PTXAS_SPILL_RE.finditer(text):
        spill_stores_total += int(m.group(1))
        spill_loads_total += int(m.group(2))

    for line_no, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        m_entry = FUNC_DECL_RE.search(stripped)
        if m_entry:
            current_kernel = m_entry.group(1) or m_entry.group(2)
            kernels.setdefault(
                current_kernel,
                {
                    "local_bytes": 0,
                    "pdl_wait_lines": [],
                    "hoisted_nc_loads_before_wait": [],
                    "sass_tainted_loads_before_acqbulk": [],
                },
            )
            seen_wait_in_kernel = False
            tainted_param_regs = {}

        brace_depth += stripped.count("{") - stripped.count("}")
        if current_kernel not in kernels:
            kernels[current_kernel] = {
                "local_bytes": 0,
                "pdl_wait_lines": [],
                "hoisted_nc_loads_before_wait": [],
                "sass_tainted_loads_before_acqbulk": [],
            }

        kinfo = kernels[current_kernel]
        m_local = LOCAL_MEM_RE.search(stripped)
        if m_local:
            kinfo["local_bytes"] += int(m_local.group(1))

        if not seen_wait_in_kernel:
            m_param = SASS_PARAM_MOVE_RE.search(stripped)
            if m_param:
                reg_name, param_off = m_param.group(1), m_param.group(2).lower()
                if param_off not in allowed_offsets:
                    tainted_param_regs[reg_name] = param_off

        if PDL_WAIT_RE.search(stripped):
            kinfo["pdl_wait_lines"].append(line_no)
            seen_wait_in_kernel = True
        elif not seen_wait_in_kernel:
            if NONCOHERENT_LOAD_RE.search(stripped):
                if weight_param_substr.lower() not in stripped.lower():
                    kinfo["hoisted_nc_loads_before_wait"].append({"line": line_no, "inst": stripped})
            m_ldg = SASS_GLOBAL_LOAD_RE.search(stripped)
            if m_ldg and weight_param_substr.lower() not in stripped.lower():
                addr_expr = m_ldg.group(1)
                used_taints = [
                    f"{reg}<-c[0x0][{off}]"
                    for reg, off in tainted_param_regs.items()
                    if re.search(rf"\b{re.escape(reg)}\b", addr_expr)
                ]
                if used_taints:
                    kinfo["sass_tainted_loads_before_acqbulk"].append(
                        {"line": line_no, "inst": stripped, "taint": used_taints}
                    )

    issues: list[str] = []
    if spill_stores_total > 0 or spill_loads_total > 0:
        issues.append(
            f"ptxas reported non-zero register spills: {spill_stores_total}B stores, {spill_loads_total}B loads."
        )

    real_kernels = {
        k: v
        for k, v in kernels.items()
        if k != "<global>"
        or v["pdl_wait_lines"]
        or v["local_bytes"]
        or v["hoisted_nc_loads_before_wait"]
        or v["sass_tainted_loads_before_acqbulk"]
    }
    for kname, kinfo in real_kernels.items():
        if kinfo["local_bytes"] > 0:
            issues.append(f"Kernel '{kname}' allocates {kinfo['local_bytes']}B of .local stack/spill memory.")
        if require_pdl_wait and not kinfo["pdl_wait_lines"]:
            issues.append(
                f"Kernel '{kname}' has ZERO 'griddepcontrol.wait' / 'ACQBULK' instructions! "
                "Check '-DCUTLASS_ENABLE_GDC_FOR_SM100=1' and arch target >= sm_90a/sm_100a."
            )
        if kinfo["pdl_wait_lines"] and kinfo["hoisted_nc_loads_before_wait"]:
            first_bad = kinfo["hoisted_nc_loads_before_wait"][0]
            issues.append(
                f"Kernel '{kname}' hoists non-coherent load ({first_bad['inst']!r} at line {first_bad['line']}) "
                f"ABOVE griddepcontrol.wait / ACQBULK (line {kinfo['pdl_wait_lines'][0]})! Strip '__restrict__' / '__ldg' from PDL input pointers."
            )
        if kinfo["pdl_wait_lines"] and kinfo["sass_tainted_loads_before_acqbulk"]:
            first_sass = kinfo["sass_tainted_loads_before_acqbulk"][0]
            issues.append(
                f"Kernel '{kname}' dereferences unwhitelisted parameter pointer {first_sass['taint']} via SASS LDG.E "
                f"({first_sass['inst']!r} at line {first_sass['line']}) BEFORE ACQBULK (line {kinfo['pdl_wait_lines'][0]})!"
            )

    return {
        "passed": len(issues) == 0,
        "spill_stores_bytes": spill_stores_total,
        "spill_loads_bytes": spill_loads_total,
        "kernels": real_kernels,
        "issues": issues,
    }


def run_self_test() -> int:
    clean_ptx = """
    ptxas info    : 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
    .visible .entry consumer_ok(.param .u64 ptr_in) {
        griddepcontrol.wait;
        ld.global.f16 %rs1, [%rd1];
        ret;
    }
    """
    ok_res = audit_ptx_or_sass_text(clean_ptx, require_pdl_wait=True)
    assert ok_res["passed"] is True, ok_res

    hoisted_bug_ptx = """
    .visible .entry consumer_race(.param .u64 ptr_in) {
        ld.global.nc.f16 %rs1, [%rd_act];
        griddepcontrol.wait;
        ret;
    }
    """
    race_res = audit_ptx_or_sass_text(hoisted_bug_ptx, require_pdl_wait=True)
    assert race_res["passed"] is False and any("ABOVE griddepcontrol.wait" in msg for msg in race_res["issues"])

    missing_gdc_macro_ptx = """
    .visible .entry sm100_silent_noop(.param .u64 ptr_in) {
        ld.global.f16 %rs1, [%rd1];
        ret;
    }
    """
    noop_res = audit_ptx_or_sass_text(missing_gdc_macro_ptx, require_pdl_wait=True)
    assert noop_res["passed"] is False and any("ZERO 'griddepcontrol.wait'" in msg for msg in noop_res["issues"])

    spill_ptx = "ptxas info : 32 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads"
    spill_res = audit_ptx_or_sass_text(spill_ptx, require_pdl_wait=False)
    assert spill_res["passed"] is False

    # Basalt SASS cuobjdump ACQBULK parameter-pointer taint check (Opus G4)
    sass_race = """
    .text.rmsnorm_pdl_consumer:
        LDC.64 R4, c[0x0][0x160] ;
        LDG.E.128 R8, [R4.64] ;
        ACQBULK ;
        EXIT ;
    """
    sass_bad = audit_ptx_or_sass_text(sass_race, require_pdl_wait=True)
    assert sass_bad["passed"] is False and any("BEFORE ACQBULK" in msg for msg in sass_bad["issues"])

    sass_whitelisted = audit_ptx_or_sass_text(sass_race, require_pdl_wait=True, allowed_weight_param_offsets=("0x160",))
    assert sass_whitelisted["passed"] is True, sass_whitelisted

    print("OK: audit_ptx_pdl_and_spills.py --self-test passed.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="audit_ptx_pdl_and_spills.py",
        description="Audit CUDA PTX/SASS/ptxas output for register spills, missing SM100 griddepcontrol.wait, and hoisted ld.global.nc hazards.",
    )
    parser.add_argument("--input", type=pathlib.Path, default=None, help="Path to .ptx, .sass, or ptxas build log file.")
    parser.add_argument("--require-pdl-wait", action="store_true", help="Fail if any kernel omits griddepcontrol.wait.")
    parser.add_argument(
        "--weight-param-substr",
        type=str,
        default="weight",
        help="Substring identifying immutable weight symbols allowed to use ld.global.nc before wait.",
    )
    parser.add_argument(
        "--allow-param-offset",
        action="append",
        default=[],
        help="Immutable weight parameter-bank offset (e.g. 0x160) allowed before SASS ACQBULK (repeatable).",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit assertions and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.input is None or not args.input.exists():
        print(
            "[FAIL:missing-input] audit_ptx_pdl_and_spills.py\n"
            f"  What went wrong: Valid --input file is required (got {str(args.input)!r}).\n"
            "  How to fix:      Pass '--input path/to/kernel.ptx' (compile with 'nvcc -ptx -Xptxas -v' or 'cuobjdump --dump-sass') or '--self-test'.",
            file=sys.stderr,
        )
        return 2

    report = audit_ptx_or_sass_text(
        args.input.read_text(encoding="utf-8", errors="replace"),
        require_pdl_wait=args.require_pdl_wait,
        weight_param_substr=args.weight_param_substr,
        allowed_weight_param_offsets=args.allow_param_offset,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
