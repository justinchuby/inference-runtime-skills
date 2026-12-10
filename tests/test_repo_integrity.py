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
        f"---\n\n"
        f"# {slug}\n\n"
        f"{sections}\n"
        f"{extra_body}\n"
    )
    cur_lines = len(body.splitlines())
    if cur_lines < pad_lines:
        body += "\n" * (pad_lines - cur_lines)
    return body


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
    """The live repository must pass all frontmatter, section, link, and script checks."""
    errors, stats = validate_repo.validate_repository(REPO_ROOT, require_min_skills=19, run_scripts=True)
    formatted = "\n\n".join(err.format(REPO_ROOT) for err in errors)
    assert not errors, f"Live repository failed validation:\n{formatted}"
    assert stats["markdown_files"] >= 55
    assert stats["skill_files"] >= 19
    assert stats["repo_scripts"] >= 2
    assert stats["skill_scripts"] >= 5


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
    assert len(found) >= 19
    assert len(slugs) == len(set(slugs)), f"Duplicate skill slugs detected: {slugs}"
    assert "router" in slugs
    assert "m-regime-matmul-and-quant-ladders" in slugs
    assert "blackwell-sm100-vs-sm120-kernels" in slugs


def test_valid_synthetic_skill_and_bundled_script_pass(tmp_path: pathlib.Path) -> None:
    _seed_minimal_repo(tmp_path)
    skill_dir = tmp_path / "skills" / "common" / "demo-skill"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "references" / "table.md").write_text(
        "# Crossover Table\n\n## Threshold Matrix\n\n| M | Kernel |\n|---|---|\n| 1 | GEMV |\n",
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
        "Broken anchor [bad anchor](../AGENTS.md#nonexistent-heading).\n",
        encoding="utf-8",
    )

    errors, _ = validate_repo.validate_repository(tmp_path, run_scripts=False)
    checks = [e.check for e in errors]
    assert checks.count("link-missing-target") == 1
    assert checks.count("link-missing-anchor") == 1


def test_failing_skill_self_test_is_caught(tmp_path: pathlib.Path) -> None:
    _seed_minimal_repo(tmp_path)
    skill_dir = tmp_path / "skills" / "common" / "demo-skill"
    (skill_dir / "scripts").mkdir(parents=True)
    (skill_dir / "references").mkdir(parents=True)
    (skill_dir / "references" / "table.md").write_text("# Table\n", encoding="utf-8")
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


def test_progressive_disclosure_and_line_budget_enforced(tmp_path: pathlib.Path) -> None:
    _seed_minimal_repo(tmp_path)
    skill_dir = tmp_path / "skills" / "common" / "bloated-skill"
    skill_dir.mkdir(parents=True)
    # Exceed MAX_SKILL_LINES and omit references/ or docs/ link
    bloated = _valid_skill_markdown("bloated-skill", extra_body="\nNo external ref link.\n", pad_lines=360)
    (skill_dir / "SKILL.md").write_text(bloated, encoding="utf-8")

    errors, _ = validate_repo.validate_repository(tmp_path, run_scripts=False)
    checks = {e.check for e in errors}
    assert "skill-line-budget" in checks
    assert "skill-progressive-disclosure" in checks
