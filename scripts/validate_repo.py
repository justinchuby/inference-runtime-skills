#!/usr/bin/env python3
"""Validate inference-runtime-skills structure, frontmatter, sections, links, and scripts.

Checks enforced:
1. Root scaffold files (`README.md`, `AGENTS.md`) exist and are non-empty.
2. Every `SKILL.md` under `skills/` has valid YAML frontmatter with `name` (matching its
   parent directory name in kebab-case) and non-empty `description`.
3. Every `SKILL.md` contains all 6 required `##` sections in full, each with substantive
   non-empty body content:
     - `When to Use`
     - `Quantitative Crossovers & Equations`
     - `Step-by-Step Optimization Recipe`
     - `Cross-Engine Evidence`
     - `Anti-Patterns & Reverted Traps`
     - `Verification Contract`
4. Every Markdown file (`README.md`, `AGENTS.md`, `docs/**/*.md`, `skills/**/*.md`,
   `archived/**/*.md`, and `.agents/skills/**/*.md` including `.agents/skills/README.md`)
   has valid internal relative file links and valid `#heading-anchor` fragments (ignoring
   fenced code blocks and inline code spans).
5. Every Python script under `scripts/` and `skills/**/scripts/` succeeds on `--help`,
   and every bundled skill script under `skills/**/scripts/` succeeds on `--self-test`.
6. `.github/skills` is absent from this repository, and when `.agents/skills` is present,
   every canonical skill under `skills/` has a matching `.agents/skills/<slug>/SKILL.md`
   with identical frontmatter and required sections.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import re
import subprocess
import sys
import urllib.parse
from typing import Sequence

REQUIRED_SKILL_SECTIONS: tuple[str, ...] = (
    "When to Use",
    "Quantitative Crossovers & Equations",
    "Step-by-Step Optimization Recipe",
    "Cross-Engine Evidence",
    "Anti-Patterns & Reverted Traps",
    "Verification Contract",
)

MIN_SKILL_LINES = 50
MAX_SKILL_LINES = 320
MAX_SKILL_EST_TOKENS = 3500
MIN_SKILL_REFERENCE_LINES = 120

KEBAB_CASE_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FENCE_OPEN_RE = re.compile(r"^(\s*)(`{3,}|~{3,})")
INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)*\1")
MARKDOWN_LINK_RE = re.compile(r"!?\[([^\]]*)\]\(([^)\r\n]+)\)")
REF_LINK_DEF_RE = re.compile(r"^\s*\[([^\]]+)\]:\s*(\S+)")


def expected_surprise_tier(score: float) -> int:
    """Map composite surprise_score in [0.0, 10.0] to canonical surprise_tier 1..4."""
    rounded = math.floor(score * 10.0 + 0.5) / 10.0
    if rounded < 4.5:
        return 1
    if rounded < 6.5:
        return 2
    if rounded < 8.3:
        return 3
    return 4


@dataclasses.dataclass(frozen=True)
class ValidationError:
    """Actionable repository validation failure with what, context, and remediation."""

    check: str
    path: pathlib.Path
    line: int | None
    problem: str
    context: str
    remediation: str

    def format(self, repo_root: pathlib.Path) -> str:
        try:
            rel_path = self.path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel_path = str(self.path)
        loc = f"{rel_path}:{self.line}" if self.line is not None else rel_path
        return (
            f"[FAIL:{self.check}] {loc}\n"
            f"  What went wrong: {self.problem}\n"
            f"  Context:         {self.context}\n"
            f"  How to fix:      {self.remediation}"
        )


def github_heading_slug(heading_text: str) -> str:
    """Convert a Markdown heading string into its GitHub-flavored anchor slug."""
    # Strip inline markdown formatting markers while keeping inner text
    cleaned = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", heading_text)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = cleaned.strip().lower()
    # Keep alphanumeric, spaces, hyphens, and underscores (GitHub slug behavior)
    cleaned = re.sub(r"[^\w\s-]", "", cleaned, flags=re.UNICODE)
    cleaned = re.sub(r"\s", "-", cleaned)
    return cleaned


def collect_markdown_headings(lines: Sequence[str]) -> tuple[list[tuple[int, int, str]], set[str]]:
    """Return `(line_no, level, title)` headings and deduplicated GitHub anchor slugs."""
    headings: list[tuple[int, int, str]] = []
    slug_counts: dict[str, int] = {}
    anchors: set[str] = set()

    in_fence = False
    fence_marker = ""

    for idx, raw_line in enumerate(lines, start=1):
        fence_match = FENCE_OPEN_RE.match(raw_line)
        if fence_match:
            marker = fence_match.group(2)
            if not in_fence:
                in_fence = True
                fence_marker = marker[0] * len(marker)
                continue
            if marker[0] == fence_marker[0] and len(marker) >= len(fence_marker):
                in_fence = False
                fence_marker = ""
                continue
        if in_fence:
            continue

        m = HEADING_RE.match(raw_line)
        if m:
            level = len(m.group(1))
            title = re.sub(r"\s+#+\s*$", "", m.group(2)).strip()
            headings.append((idx, level, title))
            base_slug = github_heading_slug(title)
            if base_slug:
                seen = slug_counts.get(base_slug, 0)
                slug = base_slug if seen == 0 else f"{base_slug}-{seen}"
                slug_counts[base_slug] = seen + 1
                anchors.add(slug)

    return headings, anchors


def parse_yaml_frontmatter(
    skill_path: pathlib.Path, lines: Sequence[str]
) -> tuple[dict[str, str], int, list[ValidationError]]:
    """Parse top-of-file YAML frontmatter using stdlib only."""
    errors: list[ValidationError] = []
    if not lines or lines[0].strip() != "---":
        first_preview = lines[0][:80] if lines else "<empty file>"
        errors.append(
            ValidationError(
                check="frontmatter-missing",
                path=skill_path,
                line=1,
                problem="SKILL.md does not begin with a YAML frontmatter opening delimiter ('---').",
                context=f"Line 1 starts with {first_preview!r}.",
                remediation=(
                    "Add a YAML frontmatter block at line 1 bounded by '---' lines containing "
                    "'name: <skill-folder-name>' and 'description: <one-paragraph summary>'."
                ),
            )
        )
        return {}, 0, errors

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        errors.append(
            ValidationError(
                check="frontmatter-unclosed",
                path=skill_path,
                line=1,
                problem="YAML frontmatter starts with '---' on line 1 but has no closing '---' delimiter.",
                context=f"Scanned {len(lines)} lines without finding a closing '---'.",
                remediation="Close the YAML frontmatter block with a standalone '---' line before the H1 heading.",
            )
        )
        return {}, 0, errors

    fields: dict[str, str] = {}
    idx = 1
    while idx < end_idx:
        raw = lines[idx]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        if ":" not in raw or raw[:1].isspace():
            errors.append(
                ValidationError(
                    check="frontmatter-syntax",
                    path=skill_path,
                    line=idx + 1,
                    problem="Malformed YAML frontmatter entry (expected top-level 'key: value').",
                    context=f"Offending line: {raw!r}",
                    remediation="Format each frontmatter entry as 'key: value' (or folded '>' / literal '|' block).",
                )
            )
            idx += 1
            continue

        key, rest = raw.split(":", 1)
        key = key.strip()
        val = rest.strip()
        if val in (">", "|", ">-", "|-"):
            block_lines: list[str] = []
            idx += 1
            while idx < end_idx and (not lines[idx].strip() or lines[idx][:1].isspace()):
                block_lines.append(lines[idx].strip())
                idx += 1
            joiner = " " if val.startswith(">") else "\n"
            fields[key] = joiner.join(part for part in block_lines if part).strip()
            continue

        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1].strip()
        fields[key] = val
        idx += 1

    return fields, end_idx + 1, errors


def validate_skill_file(skill_path: pathlib.Path) -> list[ValidationError]:
    """Validate frontmatter and required sections of one SKILL.md file."""
    errors: list[ValidationError] = []
    text = skill_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    fields, body_start_line, fm_errors = parse_yaml_frontmatter(skill_path, lines)
    errors.extend(fm_errors)
    if fm_errors:
        return errors

    expected_name = skill_path.parent.name
    actual_name = fields.get("name", "").strip()
    if not actual_name:
        errors.append(
            ValidationError(
                check="frontmatter-name",
                path=skill_path,
                line=1,
                problem="Missing or empty 'name' field in YAML frontmatter.",
                context=f"Found keys: {sorted(fields.keys())}; expected name={expected_name!r}.",
                remediation=f"Add 'name: {expected_name}' inside the YAML frontmatter block.",
            )
        )
    elif actual_name != expected_name or not KEBAB_CASE_RE.match(actual_name):
        errors.append(
            ValidationError(
                check="frontmatter-name-mismatch",
                path=skill_path,
                line=1,
                problem="Frontmatter 'name' must be kebab-case and match the skill directory name.",
                context=f"Frontmatter name={actual_name!r}, skill directory={expected_name!r}.",
                remediation=f"Set 'name: {expected_name}' in {skill_path.name} (and ensure the folder is kebab-case).",
            )
        )

    description = fields.get("description", "").strip()
    if len(description) < 20:
        errors.append(
            ValidationError(
                check="frontmatter-description",
                path=skill_path,
                line=1,
                problem="Missing or overly short 'description' field in YAML frontmatter.",
                context=f"Current description ({len(description)} chars): {description!r}",
                remediation=(
                    "Provide a clear, >=20-character 'description' stating what the skill optimizes "
                    "and when coding agents should invoke it."
                ),
            )
        )

    raw_score = fields.get("surprise_score", "").strip()
    parsed_score: float | None = None
    if not raw_score:
        errors.append(
            ValidationError(
                check="frontmatter-surprise-score",
                path=skill_path,
                line=1,
                problem="Missing or empty 'surprise_score' field in YAML frontmatter.",
                context=f"Found keys: {sorted(fields.keys())}.",
                remediation="Add 'surprise_score: <0.0..10.0>' inside the YAML frontmatter block matching skills/surprise_scores.json.",
            )
        )
    else:
        try:
            candidate_score = float(raw_score)
            if not math.isfinite(candidate_score) or candidate_score < 0.0 or candidate_score > 10.0:
                raise ValueError("out of [0.0, 10.0] range")
            parsed_score = candidate_score
        except ValueError:
            errors.append(
                ValidationError(
                    check="frontmatter-surprise-score",
                    path=skill_path,
                    line=1,
                    problem="Invalid 'surprise_score' in YAML frontmatter (expected finite float in 0.0..10.0).",
                    context=f"surprise_score={raw_score!r}",
                    remediation="Set 'surprise_score' to a numeric value between 0.0 and 10.0 (e.g. 'surprise_score: 8.5').",
                )
            )

    raw_tier = fields.get("surprise_tier", "").strip()
    if not raw_tier:
        errors.append(
            ValidationError(
                check="frontmatter-surprise-tier",
                path=skill_path,
                line=1,
                problem="Missing or empty 'surprise_tier' field in YAML frontmatter.",
                context=f"Found keys: {sorted(fields.keys())}.",
                remediation="Add 'surprise_tier: <1..4>' inside the YAML frontmatter block (<4.5->1, 4.5..6.4->2, 6.5..8.2->3, >=8.3->4).",
            )
        )
    else:
        try:
            parsed_tier = int(raw_tier)
            if str(parsed_tier) != raw_tier or parsed_tier not in (1, 2, 3, 4):
                raise ValueError("not an integer in 1..4")
            if parsed_score is not None and parsed_tier != expected_surprise_tier(parsed_score):
                exp_tier = expected_surprise_tier(parsed_score)
                errors.append(
                    ValidationError(
                        check="frontmatter-surprise-tier",
                        path=skill_path,
                        line=1,
                        problem="Frontmatter 'surprise_tier' does not match 'surprise_score' threshold band.",
                        context=f"surprise_score={parsed_score:.1f}, surprise_tier={parsed_tier}, expected_tier={exp_tier}.",
                        remediation=f"Set 'surprise_tier: {exp_tier}' (bands: <4.5->1, 4.5..6.4->2, 6.5..8.2->3, >=8.3->4).",
                    )
                )
        except ValueError:
            errors.append(
                ValidationError(
                    check="frontmatter-surprise-tier",
                    path=skill_path,
                    line=1,
                    problem="Invalid 'surprise_tier' in YAML frontmatter (expected integer 1, 2, 3, or 4).",
                    context=f"surprise_tier={raw_tier!r}",
                    remediation="Set 'surprise_tier' to 1, 2, 3, or 4 matching the composite surprise_score band.",
                )
            )

    raw_eff_score = fields.get("effectiveness_score", "").strip()
    parsed_eff_score: float | None = None
    if not raw_eff_score:
        errors.append(
            ValidationError(
                check="frontmatter-effectiveness-score",
                path=skill_path,
                line=1,
                problem="Missing or empty 'effectiveness_score' field in YAML frontmatter.",
                context=f"Found keys: {sorted(fields.keys())}.",
                remediation=(
                    "Add 'effectiveness_score: <0.0..10.0>' inside the YAML frontmatter block "
                    "matching skills/surprise_scores.json."
                ),
            )
        )
    else:
        try:
            candidate_eff = float(raw_eff_score)
            if not math.isfinite(candidate_eff) or candidate_eff < 0.0 or candidate_eff > 10.0:
                raise ValueError("out of [0.0, 10.0] range")
            parsed_eff_score = candidate_eff
        except ValueError:
            errors.append(
                ValidationError(
                    check="frontmatter-effectiveness-score",
                    path=skill_path,
                    line=1,
                    problem="Invalid 'effectiveness_score' in YAML frontmatter (expected finite float in 0.0..10.0).",
                    context=f"effectiveness_score={raw_eff_score!r}",
                    remediation="Set 'effectiveness_score' to a numeric value between 0.0 and 10.0 (e.g. 'effectiveness_score: 7.8').",
                )
            )

    raw_eff_tier = fields.get("effectiveness_tier", "").strip()
    if not raw_eff_tier:
        errors.append(
            ValidationError(
                check="frontmatter-effectiveness-tier",
                path=skill_path,
                line=1,
                problem="Missing or empty 'effectiveness_tier' field in YAML frontmatter.",
                context=f"Found keys: {sorted(fields.keys())}.",
                remediation=(
                    "Add 'effectiveness_tier: <1..4>' inside the YAML frontmatter block "
                    "(<4.5->1, 4.5..6.4->2, 6.5..8.2->3, >=8.3->4)."
                ),
            )
        )
    else:
        try:
            parsed_eff_tier = int(raw_eff_tier)
            if str(parsed_eff_tier) != raw_eff_tier or parsed_eff_tier not in (1, 2, 3, 4):
                raise ValueError("not an integer in 1..4")
            if parsed_eff_score is not None and parsed_eff_tier != expected_surprise_tier(parsed_eff_score):
                exp_eff_tier = expected_surprise_tier(parsed_eff_score)
                errors.append(
                    ValidationError(
                        check="frontmatter-effectiveness-tier",
                        path=skill_path,
                        line=1,
                        problem="Frontmatter 'effectiveness_tier' does not match 'effectiveness_score' threshold band.",
                        context=(
                            f"effectiveness_score={parsed_eff_score:.1f}, "
                            f"effectiveness_tier={parsed_eff_tier}, expected_tier={exp_eff_tier}."
                        ),
                        remediation=f"Set 'effectiveness_tier: {exp_eff_tier}' (bands: <4.5->1, 4.5..6.4->2, 6.5..8.2->3, >=8.3->4).",
                    )
                )
        except ValueError:
            errors.append(
                ValidationError(
                    check="frontmatter-effectiveness-tier",
                    path=skill_path,
                    line=1,
                    problem="Invalid 'effectiveness_tier' in YAML frontmatter (expected integer 1, 2, 3, or 4).",
                    context=f"effectiveness_tier={raw_eff_tier!r}",
                    remediation="Set 'effectiveness_tier' to 1, 2, 3, or 4 matching the composite effectiveness_score band.",
                )
            )

    headings, _ = collect_markdown_headings(lines)
    h2_sections: list[tuple[int, str]] = [(line_no, title) for line_no, level, title in headings if level == 2]
    h2_by_title: dict[str, int] = {title: line_no for line_no, title in h2_sections}
    found_titles = [title for _, title in h2_sections]

    for required in REQUIRED_SKILL_SECTIONS:
        if required not in h2_by_title:
            errors.append(
                ValidationError(
                    check="skill-missing-section",
                    path=skill_path,
                    line=body_start_line + 1 if body_start_line < len(lines) else len(lines),
                    problem=f"Missing required H2 section '## {required}'.",
                    context=f"Found H2 sections: {found_titles}",
                    remediation=(
                        f"Add exact heading '## {required}' with concrete equations, steps, or evidence. "
                        f"Required H2 sections are: {list(REQUIRED_SKILL_SECTIONS)}."
                    ),
                )
            )

    # Check non-empty body under every H2 section
    for idx, (start_line, title) in enumerate(h2_sections):
        end_line = h2_sections[idx + 1][0] - 1 if idx + 1 < len(h2_sections) else len(lines)
        section_body = "\n".join(lines[start_line:end_line]).strip()
        if title in REQUIRED_SKILL_SECTIONS and len(section_body) < 40:
            errors.append(
                ValidationError(
                    check="skill-empty-section",
                    path=skill_path,
                    line=start_line,
                    problem=f"Required section '## {title}' has insufficient content ({len(section_body)} chars).",
                    context=f"Section spans lines {start_line}..{end_line}; preview={section_body[:60]!r}.",
                    remediation=f"Populate '## {title}' with substantive, commit-grounded technical content (>=40 chars).",
                )
            )

    # Progressive disclosure & compactness check: keep SKILL.md high-signal and bounded
    line_count = len(lines)
    if line_count < MIN_SKILL_LINES or line_count > MAX_SKILL_LINES:
        errors.append(
            ValidationError(
                check="skill-line-budget",
                path=skill_path,
                line=line_count,
                problem=(
                    f"SKILL.md line count ({line_count} lines) violates the compact progressive-disclosure "
                    f"budget ({MIN_SKILL_LINES}..{MAX_SKILL_LINES} lines)."
                ),
                context=f"File {skill_path.name} has {line_count} lines.",
                remediation=(
                    f"Keep SKILL.md focused on 'What & How-To' ({MIN_SKILL_LINES}..{MAX_SKILL_LINES} lines) "
                    "and move exhaustive commit catalogs, large matrices, or deep background into 'references/' or 'docs/'."
                ),
            )
        )

    est_tokens = len(text) // 4
    if est_tokens > MAX_SKILL_EST_TOKENS:
        errors.append(
            ValidationError(
                check="skill-token-budget",
                path=skill_path,
                line=line_count,
                problem=(
                    f"SKILL.md estimated token count (~{est_tokens} tokens) exceeds MAX_SKILL_EST_TOKENS "
                    f"({MAX_SKILL_EST_TOKENS} tokens)."
                ),
                context=f"File {skill_path.name} has {len(text)} chars (~{est_tokens} tokens at 4 chars/token).",
                remediation=(
                    f"Keep SKILL.md <= {MAX_SKILL_EST_TOKENS} estimated tokens (~{MAX_SKILL_EST_TOKENS * 4} chars) "
                    "by moving extended tables and background derivations into 'references/*.md'."
                ),
            )
        )

    # Require progressive disclosure link to references/ or docs/
    has_progressive_link = False
    in_fence = False
    fence_marker = ""
    for raw_line in lines:
        fence_match = FENCE_OPEN_RE.match(raw_line)
        if fence_match:
            marker = fence_match.group(2)
            if not in_fence:
                in_fence = True
                fence_marker = marker[0] * len(marker)
                continue
            if marker[0] == fence_marker[0] and len(marker) >= len(fence_marker):
                in_fence = False
                fence_marker = ""
                continue
        if in_fence:
            continue
        scrubbed = INLINE_CODE_RE.sub("CODE", raw_line)
        for m in MARKDOWN_LINK_RE.finditer(scrubbed):
            target = m.group(2).strip()
            if "references/" in target or "docs/" in target:
                has_progressive_link = True
                break
        if has_progressive_link:
            break

    if not has_progressive_link:
        errors.append(
            ValidationError(
                check="skill-progressive-disclosure",
                path=skill_path,
                line=len(lines),
                problem="SKILL.md does not link to any deep-dive file under 'references/' or 'docs/'.",
                context=f"Scanned {len(lines)} lines in {skill_path.name} without finding a relative link to references/ or docs/.",
                remediation=(
                    "Use progressive disclosure: keep SKILL.md tight around 'What & How-To' and link to "
                    "at least one detailed table or forensic report in 'references/*.md' or '../../docs/*.md'."
                ),
            )
        )

    # Require >= 1 self-contained references/*.md playbook (>= MIN_SKILL_REFERENCE_LINES lines each)
    refs_dir = skill_path.parent / "references"
    ref_files = sorted(refs_dir.glob("*.md")) if refs_dir.is_dir() else []
    if not ref_files:
        errors.append(
            ValidationError(
                check="skill-reference-missing",
                path=skill_path,
                line=len(lines),
                problem="Skill directory does not contain any 'references/*.md' deep-dive playbook.",
                context=f"Checked directory: {refs_dir}",
                remediation=(
                    f"Add at least one self-contained 'references/<topic>.md' playbook "
                    f"(>= {MIN_SKILL_REFERENCE_LINES} lines) under {skill_path.parent.name}/references/."
                ),
            )
        )
    else:
        for ref_file in ref_files:
            ref_lines = ref_file.read_text(encoding="utf-8").splitlines()
            if len(ref_lines) < MIN_SKILL_REFERENCE_LINES:
                errors.append(
                    ValidationError(
                        check="skill-reference-stub",
                        path=ref_file,
                        line=max(len(ref_lines), 1),
                        problem=(
                            f"Skill reference playbook '{ref_file.name}' has only {len(ref_lines)} lines "
                            f"(minimum required: {MIN_SKILL_REFERENCE_LINES} lines)."
                        ),
                        context=(
                            f"File {ref_file.name} has {len(ref_lines)} lines; thin pointer stubs violate "
                            "progressive-disclosure self-containment."
                        ),
                        remediation=(
                            f"Expand {ref_file.name} into a self-contained >= {MIN_SKILL_REFERENCE_LINES}-line "
                            "playbook with lookup matrices, equations, edge cases, and commit provenance."
                        ),
                    )
                )

    return errors


def validate_markdown_links(
    repo_root: pathlib.Path, md_files: Sequence[pathlib.Path]
) -> list[ValidationError]:
    """Validate internal relative links and #heading-anchors across all Markdown files."""
    errors: list[ValidationError] = []
    anchor_cache: dict[pathlib.Path, set[str]] = {}

    def get_anchors(target_md: pathlib.Path) -> set[str]:
        resolved = target_md.resolve()
        if resolved not in anchor_cache:
            target_lines = resolved.read_text(encoding="utf-8").splitlines()
            _, slugs = collect_markdown_headings(target_lines)
            anchor_cache[resolved] = slugs
        return anchor_cache[resolved]

    for md_path in md_files:
        lines = md_path.read_text(encoding="utf-8").splitlines()
        in_fence = False
        fence_marker = ""

        for line_no, raw_line in enumerate(lines, start=1):
            fence_match = FENCE_OPEN_RE.match(raw_line)
            if fence_match:
                marker = fence_match.group(2)
                if not in_fence:
                    in_fence = True
                    fence_marker = marker[0] * len(marker)
                    continue
                if marker[0] == fence_marker[0] and len(marker) >= len(fence_marker):
                    in_fence = False
                    fence_marker = ""
                    continue
            if in_fence:
                continue

            scrubbed = INLINE_CODE_RE.sub("CODE", raw_line)
            candidates: list[tuple[str, str]] = [
                (m.group(1), m.group(2).strip()) for m in MARKDOWN_LINK_RE.finditer(scrubbed)
            ]
            ref_def_match = REF_LINK_DEF_RE.match(scrubbed)
            if ref_def_match:
                candidates.append((ref_def_match.group(1), ref_def_match.group(2).strip()))

            for label, raw_target in candidates:
                # Strip optional Markdown link title: (path/to/file.md "Title")
                if " " in raw_target and not raw_target.startswith("<"):
                    raw_target = raw_target.split(" ", 1)[0].strip()
                if raw_target.startswith("<") and raw_target.endswith(">"):
                    raw_target = raw_target[1:-1].strip()

                if not raw_target or raw_target.startswith(
                    ("http://", "https://", "mailto:", "data:", "tel:")
                ):
                    continue

                path_part, sep, fragment = raw_target.partition("#")
                path_part = urllib.parse.unquote(path_part)
                fragment = urllib.parse.unquote(fragment)

                if not path_part:
                    target_path = md_path.resolve()
                elif path_part.startswith("/"):
                    target_path = (repo_root / path_part.lstrip("/")).resolve()
                else:
                    target_path = (md_path.parent / path_part).resolve()

                try:
                    target_path.relative_to(repo_root.resolve())
                except ValueError:
                    errors.append(
                        ValidationError(
                            check="link-outside-repo",
                            path=md_path,
                            line=line_no,
                            problem=f"Markdown link [{label}]({raw_target}) resolves outside the repository root.",
                            context=f"Resolved target={target_path}, repo_root={repo_root.resolve()}.",
                            remediation="Replace the link with a repository-relative path or an inline code span.",
                        )
                    )
                    continue

                if not target_path.exists():
                    errors.append(
                        ValidationError(
                            check="link-missing-target",
                            path=md_path,
                            line=line_no,
                            problem=f"Broken relative Markdown link [{label}]({raw_target}): target does not exist.",
                            context=f"Expected file or directory at {target_path}.",
                            remediation=(
                                "Create the referenced file, fix the relative path depth ('../'), "
                                "or use an inline code span (`path/to/file`) for external/untracked paths."
                            ),
                        )
                    )
                    continue

                if sep and fragment:
                    anchor_file = target_path / "README.md" if target_path.is_dir() else target_path
                    if anchor_file.exists() and anchor_file.suffix.lower() == ".md":
                        anchors = get_anchors(anchor_file)
                        if fragment.lower() not in anchors:
                            sample = sorted(anchors)[:8]
                            errors.append(
                                ValidationError(
                                    check="link-missing-anchor",
                                    path=md_path,
                                    line=line_no,
                                    problem=(
                                        f"Broken heading anchor '#{fragment}' in link [{label}]({raw_target})."
                                    ),
                                    context=f"Available anchors in {anchor_file.name} (first 8): {sample}",
                                    remediation=(
                                        f"Update '#{fragment}' to match an actual heading slug in {anchor_file.name}, "
                                        "or add the missing section heading."
                                    ),
                                )
                            )

    return errors


def validate_surprise_registry(
    repo_root: pathlib.Path,
    skill_files: Sequence[pathlib.Path],
    require_registry: bool = False,
) -> list[ValidationError]:
    """Cross-check skills/surprise_scores.json against all SKILL.md frontmatter values."""
    errors: list[ValidationError] = []
    registry_path = repo_root / "skills" / "surprise_scores.json"
    if not registry_path.is_file():
        if require_registry:
            errors.append(
                ValidationError(
                    check="surprise-registry-missing",
                    path=registry_path,
                    line=None,
                    problem="Canonical surprise dataset 'skills/surprise_scores.json' is missing.",
                    context=f"Expected {len(skill_files)} skills indexed in {registry_path}.",
                    remediation="Persist normalized 'skills/surprise_scores.json' covering every SKILL.md under skills/.",
                )
            )
        return errors

    try:
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(
            ValidationError(
                check="surprise-registry-json",
                path=registry_path,
                line=exc.lineno,
                problem=f"Malformed JSON in skills/surprise_scores.json ({exc.msg}).",
                context=f"Line {exc.lineno}, column {exc.colno}.",
                remediation="Fix JSON syntax in skills/surprise_scores.json so json.loads succeeds.",
            )
        )
        return errors

    entries = payload.get("skills")
    summary_count = payload.get("summary", {}).get("count")
    if not isinstance(entries, list) or summary_count != len(entries) or len(entries) != len(skill_files):
        errors.append(
            ValidationError(
                check="surprise-registry-count",
                path=registry_path,
                line=1,
                problem="Mismatch between skills/surprise_scores.json count and discovered SKILL.md files.",
                context=(
                    f"summary.count={summary_count!r}, len(skills)={len(entries) if isinstance(entries, list) else 'N/A'}, "
                    f"discovered_skill_files={len(skill_files)}."
                ),
                remediation="Ensure skills/surprise_scores.json contains exactly one entry per SKILL.md and summary.count matches.",
            )
        )
        if not isinstance(entries, list):
            return errors

    by_rel_path: dict[str, dict[str, object]] = {}
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        raw_src = str(entry.get("source_path", ""))
        if "\\" in raw_src:
            errors.append(
                ValidationError(
                    check="surprise-registry-path",
                    path=registry_path,
                    line=1,
                    problem=f"Entry #{idx + 1} in skills/surprise_scores.json uses Windows backslashes in source_path.",
                    context=f"source_path={raw_src!r}",
                    remediation="Normalize source_path to POSIX repo-relative forward slashes (e.g. 'skills/common/<slug>/SKILL.md').",
                )
            )
        by_rel_path[raw_src.replace("\\", "/")] = entry

    expected_paths = {sf.resolve().relative_to(repo_root.resolve()).as_posix(): sf for sf in skill_files}
    missing_in_json = sorted(set(expected_paths) - set(by_rel_path))
    extra_in_json = sorted(set(by_rel_path) - set(expected_paths))
    if missing_in_json or extra_in_json:
        errors.append(
            ValidationError(
                check="surprise-registry-coverage",
                path=registry_path,
                line=1,
                problem="skills/surprise_scores.json source_path set does not match SKILL.md files on disk.",
                context=f"missing_in_json={missing_in_json}, extra_in_json={extra_in_json}",
                remediation="Synchronize skills/surprise_scores.json entries so every SKILL.md under skills/ appears once.",
            )
        )

    for rel_posix, sf in sorted(expected_paths.items()):
        entry = by_rel_path.get(rel_posix)
        if entry is None:
            continue
        fields, _, fm_errs = parse_yaml_frontmatter(sf, sf.read_text(encoding="utf-8").splitlines())
        if fm_errs:
            continue
        fm_name = fields.get("name", "").strip()
        json_id = str(entry.get("skill_id", "")).strip()
        try:
            fm_score = round(float(fields.get("surprise_score", "")), 1)
            fm_tier = int(fields.get("surprise_tier", ""))
            fm_eff_score = round(float(fields.get("effectiveness_score", "")), 1)
            fm_eff_tier = int(fields.get("effectiveness_tier", ""))
            json_score = round(float(entry["surprise_score"]), 1)  # type: ignore[arg-type]
            json_tier = int(entry["surprise_tier"])  # type: ignore[arg-type]
            json_eff_score = round(float(entry["effectiveness_score"]), 1)  # type: ignore[arg-type]
            json_eff_tier = int(entry["effectiveness_tier"])  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError):
            errors.append(
                ValidationError(
                    check="surprise-registry-mismatch",
                    path=sf,
                    line=1,
                    problem="Missing or non-numeric surprise/effectiveness rating fields in skills/surprise_scores.json.",
                    context=f"entry={entry!r}",
                    remediation=(
                        "Ensure every entry in skills/surprise_scores.json includes numeric "
                        "'surprise_score', 'surprise_tier', 'effectiveness_score', and 'effectiveness_tier'."
                    ),
                )
            )
            continue

        if (
            fm_name != json_id
            or fm_score != json_score
            or fm_tier != json_tier
            or fm_eff_score != json_eff_score
            or fm_eff_tier != json_eff_tier
        ):
            errors.append(
                ValidationError(
                    check="surprise-registry-mismatch",
                    path=sf,
                    line=1,
                    problem="SKILL.md frontmatter surprise/effectiveness metadata diverges from skills/surprise_scores.json.",
                    context=(
                        f"SKILL.md=(name={fm_name!r}, surprise={fm_score}/T{fm_tier}, eff={fm_eff_score}/T{fm_eff_tier}) vs "
                        f"JSON=(skill_id={json_id!r}, surprise={json_score}/T{json_tier}, eff={json_eff_score}/T{json_eff_tier})."
                    ),
                    remediation=(
                        "Align SKILL.md 'surprise_score', 'surprise_tier', 'effectiveness_score', and "
                        "'effectiveness_tier' with its entry in skills/surprise_scores.json."
                    ),
                )
            )

    return errors


def run_script_probe(
    script_path: pathlib.Path, flag: str, timeout_sec: float = 20.0
) -> ValidationError | None:
    """Run `python <script> <flag>` and return an actionable ValidationError on failure."""
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path), flag],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return ValidationError(
            check="script-timeout",
            path=script_path,
            line=None,
            problem=f"Bundled script timed out after {timeout_sec:.1f}s when invoked with '{flag}'.",
            context=f"Command: {sys.executable} {script_path} {flag}",
            remediation=f"Ensure '{flag}' executes deterministically using fast in-memory fixtures without hanging.",
        )

    combined = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode != 0:
        preview = combined[:300] if combined else "<no stdout/stderr output>"
        return ValidationError(
            check="script-exit-nonzero",
            path=script_path,
            line=None,
            problem=f"Bundled script exited with code {proc.returncode} when invoked with '{flag}'.",
            context=f"Command: {sys.executable} {script_path.name} {flag} | Output: {preview}",
            remediation=(
                f"Support '{flag}' via argparse in {script_path.name} using only the Python stdlib "
                "and ensure all assertions pass with exit code 0."
            ),
        )

    if flag == "--help" and "usage:" not in combined.lower():
        return ValidationError(
            check="script-help-empty",
            path=script_path,
            line=None,
            problem="Script exited 0 on '--help' but did not emit standard CLI usage instructions.",
            context=f"Stdout/stderr preview: {combined[:200]!r}",
            remediation=f"Use argparse.ArgumentParser in {script_path.name} so '--help' prints usage and flags.",
        )

    return None


SKIP_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules", ".mypy_cache", ".ruff_cache"}
)


def discover_markdown_files(repo_root: pathlib.Path) -> list[pathlib.Path]:
    """Collect tracked/scaffold Markdown files (including archived/ and .agents/skills/) while skipping VCS/cache dirs."""
    md_files: list[pathlib.Path] = []
    for candidate in sorted(repo_root.rglob("*.md")):
        rel_parts = candidate.relative_to(repo_root).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        md_files.append(candidate)
    return md_files


def validate_agents_mirror(
    repo_root: pathlib.Path,
    skill_files: Sequence[pathlib.Path],
) -> list[ValidationError]:
    """Enforce .github/skills absence and .agents/skills/<slug>/SKILL.md frontmatter/section parity."""
    errors: list[ValidationError] = []
    github_skills_dir = repo_root / ".github" / "skills"
    if github_skills_dir.exists():
        errors.append(
            ValidationError(
                check="forbidden-github-skills-mirror",
                path=github_skills_dir,
                line=None,
                problem="Duplicate '.github/skills' directory exists in the repository.",
                context=f"Found disallowed mirror path: {github_skills_dir}",
                remediation=(
                    "Remove '.github/skills' (and empty '.github/') so '.agents/skills' remains "
                    "the sole checked-in flat discovery mirror in this repository."
                ),
            )
        )

    agents_skills_dir = repo_root / ".agents" / "skills"
    if not agents_skills_dir.is_dir():
        return errors

    canonical_by_slug = {sf.parent.name: sf for sf in skill_files}
    mirrored_dirs = {
        child.name: child
        for child in sorted(agents_skills_dir.iterdir())
        if child.is_dir() and not child.name.startswith(".")
    }

    for slug, src_sf in sorted(canonical_by_slug.items()):
        mirror_sf = agents_skills_dir / slug / "SKILL.md"
        if not mirror_sf.is_file():
            errors.append(
                ValidationError(
                    check="agents-mirror-missing",
                    path=mirror_sf,
                    line=None,
                    problem=f"Mirrored skill '.agents/skills/{slug}/SKILL.md' is missing.",
                    context=f"Canonical skill exists at {src_sf.relative_to(repo_root).as_posix()}.",
                    remediation=(
                        "Re-sync the flat discovery mirror by running: "
                        "python scripts/install_skills.py --target-repo . --agent codex --mode copy"
                    ),
                )
            )
            continue

        errors.extend(validate_skill_file(mirror_sf))

        src_lines = src_sf.read_text(encoding="utf-8").splitlines()
        mir_lines = mirror_sf.read_text(encoding="utf-8").splitlines()
        src_fm, _, src_fm_errs = parse_yaml_frontmatter(src_sf, src_lines)
        mir_fm, _, mir_fm_errs = parse_yaml_frontmatter(mirror_sf, mir_lines)
        src_h2 = [t for _, lv, t in collect_markdown_headings(src_lines)[0] if lv == 2]
        mir_h2 = [t for _, lv, t in collect_markdown_headings(mir_lines)[0] if lv == 2]
        if not src_fm_errs and not mir_fm_errs and (src_fm != mir_fm or src_h2 != mir_h2):
            errors.append(
                ValidationError(
                    check="agents-mirror-mismatch",
                    path=mirror_sf,
                    line=1,
                    problem=f"Mirrored '.agents/skills/{slug}/SKILL.md' is out of sync with canonical {src_sf.relative_to(repo_root).as_posix()}.",
                    context=f"canonical_fm={src_fm}, mirror_fm={mir_fm}; canonical_h2={src_h2}, mirror_h2={mir_h2}",
                    remediation=(
                        "Re-sync '.agents/skills' from 'skills/' via: "
                        "python scripts/install_skills.py --target-repo . --agent codex --mode copy"
                    ),
                )
            )

    extra_slugs = sorted(set(mirrored_dirs) - set(canonical_by_slug))
    for extra_slug in extra_slugs:
        errors.append(
            ValidationError(
                check="agents-mirror-extra",
                path=mirrored_dirs[extra_slug],
                line=None,
                problem=f"Stale skill directory '.agents/skills/{extra_slug}' has no canonical counterpart under 'skills/'.",
                context=f"Extra directory: {mirrored_dirs[extra_slug]}",
                remediation=f"Remove '.agents/skills/{extra_slug}' or add the matching canonical skill under 'skills/'.",
            )
        )

    return errors


def validate_repository(
    repo_root: pathlib.Path,
    require_min_skills: int = 0,
    run_scripts: bool = True,
) -> tuple[list[ValidationError], dict[str, int]]:
    """Run all repository integrity checks and return `(errors, stats)`."""
    repo_root = repo_root.resolve()
    errors: list[ValidationError] = []

    for required_root_doc in ("README.md", "AGENTS.md"):
        doc_path = repo_root / required_root_doc
        if not doc_path.is_file():
            errors.append(
                ValidationError(
                    check="missing-root-doc",
                    path=doc_path,
                    line=None,
                    problem=f"Required root documentation file '{required_root_doc}' is missing.",
                    context=f"Checked directory: {repo_root}",
                    remediation=f"Create '{required_root_doc}' at the repository root.",
                )
            )
        elif len(doc_path.read_text(encoding="utf-8").strip()) < 100:
            errors.append(
                ValidationError(
                    check="short-root-doc",
                    path=doc_path,
                    line=1,
                    problem=f"Root documentation file '{required_root_doc}' is unexpectedly short (<100 chars).",
                    context=f"Length: {len(doc_path.read_text(encoding='utf-8').strip())} chars.",
                    remediation=f"Populate '{required_root_doc}' with architecture/routing guidance.",
                )
            )

    skills_root = repo_root / "skills"
    skill_files = sorted(skills_root.rglob("SKILL.md")) if skills_root.is_dir() else []

    if skills_root.is_dir() and not skill_files and require_min_skills == 0:
        require_min_skills = 1

    if len(skill_files) < require_min_skills:
        errors.append(
            ValidationError(
                check="skill-count",
                path=skills_root,
                line=None,
                problem=f"Expected at least {require_min_skills} SKILL.md file(s), but found {len(skill_files)}.",
                context=f"Searched under: {skills_root}",
                remediation="Add valid '<skill-slug>/SKILL.md' directories under 'skills/common/' or 'skills/platforms/'.",
            )
        )

    for skill_file in skill_files:
        errors.extend(validate_skill_file(skill_file))

    errors.extend(
        validate_surprise_registry(
            repo_root=repo_root,
            skill_files=skill_files,
            require_registry=require_min_skills >= 28,
        )
    )
    errors.extend(validate_agents_mirror(repo_root=repo_root, skill_files=skill_files))

    md_files = discover_markdown_files(repo_root)
    errors.extend(validate_markdown_links(repo_root, md_files))

    repo_scripts: list[pathlib.Path] = []
    scripts_dir = repo_root / "scripts"
    if scripts_dir.is_dir():
        repo_scripts.extend(sorted(p for p in scripts_dir.glob("*.py") if p.name != "__init__.py"))

    skill_scripts: list[pathlib.Path] = []
    if skills_root.is_dir():
        skill_scripts.extend(
            sorted(p for p in skills_root.rglob("scripts/*.py") if p.name != "__init__.py")
        )

    if run_scripts:
        for script in [*repo_scripts, *skill_scripts]:
            err = run_script_probe(script, "--help")
            if err is not None:
                errors.append(err)
        for script in [*[s for s in repo_scripts if s.name != "validate_repo.py"], *skill_scripts]:
            err = run_script_probe(script, "--self-test")
            if err is not None:
                errors.append(err)

    stats = {
        "markdown_files": len(md_files),
        "skill_files": len(skill_files),
        "repo_scripts": len(repo_scripts),
        "skill_scripts": len(skill_scripts),
    }
    return errors, stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="validate_repo.py",
        description=(
            "Validate inference-runtime-skills SKILL.md frontmatter, required sections, "
            "internal Markdown links/anchors, and bundled CLI script health."
        ),
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Path to the repository root to validate (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--min-skills",
        type=int,
        default=0,
        help="Minimum number of SKILL.md files required under skills/ (default: 0 if skills/ absent, else >=1).",
    )
    parser.add_argument(
        "--skip-script-exec",
        action="store_true",
        help="Skip executing '--help' and '--self-test' subprocess probes on Python scripts.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    repo_root: pathlib.Path = args.repo_root
    if not repo_root.is_dir():
        print(
            f"[FAIL:invalid-repo-root] {repo_root}\n"
            f"  What went wrong: Specified --repo-root directory does not exist.\n"
            f"  Context:         --repo-root={str(repo_root)!r}\n"
            f"  How to fix:      Pass a valid directory path to --repo-root or omit it to use the repository root.",
            file=sys.stderr,
        )
        return 2

    default_repo_root = pathlib.Path(__file__).resolve().parent.parent
    effective_min_skills = (
        36 if (args.min_skills == 0 and repo_root.resolve() == default_repo_root) else args.min_skills
    )

    errors, stats = validate_repository(
        repo_root=repo_root,
        require_min_skills=effective_min_skills,
        run_scripts=not args.skip_script_exec,
    )

    if errors:
        for err in errors:
            print(err.format(repo_root), file=sys.stderr)
        print(
            f"\nValidation FAILED with {len(errors)} error(s) across "
            f"{stats['markdown_files']} Markdown file(s), {stats['skill_files']} skill(s), "
            f"and {stats['repo_scripts'] + stats['skill_scripts']} script(s).",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK: Validated {stats['markdown_files']} Markdown file(s), "
        f"{stats['skill_files']} SKILL.md file(s), "
        f"{stats['repo_scripts']} repo script(s), and "
        f"{stats['skill_scripts']} bundled skill script(s) with 0 errors."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
