#!/usr/bin/env python3
"""Cross-platform installer & discovery helper for `inference-runtime-skills`.

This repository checks in `.agents/skills` as its single flat discovery mirror.
For external target repositories or user-global setups, this script installs flattened
skill directories (`skills/router`, `skills/common/*`, `skills/platforms/*/*`) into
project-scoped (`.agents/skills`, `.github/skills`, `.claude/skills`) or user-global
(`~/.codex/skills`, `~/.copilot/skills`, `~/.claude/skills`) agent skill directories.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import sys
import tempfile
import urllib.parse
from typing import Sequence

FENCE_OPEN_RE = re.compile(r"^(\s*)(`{3,}|~{3,})")
INLINE_CODE_AND_LINK_RE = re.compile(r"(`+)(?:(?!\1).)*\1|(!?)\[([^\]]*)\]\(([^)\r\n]+)\)")


def _infer_repo_root_from_skill_dir(src_root: pathlib.Path) -> pathlib.Path | None:
    """Infer canonical inference-runtime-skills checkout root from a `skills/.../<slug>` path."""
    resolved = src_root.resolve()
    for parent in (resolved, *resolved.parents):
        if parent.name == "skills" and (parent.parent / "README.md").is_file():
            return parent.parent.resolve()
    return None


def _rewrite_copied_markdown_links(
    src_root: pathlib.Path,
    dest_root: pathlib.Path,
    *,
    repo_root: pathlib.Path | None = None,
    skill_by_slug: dict[str, pathlib.Path] | None = None,
    installed_slugs: set[str] | None = None,
) -> None:
    """Adjust relative links that escape `src_root` so copied skills keep valid links.

    - Intra-skill links (`references/...`, `scripts/...`, `#anchor`) stay unchanged.
    - When `dest_root` is inside `repo_root` (e.g. `.agents/skills` mirror), links to
      repo files are rewritten as relative paths inside `repo_root`.
    - When `dest_root` is outside `repo_root` (including across Windows drive letters):
      * Links targeting another installed skill `<other_slug>/<subpath>` are rewritten to
        `../<other_slug>/<subpath>` (preserving `#fragment` and optional link title).
      * Links targeting uninstalled skills or uncopied `docs/...` / `scripts/...` files
        are converted to clean inline code references (`label (repo/rel/path)`) so
        selective external installs have zero broken or outside-repo links.
    """
    src_root = src_root.resolve()
    dest_root = dest_root.resolve()
    inferred_repo_root = (repo_root.resolve() if repo_root is not None else _infer_repo_root_from_skill_dir(src_root))
    resolved_skill_by_slug = (
        {slug: path.resolve() for slug, path in skill_by_slug.items()}
        if skill_by_slug is not None
        else (
            {sd.name: sd.resolve() for sd in discover_skill_dirs(inferred_repo_root)}
            if inferred_repo_root is not None
            else {}
        )
    )
    dest_agent_root = dest_root.parent
    if installed_slugs is not None:
        active_installed_slugs = set(installed_slugs)
    else:
        active_installed_slugs = {
            child.name
            for child in dest_agent_root.iterdir()
            if child.is_dir() and (child / "SKILL.md").is_file()
        } if dest_agent_root.is_dir() else {dest_root.name}

    dest_inside_repo = (
        inferred_repo_root is not None and dest_root.is_relative_to(inferred_repo_root)
    )

    for dest_md in dest_root.rglob("*.md"):
        rel_sub = dest_md.relative_to(dest_root)
        src_md = (src_root / rel_sub).resolve()
        if not src_md.is_file():
            continue
        text = dest_md.read_text(encoding="utf-8")

        def _replace_link(match: re.Match[str]) -> str:
            if match.group(1) is not None:
                return match.group(0)  # Inline code span: leave untouched
            bang, label, raw_target = match.group(2), match.group(3), match.group(4).strip()
            if not raw_target:
                return match.group(0)
            title_suffix = ""
            target_core = raw_target
            if " " in raw_target and not raw_target.startswith("<"):
                target_core, title_rest = raw_target.split(" ", 1)
                title_suffix = " " + title_rest
            if target_core.startswith("<") and target_core.endswith(">"):
                target_core = target_core[1:-1].strip()
            if not target_core or target_core.startswith(
                ("http://", "https://", "mailto:", "data:", "tel:", "#")
            ):
                return match.group(0)

            path_part, sep, fragment = target_core.partition("#")
            unquoted = urllib.parse.unquote(path_part)
            if not unquoted:
                return match.group(0)

            if unquoted.startswith("/"):
                if inferred_repo_root is None:
                    return match.group(0)
                orig_target = (inferred_repo_root / unquoted.lstrip("/")).resolve()
            else:
                orig_target = (src_md.parent / unquoted).resolve()

            if orig_target.is_relative_to(src_root):
                return match.group(0)  # Intra-skill link (e.g. references/foo.md): unchanged

            if dest_inside_repo:
                if not orig_target.exists():
                    return match.group(0)
                new_rel = os.path.relpath(orig_target, dest_md.parent).replace("\\", "/")
                rebuilt = f"{new_rel}{sep}{fragment}{title_suffix}"
                return f"{bang}[{label}]({rebuilt})"

            # External destination: rewrite links to installed sibling skills; convert others to inline code
            for other_slug, other_src_dir in resolved_skill_by_slug.items():
                if other_slug not in active_installed_slugs:
                    continue
                if orig_target == other_src_dir or orig_target.is_relative_to(other_src_dir):
                    sub_rel = orig_target.relative_to(other_src_dir)
                    dest_other_target = (dest_agent_root / other_slug / sub_rel).resolve()
                    if dest_other_target.exists():
                        new_rel = os.path.relpath(dest_other_target, dest_md.parent).replace("\\", "/")
                        rebuilt = f"{new_rel}{sep}{fragment}{title_suffix}"
                        return f"{bang}[{label}]({rebuilt})"
                    break

            if inferred_repo_root is not None and orig_target.is_relative_to(inferred_repo_root):
                ref_display = orig_target.relative_to(inferred_repo_root).as_posix()
            else:
                ref_display = unquoted
            if sep and fragment:
                ref_display = f"{ref_display}#{fragment}"
            clean_label = label.strip()
            if not clean_label or clean_label.strip("`") == ref_display:
                return f"`{ref_display}`"
            return f"{label} (`{ref_display}`)"

        out_lines: list[str] = []
        in_fence = False
        fence_marker = ""
        for raw_line in text.splitlines(keepends=True):
            fence_match = FENCE_OPEN_RE.match(raw_line)
            if fence_match:
                marker = fence_match.group(2)
                if not in_fence:
                    in_fence = True
                    fence_marker = marker[0] * len(marker)
                    out_lines.append(raw_line)
                    continue
                if marker[0] == fence_marker[0] and len(marker) >= len(fence_marker):
                    in_fence = False
                    fence_marker = ""
                    out_lines.append(raw_line)
                    continue
            if in_fence:
                out_lines.append(raw_line)
                continue
            out_lines.append(INLINE_CODE_AND_LINK_RE.sub(_replace_link, raw_line))

        updated = "".join(out_lines)
        if updated != text:
            dest_md.write_text(updated, encoding="utf-8")

PROJECT_AGENT_DIRS: dict[str, str] = {
    "copilot": ".github/skills",
    "claude": ".claude/skills",
    "codex": ".agents/skills",
}

GLOBAL_AGENT_DIRS: dict[str, str] = {
    "copilot": ".copilot/skills",
    "claude": ".claude/skills",
    "codex": ".codex/skills",
}


def discover_skill_dirs(repo_root: pathlib.Path) -> list[pathlib.Path]:
    """Return sorted skill directories containing a SKILL.md under `skills/`."""
    skills_root = (repo_root / "skills").resolve()
    if not skills_root.is_dir():
        return []
    return sorted(skill_md.parent for skill_md in skills_root.rglob("SKILL.md"))


def install_one_skill(
    src_dir: pathlib.Path,
    dest_dir: pathlib.Path,
    mode: str = "auto",
    *,
    repo_root: pathlib.Path | None = None,
    skill_by_slug: dict[str, pathlib.Path] | None = None,
    installed_slugs: set[str] | None = None,
    defer_rewrite: bool = False,
) -> str:
    """Install `src_dir` at `dest_dir` via symlink or copy; return method used."""
    if dest_dir.is_symlink() or dest_dir.is_file():
        dest_dir.unlink()
    elif dest_dir.is_dir():
        shutil.rmtree(dest_dir)

    dest_dir.parent.mkdir(parents=True, exist_ok=True)

    if mode in ("auto", "symlink"):
        try:
            os.symlink(src_dir.resolve(), dest_dir, target_is_directory=True)
            return "symlink"
        except OSError as exc:
            if mode == "symlink":
                raise RuntimeError(
                    f"[FAIL:symlink-denied] {dest_dir}\n"
                    f"  What went wrong: OS refused directory symlink creation ({exc}).\n"
                    f"  Context:         src={src_dir.resolve()}, dest={dest_dir}\n"
                    f"  How to fix:      Re-run with '--mode copy' (or '--mode auto') or enable Windows Developer Mode."
                ) from exc

    shutil.copytree(src_dir.resolve(), dest_dir)
    if not defer_rewrite:
        _rewrite_copied_markdown_links(
            src_dir.resolve(),
            dest_dir.resolve(),
            repo_root=repo_root,
            skill_by_slug=skill_by_slug,
            installed_slugs=installed_slugs,
        )
    return "copy"


def resolve_destinations(
    agent: str,
    target_repo: pathlib.Path | None,
    install_global: bool,
    home_dir: pathlib.Path | None = None,
    repo_root: pathlib.Path | None = None,
) -> list[pathlib.Path]:
    agents = ("copilot", "claude", "codex") if agent == "all" else (agent,)
    base_home = (home_dir or pathlib.Path.home()).resolve()
    destinations: list[pathlib.Path] = []
    if target_repo is not None:
        resolved_target = target_repo.resolve()
        # Within inference-runtime-skills itself, keep .agents/skills as the sole flat mirror by default.
        project_agents = (
            ("codex",)
            if (repo_root is not None and resolved_target == repo_root.resolve() and agent == "all")
            else agents
        )
        for a in project_agents:
            destinations.append((resolved_target / PROJECT_AGENT_DIRS[a]).resolve())
    if install_global:
        for a in agents:
            destinations.append((base_home / GLOBAL_AGENT_DIRS[a]).resolve())
    return destinations


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        fake_repo = root / "repo"
        fake_repo.mkdir(parents=True)
        (fake_repo / "README.md").write_text("# Fake Repo\n", encoding="utf-8")
        docs_dir = fake_repo / "docs" / "checklists"
        docs_dir.mkdir(parents=True)
        (docs_dir / "guide.md").write_text("# Guide\n", encoding="utf-8")

        skill_a = fake_repo / "skills" / "common" / "demo-opt"
        (skill_a / "references").mkdir(parents=True)
        (skill_a / "references" / "ref.md").write_text("# Ref\n", encoding="utf-8")
        skill_b = fake_repo / "skills" / "common" / "peer-opt"
        skill_b.mkdir(parents=True)
        (skill_b / "SKILL.md").write_text("---\nname: peer-opt\ndescription: Peer skill\n---\n# Peer\n", encoding="utf-8")
        skill_c = fake_repo / "skills" / "common" / "uninstalled-opt"
        skill_c.mkdir(parents=True)
        (skill_c / "SKILL.md").write_text("---\nname: uninstalled-opt\ndescription: Uninstalled\n---\n", encoding="utf-8")

        (skill_a / "SKILL.md").write_text(
            "---\nname: demo-opt\ndescription: Demo skill\n---\n"
            "See [local ref](references/ref.md), [peer](../peer-opt/SKILL.md#peer), "
            "[other](../uninstalled-opt/SKILL.md), and [checklist](../../../docs/checklists/guide.md).\n",
            encoding="utf-8",
        )

        found = discover_skill_dirs(fake_repo)
        assert [d.name for d in found] == ["demo-opt", "peer-opt", "uninstalled-opt"]

        self_dests = resolve_destinations("all", fake_repo, install_global=False, repo_root=fake_repo)
        assert self_dests == [(fake_repo / ".agents" / "skills").resolve()]

        target_project = root / "my-engine"
        target_project.mkdir()
        rc = main(
            [
                "--repo-root",
                str(fake_repo),
                "--target-repo",
                str(target_project),
                "--agent",
                "codex",
                "--mode",
                "copy",
                "--skill",
                "demo-opt",
                "--skill",
                "peer-opt",
            ]
        )
        assert rc == 0
        copied_text = (target_project / ".agents" / "skills" / "demo-opt" / "SKILL.md").read_text(encoding="utf-8")
        assert "[local ref](references/ref.md)" in copied_text
        assert "[peer](../peer-opt/SKILL.md#peer)" in copied_text
        assert "other (`skills/common/uninstalled-opt/SKILL.md`)" in copied_text
        assert "checklist (`docs/checklists/guide.md`)" in copied_text

    print("OK: install_skills.py --self-test passed.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="install_skills.py",
        description="List or install inference-runtime-skills into Copilot, Claude Code, and Codex skill directories.",
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Path to the inference-runtime-skills checkout.",
    )
    parser.add_argument(
        "--target-repo",
        type=pathlib.Path,
        default=None,
        help="Install project-scoped skills into <target-repo>/{.github,.claude,.agents}/skills.",
    )
    parser.add_argument(
        "--global",
        dest="install_global",
        action="store_true",
        help="Install user-global skills into ~/.copilot/skills, ~/.claude/skills, and/or ~/.codex/skills.",
    )
    parser.add_argument(
        "--agent",
        choices=("all", "copilot", "claude", "codex"),
        default="all",
        help="Which coding agent skill directory convention to populate (default: all).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "symlink", "copy"),
        default="auto",
        help="Link strategy: 'auto' tries symlink and falls back to copy on Windows without privileges.",
    )
    parser.add_argument(
        "--skill",
        action="append",
        default=[],
        help="Optional skill folder name filter (repeatable); installs all skills when omitted.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available skills in this repository and exit.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in stdlib unit checks in an isolated temporary directory.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    repo_root: pathlib.Path = args.repo_root.resolve()
    if not repo_root.is_dir():
        print(
            f"[FAIL:invalid-repo-root] {repo_root}\n"
            f"  What went wrong: --repo-root directory does not exist.\n"
            f"  Context:         --repo-root={str(repo_root)!r}\n"
            f"  How to fix:      Point --repo-root to a valid inference-runtime-skills checkout.",
            file=sys.stderr,
        )
        return 2

    all_skill_dirs = discover_skill_dirs(repo_root)
    skill_by_slug = {sd.name: sd.resolve() for sd in all_skill_dirs}
    skill_dirs = list(all_skill_dirs)
    if args.list:
        if not skill_dirs:
            print(f"No SKILL.md files found yet under {repo_root / 'skills'}.")
            return 0
        for sd in skill_dirs:
            print(f"{sd.name}\t{sd.relative_to(repo_root).as_posix()}")
        return 0

    if args.target_repo is None and not args.install_global:
        print(
            "[FAIL:missing-destination] install_skills.py\n"
            "  What went wrong: Neither '--target-repo <dir>', '--global', nor '--list' was specified.\n"
            "  Context:         No installation target directory could be determined.\n"
            "  How to fix:      Pass '--list' to inspect skills, '--target-repo /path/to/repo' for project install, or '--global' for user install.",
            file=sys.stderr,
        )
        return 2

    if args.target_repo is not None and not args.target_repo.is_dir():
        print(
            f"[FAIL:missing-target-repo] {args.target_repo}\n"
            "  What went wrong: Target repository directory does not exist.\n"
            f"  Context:         --target-repo={str(args.target_repo)!r}\n"
            "  How to fix:      Create or check the path passed to --target-repo before running install_skills.py.",
            file=sys.stderr,
        )
        return 2

    if args.skill:
        requested = set(args.skill)
        available = {sd.name for sd in skill_dirs}
        unknown = sorted(requested - available)
        if unknown:
            print(
                f"[FAIL:unknown-skill] {unknown}\n"
                "  What went wrong: Requested --skill name(s) do not exist under skills/.\n"
                f"  Context:         Unknown={unknown}; available={sorted(available)}\n"
                "  How to fix:      Run 'python scripts/install_skills.py --list' and pass valid skill slugs.",
                file=sys.stderr,
            )
            return 2
        skill_dirs = [sd for sd in skill_dirs if sd.name in requested]

    installed_slugs = {sd.name for sd in skill_dirs}
    destinations = resolve_destinations(args.agent, args.target_repo, args.install_global, repo_root=repo_root)
    installed_count = 0
    try:
        for dest_root in destinations:
            copied_pairs: list[tuple[pathlib.Path, pathlib.Path]] = []
            for sd in skill_dirs:
                method = install_one_skill(
                    sd,
                    dest_root / sd.name,
                    mode=args.mode,
                    repo_root=repo_root,
                    skill_by_slug=skill_by_slug,
                    installed_slugs=installed_slugs,
                    defer_rewrite=True,
                )
                if method == "copy":
                    copied_pairs.append((sd.resolve(), (dest_root / sd.name).resolve()))
                installed_count += 1
            for src_sd, dst_sd in copied_pairs:
                _rewrite_copied_markdown_links(
                    src_sd,
                    dst_sd,
                    repo_root=repo_root,
                    skill_by_slug=skill_by_slug,
                    installed_slugs=installed_slugs,
                )
    except RuntimeError as err:
        print(str(err), file=sys.stderr)
        return 1

    print(
        f"OK: Installed {len(skill_dirs)} skill(s) across {len(destinations)} agent directory root(s) "
        f"({installed_count} total skill entrypoints)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
