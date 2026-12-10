#!/usr/bin/env python3
"""Cross-platform installer & discovery helper for `inference-runtime-skills`.

Installs flattened skill directories (`skills/router`, `skills/common/*`, `skills/platforms/*/*`)
into project-scoped (`.github/skills`, `.claude/skills`, `.agents/skills`) or user-global
(`~/.copilot/skills`, `~/.claude/skills`, `~/.codex/skills`) agent skill directories.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import sys
import tempfile
from typing import Sequence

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
    src_dir: pathlib.Path, dest_dir: pathlib.Path, mode: str = "auto"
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
    return "copy"


def resolve_destinations(
    agent: str, target_repo: pathlib.Path | None, install_global: bool, home_dir: pathlib.Path | None = None
) -> list[pathlib.Path]:
    agents = ("copilot", "claude", "codex") if agent == "all" else (agent,)
    base_home = (home_dir or pathlib.Path.home()).resolve()
    destinations: list[pathlib.Path] = []
    if target_repo is not None:
        for a in agents:
            destinations.append((target_repo.resolve() / PROJECT_AGENT_DIRS[a]).resolve())
    if install_global:
        for a in agents:
            destinations.append((base_home / GLOBAL_AGENT_DIRS[a]).resolve())
    return destinations


def run_self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        fake_repo = root / "repo"
        skill_dir = fake_repo / "skills" / "common" / "demo-opt"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: demo-opt\ndescription: Demo skill\n---\n", encoding="utf-8")

        found = discover_skill_dirs(fake_repo)
        assert len(found) == 1 and found[0].name == "demo-opt"

        target_project = root / "my-engine"
        target_project.mkdir()
        dests = resolve_destinations("all", target_project, install_global=False)
        assert len(dests) == 3

        for dest_root in dests:
            method = install_one_skill(found[0], dest_root / found[0].name, mode="auto")
            assert method in ("symlink", "copy")
            assert (dest_root / "demo-opt" / "SKILL.md").is_file()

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

    skill_dirs = discover_skill_dirs(repo_root)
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
            f"  What went wrong: Target repository directory does not exist.\n"
            f"  Context:         --target-repo={str(args.target_repo)!r}\n"
            f"  How to fix:      Create or check the path passed to --target-repo before running install_skills.py.",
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
                f"  What went wrong: Requested --skill name(s) do not exist under skills/.\n"
                f"  Context:         Unknown={unknown}; available={sorted(available)}\n"
                f"  How to fix:      Run 'python scripts/install_skills.py --list' and pass valid skill slugs.",
                file=sys.stderr,
            )
            return 2
        skill_dirs = [sd for sd in skill_dirs if sd.name in requested]

    destinations = resolve_destinations(args.agent, args.target_repo, args.install_global)
    installed_count = 0
    try:
        for dest_root in destinations:
            for sd in skill_dirs:
                install_one_skill(sd, dest_root / sd.name, mode=args.mode)
                installed_count += 1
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
