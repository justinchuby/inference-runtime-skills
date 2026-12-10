# Agent Skill Discovery Index (`.agents/skills`)

This repository organizes skills using **two-tier progressive disclosure** so coding agents load a compact, actionable `SKILL.md` (`90–320` lines focused on **What & How-To**) without context bloat, consulting `references/` and `docs/` only when deep commit tables or derivations are required.

## Entrypoint Routing Order

1. Start at root [`AGENTS.md`](../../AGENTS.md) or `skills/router/SKILL.md` (`skills/router/scripts/detect_hardware_and_runtime.py`) to classify the active bottleneck and detect target hardware/OS capabilities.
2. Load **one** matching Common skill under `skills/common/<skill>/SKILL.md` for universal equations, state-machine invariants, and diagnostic CLI scripts.
3. Load **one** matching Platform skill under `skills/platforms/<platform>/<skill>/SKILL.md` for ISA tile rules, residency APIs, and compiler/driver traps.
4. Validate changes against `skills/common/five-gate-verification-and-negative-results/SKILL.md` before claiming speedups.

## Flat Installation into Target Repositories or Global Agent Folders

Use [`scripts/install_skills.py`](../../scripts/install_skills.py) (stdlib Python, Linux/macOS/Windows) to expose every skill as a flat `<skill-name>/SKILL.md` entrypoint under `.github/skills`, `.claude/skills`, and `.agents/skills` (or `~/.copilot/skills`, `~/.claude/skills`, `~/.codex/skills`):

```bash
# List all skills in the suite
python scripts/install_skills.py --list

# Install into another inference engine repository (auto-symlinks on Unix/DevMode, copies otherwise)
python scripts/install_skills.py --target-repo /path/to/your-inference-engine --agent all

# Install globally for GitHub Copilot, Claude Code, and OpenAI Codex
python scripts/install_skills.py --global --agent all
```
