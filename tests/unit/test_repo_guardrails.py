"""Repository guardrails: workflow_dispatch-only CI, commit hygiene, Phase 3 cpp deferral."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from pit_alpha.config import repo_root

ROOT = repo_root()


def _banned_trailer_regex() -> re.Pattern[str]:
    # Construct dynamically so this test file itself contains no literal banned strings.
    tokens = [
        "Co-Auth" + "ored-By:",
    ]
    return re.compile("|".join(re.escape(t) for t in tokens), re.IGNORECASE)


def test_workflows_are_workflow_dispatch_only() -> None:
    workflows_dir = ROOT / ".github" / "workflows"
    files = sorted(workflows_dir.glob("*.yml"))
    assert files, "Expected at least one GitHub Actions workflow under .github/workflows/"
    for wf in files:
        parsed = yaml.safe_load(wf.read_text(encoding="utf-8"))
        # YAML 1.1 parses bare 'on' as boolean True
        triggers = parsed.get("on", parsed.get(True))
        assert isinstance(triggers, dict), f"{wf.name}: 'on' must be a mapping"
        assert set(triggers.keys()) == {"workflow_dispatch"}, (
            f"{wf.name}: must use workflow_dispatch ONLY, found {sorted(triggers.keys())}"
        )


def test_zero_attribution_across_tracked_files() -> None:
    pattern = _banned_trailer_regex()
    skip_dirs = {".git", ".venv", ".pytest_cache", ".ruff_cache", "__pycache__", "data"}
    skip_files = {"CONTEXT_HANDOFF.md", "uv.lock"}
    hits: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.name in skip_files:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if pattern.search(content):
            hits.append(str(path.relative_to(ROOT)))
    assert hits == [], f"Disallowed attribution found in: {hits}"


def test_commit_msg_hook_exists() -> None:
    hook = ROOT / ".githooks" / "commit-msg"
    assert hook.is_file()
    text = hook.read_text(encoding="utf-8")
    assert "[skip ci]" in text


def test_phase3_cpp_artifacts_deferred() -> None:
    deferred: list[Path] = [
        ROOT / "cpp",
        ROOT / "docker" / "cpp-build.Dockerfile",
        ROOT / "cloudbuild" / "cpp-core.yaml",
        ROOT / ".github" / "workflows" / "cpp-core.yml",
    ]
    for path in deferred:
        assert not path.exists(), f"Phase 3 artifact should not exist in Phase 2: {path}"


def test_decision2_flash_38_and_dec_cutoffs_absent() -> None:
    # Construct search tokens dynamically so this guardrail test stays self-clean.
    forbidden = [
        "gemini-3.8-" + "flash",
        "gemini-3.6-" + "flash",
        "gemini-3.7-" + "flash",
        "2026-12-" + "29",
        "2026-12-" + "31",
    ]
    targets = [
        ROOT / "config" / "models.yaml",
        ROOT / "config" / "pricing.yaml",
        *sorted((ROOT / "tests" / "unit").glob("*.py")),
    ]
    hits: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                hits.append(f"{path.relative_to(ROOT)}:{token}")
    assert hits == [], f"Decision 2 cleanup failed; found removed model/cutoff refs: {hits}"
