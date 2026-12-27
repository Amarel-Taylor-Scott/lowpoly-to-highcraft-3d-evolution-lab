"""Mechanical conformance gates: AST zero-magic-values, domain-agnostic naming, analog language ban, zero em dash, zero CDN, and NodeGrid lifecycle."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import List

import pytest

from src.grid_runtime import NodeGrid, default_grid_path, resolve_grid_profile

REPO_ROOT = Path(__file__).resolve().parent.parent
ALLOWED_NUMERIC_IDENTITIES = {-1, 0, 1, 0.0, 1.0, -1.0}
TEXT_EXTENSIONS = {".py", ".json", ".html", ".md", ".txt", ".css", ".js", ".yml", ".yaml", ".toml"}


def _iter_repo_text_files() -> List[Path]:
    files: List[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = set(path.relative_to(REPO_ROOT).parts)
        if ".git" in rel_parts or ".pytest_cache" in rel_parts or "__pycache__" in rel_parts:
            continue
        if path.suffix.lower() in TEXT_EXTENSIONS:
            files.append(path)
    return files


def test_zero_hardcoded_values_ast_gate() -> None:
    """ZeroHardcodedValuesAstGate: operational modules under src/ may only use canonical numeric identities."""
    src_dir = REPO_ROOT / "src"
    py_files = sorted(src_dir.glob("*.py"))
    assert len(py_files) >= 7, "Expected all operational modules under src/"

    violations: List[str] = []
    for py_path in py_files:
        source = py_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                val = node.value
                if isinstance(val, bool):
                    continue
                if isinstance(val, (int, float, complex)):
                    if val not in ALLOWED_NUMERIC_IDENTITIES:
                        violations.append(f"{py_path.name}:{node.lineno} literal={val!r}")

    assert not violations, "Hardcoded magic numeric literals found in src/: " + ", ".join(violations)


def test_domain_agnostic_naming_gate() -> None:
    """DomainAgnosticNamingGate: zero industry-vertical coupling in paths, schemas, or symbols."""
    forbidden_tokens = [
        "real_" + "estate",
        "real" + "estate",
        "health" + "care",
        "fin" + "tech",
        "mort" + "gage",
        "ecom" + "merce",
        "hospit" + "ality",
        "par" + "cel",
        "insur" + "ance",
        "pharma" + "cy",
        "bank" + "ing",
        "retail",
        "automotive",
        "aviation",
    ]
    violations: List[str] = []

    for rel_dir in ("config", "src", "tests"):
        root = REPO_ROOT / rel_dir
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            low_name = path.name.lower()
            for tok in forbidden_tokens:
                if tok in low_name:
                    violations.append(f"path:{path.relative_to(REPO_ROOT)} contains {tok}")
            if path.suffix == ".py" and rel_dir == "src":
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        sym = node.name.lower()
                        for tok in forbidden_tokens:
                            if tok in sym:
                                violations.append(f"symbol:{path.name}:{node.name} contains {tok}")

    data = json.loads(default_grid_path(REPO_ROOT).read_text(encoding="utf-8"))
    schema_id = str(data.get("schema_id", "")).lower()
    for tok in forbidden_tokens:
        if tok in schema_id:
            violations.append(f"schema_id:{schema_id} contains {tok}")
    for key in list(data.get("axes", {}).keys()) + list(data.get("regimes", {}).keys()):
        for tok in forbidden_tokens:
            if tok in key.lower():
                violations.append(f"config_key:{key} contains {tok}")

    assert not violations, "Domain-coupled identifiers found: " + ", ".join(violations)


def test_analog_language_and_secret_hygiene_gate() -> None:
    """AnalogEpistemicLanguageGate: enforce ban on static binary phrasing and restricted vendor/key tokens."""
    banned_phrases = [
        "rule" + "book",
        "rule" + "books",
        "rule" + "boot",
        "rule " + "pack",
        "rule " + "packs",
        "policy contradiction " + "shield",
        "contradiction " + "shield",
        "policy " + "shield",
        "hygiene " + "shield",
        "binary " + "shield",
        "approved " + "item",
        "approved " + "items",
        "approved " + "rule",
        "approved " + "rules",
        "approved " + "record",
        "approved " + "records",
        "approved " + "policy",
        "approved " + "policies",
        "approved " + "control",
        "approved " + "controls",
        "active verified " + "rules",
        "approved vs. " + "unapproved",
        "pass vs. " + "block",
        "bee" + "hiiv",
        "revoked " + "key",
        "revoked " + "keys",
    ]
    violations: List[str] = []
    for path in _iter_repo_text_files():
        text_low = path.read_text(encoding="utf-8").lower()
        for phrase in banned_phrases:
            if phrase in text_low:
                violations.append(f"{path.relative_to(REPO_ROOT)} contains banned phrase {phrase!r}")

    assert not violations, "Analog language or hygiene violations: " + "; ".join(violations)


def test_zero_em_dash_gate() -> None:
    """ZeroEmDashGate: U+2014 is forbidden across every text file in the repository."""
    em_dash = chr(0x2014)
    violations: List[str] = []
    for path in _iter_repo_text_files():
        text = path.read_text(encoding="utf-8")
        if em_dash in text:
            violations.append(str(path.relative_to(REPO_ROOT)))

    assert not violations, "Found U+2014 em dash in files: " + ", ".join(violations)


def test_zero_external_cdn_in_studio_html() -> None:
    """Verify dist/Game-Evolution-Studio.html contains zero external CDN or network URLs."""
    studio_path = REPO_ROOT / "dist" / "Game-Evolution-Studio.html"
    assert studio_path.exists(), "dist/Game-Evolution-Studio.html must exist"
    text = studio_path.read_text(encoding="utf-8")
    external_pattern = re.compile(r"https?://|//cdn\.|<script[^>]+src=|<link[^>]+href=", re.IGNORECASE)
    assert not external_pattern.search(text), "External CDN or remote URL detected in Game-Evolution-Studio.html"


def test_grid_runtime_bounds_constraints_ledger_and_expansion() -> None:
    """Verify NodeGrid clamping, 16:9 ratio constraint, fail-closed GridLedger transitions, and boundary expansion."""
    grid, cell = resolve_grid_profile(grid_path=default_grid_path(REPO_ROOT))
    cid = cell["cell_id"]
    assert cell["axes"]["render_width"] == 1280
    assert cell["axes"]["render_height"] == 720
    assert cell["axes"]["default_usable_confidence_0_100"] == 70.0
    assert cell["axes"]["dry_run_only"] is True
    assert grid.ledger.state_of(cid) == "represented"

    # Clamping bounds check
    assert grid.bounds.clamp_value("render_worker_count", 999) == grid.bounds.parameters["render_worker_count"].high
    assert grid.bounds.clamp_value("render_worker_count", 0) == grid.bounds.parameters["render_worker_count"].low

    # 16:9 aspect constraint must fail closed on mismatched overrides
    with pytest.raises(ValueError):
        grid.resolve_cell(extra_overrides={"render_width": 1280, "render_height": 1080})

    # GridLedger must fail closed when skipping unverified states
    with pytest.raises(ValueError):
        grid.ledger.advance(cid, "promoted")

    # Boundary Auto-Expansion increments generation and expands saturated axis
    old_high = grid.bounds.parameters["video_fps"].high
    next_grid: NodeGrid = grid.expand_axis_generation("video_fps", float(old_high))
    assert next_grid.generation == grid.generation + 1
    assert next_grid.bounds.parameters["video_fps"].high > old_high
