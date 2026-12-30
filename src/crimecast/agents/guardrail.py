"""Enforces the project's rules in code, so an agent (or a person) cannot break them quietly.

Rules come from CLAUDE.md: no answer-revealing columns as inputs, train on the past and tune on an
earlier window than the test year, and never loosen the pass marks fixed before results.
"""
import ast
import re
from pathlib import Path

from .. import stress

FORBIDDEN = ("incident_code", "incident code", "incidentcode", "description", "subcategory",
             "incident_subcategory", "resolution")

# The pass marks as fixed before any results existed. Changing one here is a deliberate act that
# shows up in review; stress.py alone can no longer be edited silently.
FROZEN_PASS_MARKS = {"MAX_ECE": 0.03, "COVERAGE80": (0.75, 0.95), "MAX_ACCURACY_DROP": 0.03, "MAX_P95_MS": 200}


def _norm(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def check_features(columns) -> dict:
    """Reject any model input that reveals the category (incident code, description, ...)."""
    bad = sorted({c for c in columns for f in FORBIDDEN if _norm(f) in _norm(c)})
    return {"ok": not bad, "violations": bad,
            "rule": "Never use incident code, description, subcategory or resolution as a model input."}


def check_split(train_end: str, tune_end: str, test_start: str) -> dict:
    """Train on the past, tune on a window before the test year. ISO dates compare as text."""
    problems = []
    if not train_end <= tune_end < test_start:
        problems.append("Expected train_end <= tune_end < test_start (tuning must finish before the test year).")
    return {"ok": not problems, "violations": problems,
            "rule": "Never tune on the test year."}


def check_pass_marks() -> dict:
    """Compare the live pass marks in stress.py with the frozen values."""
    diffs = [f"{k}: frozen {v} but stress.py has {getattr(stress, k, None)}"
             for k, v in FROZEN_PASS_MARKS.items() if getattr(stress, k, None) != v]
    return {"ok": not diffs, "violations": diffs,
            "rule": "Pass marks were fixed before results. Report failures; do not loosen."}


def scan_source(root: Path) -> dict:
    """Static check: find feature lists in the source and flag forbidden names inside them."""
    hits = []
    for path in sorted(Path(root).rglob("*.py")):
        if "agents" in path.parts:  # this module names the forbidden words on purpose
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and "FEATURE" in t.id.upper() for t in node.targets):
                names = [n.value for n in ast.walk(node.value) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
                bad = check_features(names)["violations"]
                if bad:
                    hits.append(f"{path.name}:{node.lineno} {bad}")
    return {"ok": not hits, "violations": hits, "rule": "Feature lists must not contain answer-revealing columns."}


def audit(src_root: Path | None = None) -> dict:
    """All checks in one report. `ok` is true only when every check passes."""
    root = src_root or Path(__file__).resolve().parents[1]
    checks = {"pass_marks": check_pass_marks(), "source_scan": scan_source(root)}
    # Feature lists are read from the source text, so this module never imports LightGBM or PyTorch.
    return {"ok": all(c["ok"] for c in checks.values()), "checks": checks}
