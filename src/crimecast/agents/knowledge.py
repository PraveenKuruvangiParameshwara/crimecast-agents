"""Small retrieval index over the project's own documents (TF-IDF; no model download, no network)."""
import re
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from ..config import ROOT

SOURCES = ["README.md", "CLAUDE.md", ".claude/skills/crimecast-pipeline/SKILL.md", "reports/leakage_audit.txt"]


def _chunks(root: Path) -> list[tuple[str, str]]:
    out = []
    files = [root / s for s in SOURCES] + sorted((root / "docs").glob("*.md")) if (root / "docs").exists() \
        else [root / s for s in SOURCES]
    for f in files:
        if not f.exists():
            continue
        for part in re.split(r"\n\s*\n", f.read_text()):
            if len(part.strip()) > 40:
                out.append((str(f.relative_to(root)), part.strip()))
    return out


@lru_cache(maxsize=4)
def _index(root: str):
    chunks = _chunks(Path(root))
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    return chunks, vec, vec.fit_transform([c for _, c in chunks]) if chunks else None


def search(query: str, k: int = 3, root: Path | None = None) -> list[dict]:
    """Best-matching passages with their file, so an answer can cite where it came from."""
    chunks, vec, mat = _index(str(root or ROOT))
    if mat is None:
        return []
    sims = linear_kernel(vec.transform([query]), mat).ravel()
    order = sims.argsort()[::-1][:k]
    return [{"source": chunks[i][0], "score": round(float(sims[i]), 3), "text": chunks[i][1][:600]}
            for i in order if sims[i] > 0]
