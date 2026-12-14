"""Reference-document corpus and retrieval.

Documents are Markdown files with YAML front matter. A document is accepted only
if it declares a ``title`` and a ``license``. Undeclared-licence files are skipped
and logged, so the corpus never contains material whose terms are unknown.

Retrieval is TF-IDF with cosine similarity. It has no external dependency, and it
is deterministic, which makes its results easy to test.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

logger = logging.getLogger("forgevision.rag")

MAX_PASSAGE_CHARS = 700
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were with".split()
)


@dataclass(frozen=True)
class Passage:
    doc_id: str
    title: str
    license: str
    source: str
    section: str
    text: str


@dataclass(frozen=True)
class ScoredPassage:
    passage: Passage
    score: float


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def _split_front_matter(raw: str) -> tuple[dict, str]:
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("\n---", 1)
    if len(parts) != 2:
        return {}, raw
    meta = yaml.safe_load(parts[0][3:]) or {}
    return (meta if isinstance(meta, dict) else {}), parts[1].lstrip("\n")


def _chunk_section(text: str) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) > MAX_PASSAGE_CHARS:
            chunks.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}".strip()
    if current:
        chunks.append(current)
    return chunks


def load_corpus(knowledge_dir: Path) -> list[Passage]:
    if not knowledge_dir.is_dir():
        return []
    passages: list[Passage] = []
    for path in sorted(knowledge_dir.glob("*.md")):
        meta, body = _split_front_matter(path.read_text(encoding="utf-8"))
        title = str(meta.get("title", "")).strip()
        licence = str(meta.get("license", "")).strip()
        if not title or not licence:
            logger.warning("skipping document without title or licence", extra={"file": path.name})
            continue
        source = str(meta.get("source", "")).strip() or path.name

        current_section = "Overview"
        buffer: list[str] = []

        def flush() -> None:
            text = "\n".join(buffer).strip()
            for chunk in _chunk_section(text):
                passages.append(
                    Passage(
                        doc_id=path.stem,
                        title=title,
                        license=licence,
                        source=source,
                        section=current_section,
                        text=chunk,
                    )
                )

        for line in body.splitlines():
            if line.startswith("## "):
                flush()
                buffer = []
                current_section = line[3:].strip()
            else:
                buffer.append(line)
        flush()
    return passages


def retrieve(query: str, passages: list[Passage], k: int = 3, min_score: float = 0.05) -> list[ScoredPassage]:
    """Top-``k`` passages by TF-IDF cosine similarity. Passages scoring below ``min_score`` are dropped."""
    if not passages or not query.strip():
        return []
    docs = [_tokens(f"{p.title} {p.section} {p.text}") for p in passages]
    query_tokens = _tokens(query)
    if not query_tokens:
        return []

    n = len(docs)
    df: Counter[str] = Counter()
    for doc in docs:
        df.update(set(doc))
    idf = {term: math.log((1 + n) / (1 + count)) + 1.0 for term, count in df.items()}

    def vector(tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        raw = {t: c * idf.get(t, 0.0) for t, c in counts.items() if t in idf}
        norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
        return {t: v / norm for t, v in raw.items()}

    query_vec = vector(query_tokens)
    scored: list[ScoredPassage] = []
    for passage, doc in zip(passages, docs):
        doc_vec = vector(doc)
        score = sum(query_vec[t] * doc_vec.get(t, 0.0) for t in query_vec)
        if score >= min_score:
            scored.append(ScoredPassage(passage=passage, score=round(score, 4)))
    scored.sort(key=lambda s: (-s.score, s.passage.doc_id, s.passage.section))
    return scored[:k]
