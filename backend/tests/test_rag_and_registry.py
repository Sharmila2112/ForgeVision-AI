"""Knowledge loading and retrieval, plus model registry tamper detection."""

import json
from pathlib import Path

from app.core.config import BACKEND_DIR, get_settings
from app.rag.corpus import load_corpus, retrieve
from app.services.model_registry import discover_models, ml_dependencies_installed


def test_corpus_requires_licence_and_title(tmp_path: Path):
    (tmp_path / "good.md").write_text(
        "---\ntitle: Good\nlicense: CC BY 4.0\nsource: test\n---\n\n## Scratches\n\nScratches are linear marks.\n",
        encoding="utf-8",
    )
    (tmp_path / "unlicensed.md").write_text("---\ntitle: Copied\n---\n\n## X\n\nSomething copied.\n", encoding="utf-8")
    passages = load_corpus(tmp_path)
    assert {p.title for p in passages} == {"Good"}
    assert passages[0].license == "CC BY 4.0"


def test_project_knowledge_has_licences_on_every_document():
    passages = load_corpus(BACKEND_DIR / "knowledge")
    assert passages, "the project knowledge base must not be empty"
    assert all(p.license for p in passages)


def test_retrieval_finds_the_relevant_note():
    passages = load_corpus(BACKEND_DIR / "knowledge")
    top = retrieve("anomaly score threshold calibration", passages, k=1)
    assert top, "expected at least one match"
    assert "threshold" in top[0].passage.text.lower() or "anomaly" in top[0].passage.title.lower()


def test_retrieval_returns_nothing_for_unrelated_query():
    passages = load_corpus(BACKEND_DIR / "knowledge")
    assert retrieve("quarterly revenue of a bakery", passages, k=3) == []


def test_tampered_checkpoint_is_unavailable(isolated_dirs):
    model_dir = isolated_dirs["models"] / "tampered"
    model_dir.mkdir()
    (model_dir / "model.pt").write_bytes(b"not the trained weights")
    (model_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_name": "tampered",
                "task": "classification",
                "architecture": "small_cnn",
                "status": "synthetic_smoke",
                "dataset_id": "d",
                "dataset_version": "v",
                "checkpoint_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    entries = discover_models(get_settings())
    assert len(entries) == 1
    assert entries[0].available is False
    assert "hash" in entries[0].unavailable_reason
    assert "model_dir" not in entries[0].public()


def test_empty_model_directory_lists_nothing(isolated_dirs):
    assert discover_models(get_settings()) == []


def test_ml_dependency_flag_is_boolean():
    assert isinstance(ml_dependencies_installed(), bool)
