from pathlib import Path

from artifact_rag import __version__
from artifact_rag.citations import validate_citations
from artifact_rag.evaluate import mrr_at_k, recall_at_k
from artifact_rag.models import Evidence
from artifact_rag.paths import ensure_data_dirs


def test_package_has_version() -> None:
    assert __version__ == "0.1.0"


def test_data_dirs_exist_after_ensure() -> None:
    ensure_data_dirs()
    for name in ("bronze", "silver", "gold"):
        assert Path("data", name).exists()


def test_validate_citations_accepts_known_evidence_ids() -> None:
    evidence = [
        Evidence(
            evidence_id="E1",
            chunk_id="chunk1",
            doc_id="doc1",
            page=1,
            text="Evidence text",
        )
    ]
    answer = {"citations": [{"evidence_id": "E1", "claim": "A claim"}]}
    assert validate_citations(answer, evidence)


def test_recall_at_k() -> None:
    assert recall_at_k({"a", "b"}, ["a", "c", "b"], 2) == 0.5


def test_mrr_at_k() -> None:
    assert mrr_at_k({"b"}, ["a", "b", "c"], 3) == 0.5
