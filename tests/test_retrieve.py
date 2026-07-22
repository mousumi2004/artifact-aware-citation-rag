from pathlib import Path

from artifact_rag.models import Chunk, DocumentRecord
from artifact_rag.retrieve import bm25_search, dense_search, hybrid_search, rebuild_fts_index
from artifact_rag.storage import store_chunks, store_document


def make_record(tmp_path: Path) -> DocumentRecord:
    pdf = tmp_path / "search.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    return DocumentRecord(
        doc_id="doc_search",
        sha256="search123",
        filename="search.pdf",
        source_path=pdf,
        page_count=1,
        status="ingested",
    )


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc_search",
        parent_id="parent_search",
        artifact_ids=[chunk_id.replace("chunk", "artifact")],
        pages=[1],
        section_path=["Benefits"],
        display_text=text,
        search_text=text,
        embedding_text=f"Document: doc_search\nSection: Benefits\nPages: 1\n\n{text}",
        metadata={"level": "child", "chunker_version": "test"},
    )


def test_bm25_search_finds_exact_terms(tmp_path: Path) -> None:
    db_path = tmp_path / "metadata.sqlite"
    record = make_record(tmp_path)
    chunks = [
        make_chunk("chunk_leave", "Medical leave requests use the HR portal."),
        make_chunk("chunk_refund", "Refund claims require the reimbursement form."),
    ]
    store_document(record, [], db_path)
    store_chunks("doc_search", chunks, db_path)
    rebuild_fts_index(db_path)

    results = bm25_search("reimbursement form", db_path=db_path, limit=5)

    assert results
    assert results[0].chunk.chunk_id == "chunk_refund"
    assert results[0].bm25_rank == 1


def test_dense_search_uses_embedding_text_tokens(tmp_path: Path) -> None:
    db_path = tmp_path / "metadata.sqlite"
    record = make_record(tmp_path)
    chunks = [
        make_chunk("chunk_leave", "Medical leave requests use the HR portal."),
        make_chunk("chunk_refund", "Refund claims require the reimbursement form."),
    ]
    store_document(record, [], db_path)
    store_chunks("doc_search", chunks, db_path)

    results = dense_search("HR portal leave", db_path=db_path, limit=5)

    assert results
    assert results[0].chunk.chunk_id == "chunk_leave"
    assert results[0].dense_rank == 1


def test_dense_search_prefers_hugging_face_embedding_index(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "metadata.sqlite"
    record = make_record(tmp_path)
    chunks = [
        make_chunk("chunk_leave", "Medical leave requests use the HR portal."),
        make_chunk("chunk_refund", "Refund claims require the reimbursement form."),
    ]
    store_document(record, [], db_path)
    store_chunks("doc_search", chunks, db_path)

    monkeypatch.setattr(
        "artifact_rag.embeddings.load_embedding_index",
        lambda: (
            __import__("numpy").asarray([[0.0, 1.0], [1.0, 0.0]], dtype="float32"),
            ["chunk_refund", "chunk_leave"],
        ),
    )
    monkeypatch.setattr(
        "artifact_rag.embeddings.query_embedding",
        lambda query: __import__("numpy").asarray([1.0, 0.0], dtype="float32"),
    )

    results = dense_search("employee leave", db_path=db_path, limit=2)

    assert [result.chunk.chunk_id for result in results] == ["chunk_leave", "chunk_refund"]
    assert [result.dense_rank for result in results] == [1, 2]


def test_hybrid_search_returns_rrf_metadata(tmp_path: Path) -> None:
    db_path = tmp_path / "metadata.sqlite"
    record = make_record(tmp_path)
    chunks = [
        make_chunk("chunk_leave", "Medical leave requests use the HR portal."),
        make_chunk("chunk_refund", "Refund claims require the reimbursement form."),
    ]
    store_document(record, [], db_path)
    store_chunks("doc_search", chunks, db_path)
    rebuild_fts_index(db_path)

    results = hybrid_search("leave HR portal", db_path=db_path, limit=5)

    assert results
    assert results[0].rrf_rank == 1
    assert results[0].chunk.chunk_id == "chunk_leave"
    assert results[0].bm25_rank is not None or results[0].dense_rank is not None
