from artifact_rag.citations import evidence_from_chunks, format_source, validate_citations
from artifact_rag.generate import generate_answer
from artifact_rag.models import Chunk
from artifact_rag.rerank import rerank


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc_policy",
        parent_id="parent_policy",
        artifact_ids=[f"artifact_{chunk_id}"],
        pages=[2],
        section_path=["Benefits", "Leave"],
        display_text=text,
        search_text=text,
        embedding_text=f"Document: doc_policy\nSection: Benefits > Leave\nPages: 2\n\n{text}",
        metadata={"level": "child"},
    )


def test_rerank_prefers_direct_evidence() -> None:
    chunks = [
        make_chunk("chunk_refund", "Refund requests use the finance form."),
        make_chunk("chunk_leave", "Medical leave requests use the HR portal."),
    ]

    ranked = rerank("medical leave HR portal", chunks, limit=1)

    assert ranked[0].chunk_id == "chunk_leave"


def test_evidence_from_chunks_assigns_source_metadata() -> None:
    evidence = evidence_from_chunks(
        [make_chunk("chunk_leave", "Medical leave requests use the HR portal.")]
    )

    assert evidence[0].evidence_id == "E1"
    assert evidence[0].page == 2
    assert format_source(evidence[0]) == "doc_policy - page 2 - Benefits > Leave"


def test_generate_answer_cites_supplied_evidence() -> None:
    evidence = evidence_from_chunks(
        [make_chunk("chunk_leave", "Medical leave requests use the HR portal.")]
    )

    answer = generate_answer("How do employees request medical leave?", evidence)

    assert answer["insufficient_evidence"] is False
    assert "[E1]" in answer["answer"]
    assert validate_citations(answer, evidence)


def test_generate_answer_refuses_without_evidence() -> None:
    answer = generate_answer("What is the parking policy?", [])

    assert answer["insufficient_evidence"] is True
    assert answer["citations"] == []

