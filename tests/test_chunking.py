from artifact_rag.chunking import build_chunks, child_chunks, parent_chunks
from artifact_rag.models import Artifact, ArtifactType


def make_artifact(order: int, text: str, section: list[str] | None = None) -> Artifact:
    return Artifact(
        artifact_id=f"doc_test:p1:a{order}",
        doc_id="doc_test",
        type=ArtifactType.TEXT,
        page=1,
        order=order,
        section_path=section or ["Policy", "Leave"],
        raw_content=text,
        clean_content=text,
    )


def test_build_chunks_creates_parent_and_children() -> None:
    artifacts = [
        make_artifact(1, "Employees request leave through the HR portal."),
        make_artifact(2, "Managers review the request before HR approval."),
        make_artifact(3, "The reimbursement form is linked in the policy."),
    ]

    chunks = build_chunks(artifacts, child_target_words=8, child_max_words=16)

    parents = parent_chunks(chunks)
    children = child_chunks(chunks)

    assert len(parents) == 1
    assert children
    assert all(child.parent_id == parents[0].chunk_id for child in children)
    assert "Section: Policy > Leave" in children[0].embedding_text
    assert "Artifact types: text" in children[0].embedding_text


def test_build_chunks_is_deterministic() -> None:
    artifacts = [
        make_artifact(1, "First paragraph."),
        make_artifact(2, "Second paragraph."),
    ]

    first = build_chunks(artifacts)
    second = build_chunks(artifacts)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]


def test_advanced_chunking_splits_long_artifact_by_sentence_with_overlap() -> None:
    text = (
        "Employees submit leave requests in the HR portal. "
        "Managers review every leave request before HR approval. "
        "The HR team stores final approval records in the employee file. "
        "Finance does not process leave requests through reimbursement forms."
    )

    chunks = build_chunks(
        [make_artifact(1, text)],
        child_target_words=10,
        child_max_words=18,
    )
    children = child_chunks(chunks)

    assert len(children) >= 2
    assert all(child.metadata["chunker_version"] == "structure-semantic-hierarchical-v2" for child in children)
    assert children[0].display_text.endswith(".")
    assert "Managers review every leave request" in children[0].display_text
    assert "Managers review every leave request" in children[1].display_text
