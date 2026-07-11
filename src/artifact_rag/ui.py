"""Streamlit UI entry point."""

from __future__ import annotations

import streamlit as st

from artifact_rag import __version__
from artifact_rag.capabilities import capability_report
from artifact_rag.citations import evidence_from_chunks, format_source
from artifact_rag.generate import generate_answer
from artifact_rag.ingest import DuplicateDocumentError, ingest_pdf, load_document_registry
from artifact_rag.paths import BRONZE_DIR, GOLD_DIR, SILVER_DIR, ensure_data_dirs
from artifact_rag.pdf_parse import extract_artifacts
from artifact_rag.retrieve import hybrid_search, rebuild_fts_index
from artifact_rag.embeddings import build_embedding_index
from artifact_rag.ollama_client import is_ollama_available
from artifact_rag.rerank import rerank
from artifact_rag.chunking import build_chunks, child_chunks
from artifact_rag.storage import DEFAULT_DB_PATH, save_canonical_json, store_chunks, store_document


def main() -> None:
    ensure_data_dirs()

    st.set_page_config(page_title="Artifact-Aware RAG", layout="wide")
    st.title("Artifact-Aware Citation-First Document RAG")
    st.caption(f"Version {__version__}")

    with st.expander("Runtime capabilities"):
        caps = capability_report()
        st.dataframe(
            [{"capability": name, "available": available} for name, available in caps.items()],
            use_container_width=True,
        )

    st.write("Upload PDFs to register them in Bronze storage.")

    uploads = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True)
    if uploads:
        temp_dir = BRONZE_DIR.parent / "_uploads"
        temp_dir.mkdir(parents=True, exist_ok=True)
        for upload in uploads:
            temp_path = temp_dir / upload.name
            temp_path.write_bytes(upload.getbuffer())
            try:
                record = ingest_pdf(temp_path)
                artifacts = extract_artifacts(record.bronze_path or temp_path)
                chunks = build_chunks(artifacts)
                save_canonical_json(record, artifacts)
                store_document(record, artifacts)
                store_chunks(record.doc_id, chunks)
                rebuild_fts_index()
                embedding_status = "fallback dense search"
                if is_ollama_available() and build_embedding_index(child_chunks(chunks)):
                    embedding_status = "Qwen/Ollama embeddings"
                st.success(
                    f"Ingested {record.filename} as {record.doc_id} "
                    f"with {len(artifacts)} artifacts and {len(child_chunks(chunks))} child chunks "
                    f"({embedding_status})"
                )
            except DuplicateDocumentError as error:
                st.warning(str(error))
            except Exception as error:
                st.error(f"Could not process {upload.name}: {error}")

    registry = load_document_registry()
    st.subheader("Registered documents")
    if registry:
        st.dataframe(
            [
                {
                    "doc_id": record["doc_id"],
                    "filename": record["filename"],
                    "pages": record.get("page_count"),
                    "status": record["status"],
                }
                for record in registry.values()
            ],
            use_container_width=True,
        )
    else:
        st.info("No PDFs ingested yet.")

    st.subheader("Search")
    query = st.text_input("Ask a retrieval query")
    if query:
        rebuild_fts_index()
        results = hybrid_search(query, limit=10)
        if results:
            candidate_chunks = [result.chunk for result in results]
            selected_chunks = rerank(query, candidate_chunks, limit=5)
            evidence = evidence_from_chunks(selected_chunks)
            answer = generate_answer(query, evidence)

            st.markdown("#### Grounded answer")
            if answer["insufficient_evidence"]:
                st.warning(answer["answer"])
            else:
                st.write(answer["answer"])

            st.markdown("#### Evidence")
            for item in evidence:
                with st.expander(f"[{item.evidence_id}] {format_source(item)}"):
                    st.write(item.text)

            st.markdown("#### Retrieval diagnostics")
            for result in results:
                with st.expander(
                    f"RRF #{result.rrf_rank} | {result.chunk.doc_id} | pages {result.chunk.pages}"
                ):
                    st.write(result.chunk.display_text)
                    st.caption(
                        f"BM25 rank: {result.bm25_rank or '-'} | "
                        f"Dense rank: {result.dense_rank or '-'} | "
                        f"RRF score: {result.score:.4f}"
                    )
        else:
            st.info("No matching chunks found.")

    with st.expander("Data folders"):
        st.code(
            f"Bronze: {BRONZE_DIR}\nSilver: {SILVER_DIR}\nGold: {GOLD_DIR}\nSQLite: {DEFAULT_DB_PATH}",
            language="text",
        )


if __name__ == "__main__":
    main()
