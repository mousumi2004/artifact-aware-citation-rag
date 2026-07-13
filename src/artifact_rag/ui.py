"""Streamlit UI entry point."""

from __future__ import annotations

import os

import streamlit as st

from artifact_rag import __version__
from artifact_rag.capabilities import capability_report
from artifact_rag.citations import evidence_from_chunks, format_source
from artifact_rag.generate import generate_answer
from artifact_rag.ingest import DuplicateDocumentError, load_document_registry
from artifact_rag.paths import BRONZE_DIR, GOLD_DIR, SILVER_DIR, ensure_data_dirs
from artifact_rag.retrieve import hybrid_search, rebuild_fts_index
from artifact_rag.rerank import rerank
from artifact_rag.pipeline import process_bronze_directory, process_uploaded_file
from artifact_rag.storage import DEFAULT_DB_PATH, load_artifacts, load_chunks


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
                result = process_uploaded_file(temp_path)
                st.success(
                    f"Ingested {result['filename']} as {result['doc_id']} "
                    f"with {result['artifacts']} artifacts and {result['child_chunks']} child chunks "
                    f"({result['embedding_status']} embeddings)"
                )
            except DuplicateDocumentError as error:
                st.warning(str(error))
            except Exception as error:
                st.error(f"Could not process {upload.name}: {error}")

    with st.expander("Index maintenance"):
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Rebuild FTS index"):
                rebuild_fts_index()
                st.success("FTS index rebuilt.")
        with col2:
            if st.button("Reprocess Bronze PDFs"):
                results = process_bronze_directory()
                st.success(f"Processed {len(results)} PDF(s).")
                st.json(results)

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
                    "artifacts": len(load_artifacts(record["doc_id"])),
                    "child_chunks": len(load_chunks(record["doc_id"], level="child")),
                }
                for record in registry.values()
            ],
            use_container_width=True,
        )
    else:
        st.info("No PDFs ingested yet.")

    st.subheader("Search")
    query = st.text_input("Ask a retrieval query")
    use_ollama_generation = st.checkbox(
        "Use Ollama/Qwen generation when available",
        value=False,
        help="The first local model response can be slow on CPU. Leave off for fast extractive answers.",
    )
    if query:
        if use_ollama_generation:
            os.environ["ARTIFACT_RAG_USE_OLLAMA_GENERATION"] = "1"
        else:
            os.environ.pop("ARTIFACT_RAG_USE_OLLAMA_GENERATION", None)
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
