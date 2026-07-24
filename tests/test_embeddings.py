from pathlib import Path

import numpy as np

from artifact_rag.models import Chunk


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc_embeddings",
        parent_id=None,
        artifact_ids=[],
        pages=[1],
        section_path=[],
        display_text=text,
        search_text=text,
        embedding_text=text,
        metadata={"level": "child"},
    )


class FakeSentenceTransformer:
    model_name_seen: str | None = None
    encode_kwargs_seen: dict | None = None
    max_seq_length_seen: int | None = None

    def __init__(self, model_name: str):
        FakeSentenceTransformer.model_name_seen = model_name
        self._max_seq_length = None

    @property
    def max_seq_length(self):
        return self._max_seq_length

    @max_seq_length.setter
    def max_seq_length(self, value):
        self._max_seq_length = value
        FakeSentenceTransformer.max_seq_length_seen = value

    def encode(self, texts, **kwargs):
        FakeSentenceTransformer.encode_kwargs_seen = kwargs
        normalize_embeddings = kwargs.get("normalize_embeddings", True)
        vectors = []
        for text in texts:
            if "leave" in text.lower():
                vectors.append([3.0, 0.0])
            else:
                vectors.append([0.0, 4.0])
        array = np.asarray(vectors, dtype=np.float32)
        if normalize_embeddings:
            array = array / np.linalg.norm(array, axis=1, keepdims=True)
        return array


def test_build_embedding_index_uses_hugging_face_qwen_biencoder(tmp_path: Path, monkeypatch) -> None:
    from artifact_rag import embeddings

    FakeSentenceTransformer.model_name_seen = None
    monkeypatch.setattr(embeddings, "_SentenceTransformer", FakeSentenceTransformer)
    monkeypatch.setattr(embeddings, "_BI_ENCODER", None)
    calls = {}
    monkeypatch.setattr(
        embeddings,
        "upsert_chunk_vectors",
        lambda chunks, vectors, store_dir: calls.update({"count": len(chunks), "store_dir": store_dir}),
    )

    ok = embeddings.build_embedding_index(
        [
            make_chunk("chunk_leave", "Medical leave request policy"),
            make_chunk("chunk_refund", "Reimbursement form policy"),
        ],
        embeddings_path=tmp_path / "embeddings.npy",
        chunk_ids_path=tmp_path / "chunk_ids.json",
        config_path=tmp_path / "embedding_config.json",
        vector_store_dir=tmp_path / "vector_db",
    )

    matrix = np.load(tmp_path / "embeddings.npy")
    config_text = (tmp_path / "embedding_config.json").read_text(encoding="utf-8")

    assert ok is True
    assert FakeSentenceTransformer.model_name_seen == "Qwen/Qwen3-Embedding-0.6B"
    assert matrix.shape == (2, 2)
    assert np.allclose(np.linalg.norm(matrix, axis=1), [1.0, 1.0])
    assert "Qwen/Qwen3-Embedding-0.6B" in config_text
    assert "huggingface_sentence_transformers" in config_text
    assert calls["count"] == 2
    assert calls["store_dir"] == tmp_path / "vector_db"


def test_build_embedding_index_can_limit_batch_and_sequence_length(tmp_path: Path, monkeypatch) -> None:
    from artifact_rag import embeddings

    FakeSentenceTransformer.encode_kwargs_seen = None
    FakeSentenceTransformer.max_seq_length_seen = None
    monkeypatch.setattr(embeddings, "_SentenceTransformer", FakeSentenceTransformer)
    monkeypatch.setattr(embeddings, "_BI_ENCODER", None)
    monkeypatch.setattr(embeddings, "upsert_chunk_vectors", lambda chunks, vectors, store_dir: None)

    embeddings.build_embedding_index(
        [make_chunk("chunk_leave", "Medical leave request policy")],
        embeddings_path=tmp_path / "embeddings.npy",
        chunk_ids_path=tmp_path / "chunk_ids.json",
        config_path=tmp_path / "embedding_config.json",
        vector_store_dir=tmp_path / "vector_db",
        batch_size=1,
        max_seq_length=512,
    )

    assert FakeSentenceTransformer.max_seq_length_seen == 512
    assert FakeSentenceTransformer.encode_kwargs_seen is not None
    assert FakeSentenceTransformer.encode_kwargs_seen["batch_size"] == 1


def test_query_embedding_uses_same_hugging_face_biencoder(monkeypatch) -> None:
    from artifact_rag import embeddings

    FakeSentenceTransformer.model_name_seen = None
    monkeypatch.setattr(embeddings, "_SentenceTransformer", FakeSentenceTransformer)
    monkeypatch.setattr(embeddings, "_BI_ENCODER", None)

    vector = embeddings.query_embedding("How do employees request leave?")

    assert FakeSentenceTransformer.model_name_seen == "Qwen/Qwen3-Embedding-0.6B"
    assert vector is not None
    assert vector.tolist() == [1.0, 0.0]
