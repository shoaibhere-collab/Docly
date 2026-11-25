"""
vector_store.py
===============

Step 5 of the Document AI (RAG) project: save the embeddings to disk so they are
computed once and then reused, instead of being thrown away after every run.

Why save them at all?
---------------------
Step 4 proved we can turn 85 chunks into 85 vectors - but only in memory. Close
the program and they are gone, so the next run has to embed everything again.
Saving them once means:

  * the expensive work happens a single time,
  * the chatbot starts instantly,
  * and answers are reproducible, because the stored vectors never change.

What is a "vector store"?
-------------------------
Very little, at this size. It is two files that always travel together:

    data/vectorstore/vectors.npy   the 85 x 384 grid of numbers (a numpy array)
    data/vectorstore/records.json  which chunk each row belongs to

Row `i` of the grid belongs to record `i` in the JSON. That indirection is the
entire trick: the maths stays in a fast array, while the text and citations
stay in something human-readable. 85 chunks x 384 numbers is about 130 KB, so a
plain numpy file and JSON are plenty.

Why not ChromaDB / FAISS / Pinecone yet?
----------------------------------------
They solve problems this project does not have yet: millions of vectors, live
updates, filtering, or sharing one index between many servers. They also add a
large dependency (and this machine has no C compiler and a slow connection).
The honest answer for a knowledge base this small is "numpy, and search with a
matrix multiply". When the data grows, only this file changes - every later step
talks to `VectorStore`, not to the file format.

How similarity is computed
--------------------------
Step 4 normalised every vector to length 1.0, so the dot product of a question
vector with a chunk vector *is* their cosine similarity, from -1 to 1 (in
practice 0 to 1 here). A matrix multiply scores every chunk at once.

How to run it
-------------
From the project root, with the virtual environment activated:

    python -m src.vector_store

It builds the store, saves it, loads it back from disk, and prints a report
proving the round trip lost nothing.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.embeddings import MODEL_NAME, embed_texts, embed_knowledge_base

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# The store lives at data/vectorstore/ next to this project's other generated
# data. `__file__` is src/vector_store.py, so `.parents[1]` is the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_DIR = PROJECT_ROOT / "data" / "vectorstore"

VECTORS_FILE = "vectors.npy"
RECORDS_FILE = "records.json"

# Bumped when the on-disk layout changes, so an old file can be detected instead
# of being silently misread.
STORE_FORMAT_VERSION = 1

DEFAULT_TOP_K = 5


class VectorStore:
    """An in-memory index of vectors plus the chunk records they belong to.

    Build one with `build()`, write it with `save()`, read it back with `load()`,
    and question it with `search()`. Save/load are deliberately separate: writing
    is a decision (it replaces the file), so it should be explicit.
    """

    def __init__(
        self,
        vectors: np.ndarray,
        records: list[dict],
        model_name: str = MODEL_NAME,
    ) -> None:
        self.vectors = np.asarray(vectors, dtype="float32")
        self.records = records
        self.model_name = model_name

        # Catch a mismatched pair immediately: it would otherwise show up as
        # wrong answers instead of an error.
        if len(self.vectors) != len(self.records):
            raise ValueError(
                f"vectors and records disagree: {len(self.vectors)} vectors "
                f"but {len(self.records)} records"
            )

    # -- basics ------------------------------------------------------------
    @property
    def dimension(self) -> int:
        """How many numbers each vector holds (384 for all-MiniLM-L6-v2)."""
        return int(self.vectors.shape[1]) if len(self.vectors) else 0

    def __len__(self) -> int:
        return len(self.records)

    def __repr__(self) -> str:
        return f"VectorStore({len(self)} vectors, {self.dimension} dimensions)"

    # -- creation ----------------------------------------------------------
    @classmethod
    def build(cls, model=None) -> "VectorStore":
        """Embed the knowledge base and wrap the result in a store.

        `model` is passed straight through to Step 4. Leave it as None and the
        embedding model is loaded here (slow, ~90 MB the first time).
        """
        records = embed_knowledge_base(model=model)
        if not records:
            return cls(np.empty((0, 0), dtype="float32"), [])

        vectors = np.array([record["embedding"] for record in records], dtype="float32")

        # Step 4 returns each vector inside its record. Here the vectors get their
        # own .npy file, so keeping the copy in every record would duplicate the
        # numbers (384 floats is ~9 KB per chunk) and create two places that could
        # disagree. Records therefore keep only text and metadata.
        stored_records = [
            {key: value for key, value in record.items() if key != "embedding"}
            for record in records
        ]

        model_name = getattr(model, "model_name_or_path", None) or MODEL_NAME
        return cls(vectors, stored_records, model_name=str(model_name))

    # -- disk --------------------------------------------------------------
    def save(self, store_dir: Path | str = STORE_DIR) -> Path:
        """Write the vectors and the records into `store_dir`.

        Two files are written, then a small manifest is updated last so that a
        crash mid-save leaves an obviously incomplete store rather than a
        half-replaced one. Re-saving simply overwrites - running the build twice
        must never duplicate chunks.
        """
        store_dir = Path(store_dir)
        store_dir.mkdir(parents=True, exist_ok=True)

        np.save(store_dir / VECTORS_FILE, self.vectors)

        with open(store_dir / RECORDS_FILE, "w", encoding="utf-8") as handle:
            json.dump(self.records, handle, ensure_ascii=False, indent=2)

        manifest = {
            "format_version": STORE_FORMAT_VERSION,
            "model_name": self.model_name,
            "dimension": self.dimension,
            "count": len(self),
            "normalized": True,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with open(store_dir / "manifest.json", "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)

        return store_dir

    @classmethod
    def load(cls, store_dir: Path | str = STORE_DIR) -> "VectorStore":
        """Read a store written by `save()`.

        The manifest is checked first so an outdated or hand-edited file gives a
        clear message instead of mysterious results later.
        """
        store_dir = Path(store_dir)
        manifest_path = store_dir / "manifest.json"

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"No vector store found in {store_dir}.\n"
                "Build it once with:  python -m src.vector_store"
            )

        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)

        if manifest.get("format_version") != STORE_FORMAT_VERSION:
            raise ValueError(
                f"Store format {manifest.get('format_version')} is not supported "
                f"by this code (expected {STORE_FORMAT_VERSION}). "
                "Rebuild it with:  python -m src.vector_store"
            )

        vectors = np.load(store_dir / VECTORS_FILE)
        with open(store_dir / RECORDS_FILE, encoding="utf-8") as handle:
            records = json.load(handle)

        # The constructor checks vectors-vs-records, but a manifest that
        # disagrees with both would slip through and only show up as quietly
        # missing chunks during retrieval.
        expected_count = manifest.get("count")
        if expected_count is not None and expected_count != len(records):
            raise ValueError(
                f"Store is inconsistent: the manifest says {expected_count} chunks "
                f"but {len(records)} were read from {RECORDS_FILE} in {store_dir}.\n"
                "Rebuild it with:  python -m src.vector_store"
            )

        return cls(vectors, records, model_name=manifest.get("model_name", MODEL_NAME))

    # -- use ---------------------------------------------------------------
    def search(self, query_vector, k: int = DEFAULT_TOP_K) -> list[dict]:
        """Return the `k` chunks whose vectors are closest to `query_vector`.

        Because vectors are normalised, `vectors @ query` computes every cosine
        similarity in one step. Results are dictionaries with the record fields
        plus `score` (1.0 = identical meaning, 0.0 = unrelated).
        """
        if not len(self):
            return []

        query = np.asarray(query_vector, dtype="float32").reshape(-1)

        # numpy's own message for a shape mismatch is "matmul: Input operand 1
        # has a mismatch...", which says nothing about the real cause: the
        # question was embedded with a different model than the chunks.
        if query.shape[0] != self.dimension:
            raise ValueError(
                f"Query vector has {query.shape[0]} dimensions but the store holds "
                f"{self.dimension}. The question must be embedded with the same "
                f"model as the chunks ({self.model_name})."
            )

        scores = self.vectors @ query

        # Take the highest scores. `argsort` sorts ascending, so reverse it.
        k = max(1, min(k, len(self)))
        best = np.argsort(scores)[::-1][:k]

        results = []
        for index in best:
            record = dict(self.records[int(index)])
            record["score"] = float(scores[int(index)])
            results.append(record)
        return results

    def search_text(self, model, question: str, k: int = DEFAULT_TOP_K) -> list[dict]:
        """Convenience: embed `question` with `model`, then call `search()`."""
        query_vector = embed_texts(model, [question])[0]
        return self.search(query_vector, k=k)


def build_vector_store(model=None, store_dir: Path | str = STORE_DIR) -> VectorStore:
    """Embed the knowledge base, save the result, and return the store."""
    store = VectorStore.build(model=model)
    if len(store):
        store.save(store_dir)
    return store


def load_vector_store(store_dir: Path | str = STORE_DIR) -> VectorStore:
    """Load the saved store from disk."""
    return VectorStore.load(store_dir)


def file_size(path: Path) -> str:
    """Human-readable file size, for the report."""
    size = path.stat().st_size
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def main() -> None:
    """Build, save, reload, and verify the store."""
    print(f"Store location: {STORE_DIR}\n")

    # -- 1. build and save (the slow part: embeddings are computed here) ----
    print("Building the store from the knowledge base...")
    store = build_vector_store()
    if not len(store):
        print("Nothing to store - check the documents folder.")
        return

    print(f"Saved {len(store)} vectors of {store.dimension} dimensions.\n")

    # -- 2. read it back from disk (proves the files are usable) ------------
    print("Reloading it from disk...")
    reloaded = load_vector_store()
    print(f"Reloaded: {reloaded}\n")

    # -- 3. files on disk --------------------------------------------------
    print("Files written:")
    for name in (VECTORS_FILE, RECORDS_FILE, "manifest.json"):
        path = STORE_DIR / name
        print(f"  {name:<16} {file_size(path):>10}")

    with open(STORE_DIR / "manifest.json", encoding="utf-8") as handle:
        manifest = json.load(handle)
    print(f"\nManifest: format {manifest['format_version']}, model {manifest['model_name']},"
          f" {manifest['count']} chunks, created {manifest['created_at']}")

    # -- 4. verification: the round trip must lose nothing ------------------
    same_ids = [r["chunk_id"] for r in store.records] == [r["chunk_id"] for r in reloaded.records]
    same_texts = [r["text"] for r in store.records] == [r["text"] for r in reloaded.records]
    same_vectors = bool(np.allclose(store.vectors, reloaded.vectors, atol=1e-6))
    unique_ids = len({r["chunk_id"] for r in reloaded.records}) == len(reloaded)

    print("\nVerification:")
    print(f"  Chunk count matches:        {len(store) == len(reloaded)} ({len(reloaded)})")
    print(f"  Shape matches:              {reloaded.vectors.shape == store.vectors.shape} {reloaded.vectors.shape}")
    print(f"  Vectors identical on disk:  {same_vectors}")
    print(f"  Chunk IDs identical:        {same_ids}")
    print(f"  Chunk texts identical:      {same_texts}")
    print(f"  No duplicate chunk IDs:     {unique_ids}")
    print(f"  Sources present:            {all(r['source'] for r in reloaded.records)}")
    print(f"  Metadata present:           {all(r['metadata'] for r in reloaded.records)}")
    print(f"  Every vector non-zero:      {bool(np.abs(reloaded.vectors).sum(axis=1).all())}")

    # -- 5. searching the saved store --------------------------------------
    # This is the payoff: no re-embedding of the documents, just the question.
    question = "How many paid vacation days do employees get?"
    print(f'\nSearching the saved store for: "{question}"')

    from src.embeddings import load_embedding_model

    model = load_embedding_model()
    results = reloaded.search_text(model, question, k=3)

    for rank, result in enumerate(results, start=1):
        text = " ".join(result["text"].split())
        print(f"\n  {rank}. score {result['score']:.3f}  {result['chunk_id']}")
        print(f"     source: {result['source']}")
        print(f"     {text[:130]}...")

    print("\nNote: this is a direct lookup in the saved store. The chatbot that asks")
    print("the question and writes an answer from these chunks is a later step.")


if __name__ == "__main__":
    main()
