"""
embeddings.py
=============

Step 4 of the Document AI (RAG) project: turn every chunk into a list of numbers
that captures its **meaning**.

What is an embedding, in plain language?
----------------------------------------
A computer cannot compare sentences by meaning, so we translate each chunk into
a long list of numbers - a "vector" - using a model trained on millions of
sentence pairs. That list is the text's coordinates in "meaning space":

    "How much holiday do I get?"      -> [ 0.02, -0.11, 0.34, ... ]  (384 numbers)
    "Employees receive 25 days off"   -> [ 0.03, -0.09, 0.31, ... ]  (384 numbers)
    "The office is in Toronto"        -> [-0.27,  0.15, 0.02, ... ]  (384 numbers)

The first two land close together even though they share almost no words,
because they mean similar things. The third lands far away. That is the whole
trick behind semantic search: when a user asks a question, we embed the question
with the same model and fetch the chunks whose vectors are nearest. No keyword
matching, no LLM needed at this stage.

What model, and why this one?
-----------------------------
`all-MiniLM-L6-v2` (a sentence-transformers model) is about 90 MB, runs on a
normal CPU in milliseconds, and produces 384-number vectors. It is the standard
"good enough and fast" choice for small RAG projects.

What this file does NOT do
--------------------------
No vector database, no LLM, no chat UI. It produces the vectors and hands back a
plain list of records that the database step will store.

How to run it
-------------
From the project root, with the virtual environment activated:

    python -m src.embeddings

The first run downloads the model (~90 MB) from Hugging Face and caches it on
this machine; later runs start instantly and work offline.
"""

from __future__ import annotations

import numpy as np

from src.chunking import chunk_knowledge_base

# ---------------------------------------------------------------------------
# Settings (constants so every later step embeds text exactly the same way)
# ---------------------------------------------------------------------------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# How many chunks are embedded at once. Higher is faster but uses more RAM;
# 32 is a safe default for a normal laptop.
BATCH_SIZE = 32

# `normalize_embeddings=True` scales every vector to length 1. Then "how similar
# are two texts" is a simple dot product between 0 and 1, instead of a cosine
# formula we would have to write ourselves. Recommended for this model.
NORMALIZE = True


def load_embedding_model(model_name: str = MODEL_NAME):
    """Load the sentence-transformers model once and return it.

    Model loading takes a few seconds and uses memory, so load it ONCE and pass
    the same object to every embedding call - never inside a loop.

    The first run downloads the weights to a local cache
    (`~/.cache/huggingface`), so an internet connection is needed only then.
    """
    # Imported here, not at the top of the file, so that a missing package gives
    # one clear message instead of a wall of import errors.
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ImportError(
            "sentence-transformers is not installed in this environment.\n"
            "Install it with:\n"
            "    python -m pip install --only-binary=:all: sentence-transformers"
        ) from error

    try:
        return SentenceTransformer(model_name)
    except Exception as error:  # network down, no disk space, corrupt cache...
        raise RuntimeError(
            f"Could not load the embedding model '{model_name}'.\n"
            "The first run needs an internet connection to download ~90 MB.\n"
            f"Underlying error: {error}"
        ) from error


def embed_texts(model, texts: list[str], batch_size: int = BATCH_SIZE) -> np.ndarray:
    """Embed a list of strings and return a 2-D array of shape (texts, dimensions).

    Row `i` is the vector for `texts[i]`. `numpy` is used because these vectors
    get compared with fast linear algebra later.
    """
    if not texts:
        # Avoid calling the model with an empty list (it would fail).
        return np.empty((0, 0), dtype="float32")

    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=NORMALIZE,
        # No progress bar: we print our own clean report.
        show_progress_bar=False,
        # Always plain numpy arrays, never PyTorch tensors.
        convert_to_numpy=True,
    )
    return np.asarray(vectors, dtype="float32")


def embed_chunks(
    chunks: list,
    model=None,
    batch_size: int = BATCH_SIZE,
) -> list[dict]:
    """Embed every chunk and return one record per chunk.

    Each record keeps the text together with everything needed to cite it later:

        {
            "chunk_id":  "employee_handbook.md::chunk-010",
            "source":    "employee_handbook.md",
            "text":      "Employees receive 25 days of paid vacation ...",
            "embedding": [0.02, -0.11, ...],          # 384 floats
            "metadata":  {... every field from the loader and chunker ...},
        }

    The `embedding` is a plain Python list (not a numpy array) so the record can
    be saved as JSON or handed to a vector database without conversion.
    """
    if not chunks:
        return []

    if model is None:
        model = load_embedding_model()

    # Send all chunk texts to the model in one call; it batches internally.
    vectors = embed_texts(model, [chunk.page_content for chunk in chunks], batch_size)

    records: list[dict] = []
    for chunk, vector in zip(chunks, vectors):
        records.append(
            {
                # Copy the metadata so later steps can add fields without
                # changing the original chunk objects.
                "chunk_id": chunk.metadata.get("chunk_id"),
                "source": chunk.metadata.get("source"),
                "text": chunk.page_content,
                "embedding": vector.tolist(),
                "metadata": dict(chunk.metadata),
            }
        )

    return records


def embed_knowledge_base(model=None, batch_size: int = BATCH_SIZE) -> list[dict]:
    """Convenience wrapper: load + chunk the documents folder, then embed it."""
    chunks = chunk_knowledge_base()

    if not chunks:
        print("No chunks to embed - check the documents folder.")
        return []

    return embed_chunks(chunks, model=model, batch_size=batch_size)


def main() -> None:
    """Embed the knowledge base and print a verification report."""
    print(f"Model: {MODEL_NAME}")
    print("Loading the model (first run downloads ~90 MB)...")

    model = load_embedding_model()
    dimension = model.get_sentence_embedding_dimension()
    print(f"Model loaded. It outputs {dimension} numbers per text.\n")

    records = embed_knowledge_base(model=model)

    if not records:
        return

    print(f"Total chunks:            {len(records)}")
    print(f"Embeddings generated:    {sum(1 for r in records if r['embedding'])}\n")

    # --- per-document counts, to show nothing was skipped ---
    per_source: dict[str, int] = {}
    for record in records:
        per_source[record["source"]] = per_source.get(record["source"], 0) + 1

    print("Embeddings per document:")
    for source, count in per_source.items():
        print(f"  {source:<26} {count}")
    print()

    # --- verification ---
    dimensions = {len(record["embedding"]) for record in records}
    all_values = np.array([v for record in records for v in record["embedding"]], dtype="float32")

    print("Verification:")
    print(f"  Every chunk has an embedding:  {all(len(r['embedding']) > 0 for r in records)}")
    print(f"  All same dimensions:           {len(dimensions) == 1} (sizes: {sorted(dimensions)})")
    print(f"  Dimensions match the model:    {dimensions == {dimension}} ({dimension})")
    print(f"  All values numeric and finite: {bool(np.isfinite(all_values).all())}")
    print(
        f"  Value range:                   {all_values.min():.4f} to {all_values.max():.4f} "
        f"(mean {all_values.mean():.4f})"
    )
    print(f"  Chunk IDs preserved:           {all(r['chunk_id'] for r in records)}")
    print(f"  Sources preserved:             {all(r['source'] for r in records)}")
    print(f"  Metadata preserved:            {all(r['metadata'] for r in records)}")
    print(f"  No empty texts embedded:       {all(r['text'].strip() for r in records)}")

    # Vectors are normalised, so their length should be 1.0 (within rounding).
    lengths = [float(np.linalg.norm(r["embedding"])) for r in records]
    print(f"  Vector length (should be 1.0): {min(lengths):.4f} to {max(lengths):.4f}")

    # --- a sample of one vector ---
    sample = records[0]
    print(f"\nSample embedding for {sample['chunk_id']}:")
    print(f"  Text:      {sample['text'][:100].strip()}...")
    print(f"  First 8 of {len(sample['embedding'])} numbers: "
          f"[{', '.join(f'{v:+.4f}' for v in sample['embedding'][:8])}]")

    # --- a tiny "does it capture meaning?" check, no LLM involved ---
    question = "How many paid vacation days do employees get?"
    question_vector = embed_texts(model, [question])[0]
    similarities = np.array([float(np.dot(question_vector, r["embedding"])) for r in records])
    best = int(similarities.argmax())

    print(f"\nSanity check - closest chunk to: \"{question}\"")
    print(f"  Similarity: {similarities[best]:.3f}")
    print(f"  Chunk:      {records[best]['chunk_id']} ({records[best]['source']})")
    print(f"  Text:       {records[best]['text'][:140].strip()}...")


if __name__ == "__main__":
    main()
