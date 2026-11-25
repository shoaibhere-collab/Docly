"""
chunking.py
===========

Step 3 of the Document AI (RAG) project: cut each loaded document into small,
overlapping pieces called **chunks**.

Why chunk at all?
-----------------
An LLM cannot be handed three whole documents with every question - that is slow,
expensive, and buries the answer in noise. Instead we cut the text into pieces of
a few hundred characters, and later the chatbot will fetch only the 3-5 pieces
that look relevant to the question. Small pieces = precise, cheap answers.

Why overlap the pieces?
-----------------------
If we cut cleanly, a sentence can be chopped in half and lose its meaning
("Annual leave is 25" | "days plus 4 Nova Days"). Overlapping the end of one
chunk with the start of the next keeps those sentences intact in at least one
chunk. Here: 500 characters per chunk, 100 characters of overlap.

Why "Recursive", and why split on spaces?
-----------------------------------------
`RecursiveCharacterTextSplitter` tries the nicest break first, then falls back:
paragraph break -> line break -> sentence -> space -> single character.

This project uses the space-level breaks (`SEPARATORS` below), which is a
deliberate trade-off, measured while testing:

  * If we let it break on paragraphs and sentences first, LangChain can only
    repeat *whole* paragraphs/sentences as overlap. A bullet in these documents
    is often 150-250 characters - bigger than the 100-character overlap - so the
    repeat is impossible and neighbouring chunks share nothing. Paragraph-first
    splitting also produced 15 orphan chunks that were just a heading like
    "## 4. Annual Leave", which retrieves nothing useful.
  * Breaking on spaces instead means a chunk always ends at a word boundary, so
    the 100-character overlap can always be applied: every neighbouring pair of
    chunks really does share 80-100 characters (verified in the report below).
    The price is that a chunk can start mid-sentence - but the overlap carries
    the missing words, which is exactly what overlap is for.

If you ever prefer sentence-aligned chunks over guaranteed overlap, change
`SEPARATORS` to `[". ", " ", ""]` - one line, nothing else.

What is a chunk?
----------------
Still a LangChain `Document` (same shape as the loader returns), so the whole
pipeline downstream speaks one language:

    Document(page_content="...", metadata={"source": "employee_handbook.md",
                                            "chunk_id": "employee_handbook.md::chunk-002", ...})

How to run it
-------------
From the project root, with the virtual environment activated:

    python -m src.chunking
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.document_loader import load_documents

# ---------------------------------------------------------------------------
# Settings (kept as constants so later steps can reuse the exact same numbers)
# ---------------------------------------------------------------------------
CHUNK_SIZE = 500      # maximum characters in one chunk
CHUNK_OVERLAP = 100   # characters repeated from the end of the previous chunk

# Where the splitter is allowed to break the text, best option first. Space and
# single-character are the last resort; see the note above about why we start
# there instead of at paragraph level.
SEPARATORS = [" ", ""]

# Used only by the terminal report.
PREVIEW_LENGTH = 120


def build_splitter(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """Create the text splitter with the settings for this project.

    The splitter walks the `SEPARATORS` list in order: it breaks on spaces, and
    only if a single "word" is itself longer than `chunk_size` does it cut
    mid-word. Chunks therefore stay under `chunk_size` characters in practice.
    """
    if chunk_overlap >= chunk_size:
        # Overlap must be smaller than the chunk, otherwise chunks would never
        # move forward through the text.
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Count characters, not tokens (tokens need a model-specific tokenizer).
        length_function=len,
        # Drop the whitespace left over at the edges of each chunk.
        strip_whitespace=True,
        # Keep the spaces we split on, so words are not glued back together.
        keep_separator=True,
        # Break on spaces first, characters as the last resort.
        separators=SEPARATORS,
    )


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split `documents` into chunks and give every chunk its own metadata.

    For each chunk we copy the original metadata (so `source` survives) and add:

      * `chunk_id`      - unique label, e.g. "employee_handbook.md::chunk-003"
      * `chunk_index`   - 0-based position inside its source document
      * `chunk_total`   - how many chunks that source document produced
      * `chunk_char_count` - size of this chunk, in characters

    Note the name `chunk_char_count`: the loader already uses `character_count`
    for the whole document, and overwriting it would throw that original value
    away. Every loader field therefore survives untouched.

    Returns a flat list of chunks: document 1's chunks, then document 2's, etc.
    """
    splitter = build_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    all_chunks: list[Document] = []

    for document in documents:
        # `split_documents` here is LangChain's method on the splitter object
        # (not this file's function) - it copies metadata into every chunk for us.
        chunks = splitter.split_documents([document])

        total = len(chunks)

        for index, chunk in enumerate(chunks):
            source = chunk.metadata.get("source", "unknown")
            chunk.metadata.update(
                {
                    "chunk_id": f"{source}::chunk-{index:03d}",
                    "chunk_index": index,
                    "chunk_total": total,
                    "chunk_char_count": len(chunk.page_content),
                }
            )

        all_chunks.extend(chunks)

    return all_chunks


def chunk_knowledge_base(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Convenience wrapper: load the documents folder, then chunk everything."""
    documents = load_documents()
    return split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def measure_overlap(first: str, second: str, maximum: int = CHUNK_OVERLAP) -> int:
    """Return how many characters the end of `first` shares with the start of `second`.

    Used by the test report to prove the overlap really happens. The measured
    value can be slightly under `maximum`, because the chunk boundary snaps to a
    word boundary (a word is never cut in half just to hit exactly 100).
    """
    for length in range(min(maximum, len(first), len(second)), 0, -1):
        if first[-length:] == second[:length]:
            return length
    return 0


def preview(text: str, length: int = PREVIEW_LENGTH) -> str:
    """Return a short single-line preview of a chunk."""
    flat_text = " ".join(text.split())
    if len(flat_text) <= length:
        return flat_text
    return flat_text[:length].rstrip() + "..."


def main() -> None:
    """Chunk the knowledge base and print a verification report."""
    chunks = chunk_knowledge_base()

    if not chunks:
        print("No chunks produced - check the documents folder.")
        return

    print(f"Chunk size: {CHUNK_SIZE} characters   Overlap: {CHUNK_OVERLAP} characters\n")

    # --- how many chunks per source file ---
    per_document: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata["source"]
        per_document[source] = per_document.get(source, 0) + 1

    print(f"Total chunks: {len(chunks)}\n")
    print("Chunks per document:")
    for source, count in per_document.items():
        print(f"  {source:<26} {count}")
    print()

    # --- chunk list ---
    print("Chunks (id / source / characters):")
    for chunk in chunks:
        metadata = chunk.metadata
        print(
            f"  {metadata['chunk_id']:<38} "
            f"{metadata['source']:<26} "
            f"{metadata['chunk_char_count']:>4} chars"
        )
    print()

    # --- a few previews ---
    print("Sample previews:")
    for chunk in [chunks[0], chunks[len(chunks) // 2], chunks[-1]]:
        print(f"  {chunk.metadata['chunk_id']}")
        print(f"    {preview(chunk.page_content)}\n")

    # --- verification ---
    print("Verification:")
    print(f"  All chunks non-empty:  {all(c.page_content.strip() for c in chunks)}")

    ids = [c.metadata["chunk_id"] for c in chunks]
    print(f"  Chunk IDs unique:      {len(ids) == len(set(ids))} ({len(set(ids))} distinct)")

    print(f"  All keep 'source':     {all('source' in c.metadata for c in chunks)}")
    print(f"  All keep word counts:  {all('word_count' in c.metadata for c in chunks)}")
    print(f"  All keep file paths:   {all('file_path' in c.metadata for c in chunks)}")

    longest = max(c.metadata["chunk_char_count"] for c in chunks)
    print(f"  Largest chunk:         {longest} chars (limit {CHUNK_SIZE})")

    # Check overlap between consecutive chunks of the same file.
    overlaps: list[int] = []
    for previous, current in zip(chunks, chunks[1:]):
        if previous.metadata["source"] != current.metadata["source"]:
            continue
        overlaps.append(measure_overlap(previous.page_content, current.page_content))

    if overlaps:
        print(
            f"  Overlap between chunks: {min(overlaps)}-{max(overlaps)} chars "
            f"(configured {CHUNK_OVERLAP}, {sum(1 for o in overlaps if o > 0)}"
            f"/{len(overlaps)} neighbour pairs share text)"
        )


if __name__ == "__main__":
    main()
