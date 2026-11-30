"""
document_loader.py
==================

Step 2 of the Document AI (RAG) project: read the Markdown knowledge-base files
and turn them into LangChain `Document` objects.

Why this file exists
--------------------
A RAG ("Retrieval-Augmented Generation") chatbot works in stages:

    load documents -> split into chunks -> embed chunks -> store in a vector db
                  -> retrieve relevant chunks -> send them to an LLM

This file does only the **first** stage. Nothing is chunked, embedded, or sent
to any AI service here — that happens in later steps.

What is a LangChain `Document`?
-------------------------------
It is a simple object with exactly two parts:

    Document(page_content="the text ...", metadata={"source": "company_profile.md"})

`page_content` is the text itself. `metadata` is a small dictionary of extra
facts about the text. We store the filename there so that, once the chatbot
answers a question, it can say *which file* the answer came from (the "source
reference" the project needs).

How to run it
-------------
From the project root, with the virtual environment activated:

    python -m src.document_loader
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Folder locations
# ---------------------------------------------------------------------------
# `__file__` is the path of this file: .../document-ai-rag/src/document_loader.py
# `.parent` once gives .../document-ai-rag/src, and twice gives the project
# root. Building paths this way means the loader works no matter which folder
# you run the command from (and on Windows, macOS, or Linux).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCUMENTS_DIR = PROJECT_ROOT / "documents"

# A preview is only the first few characters of a document, for the terminal.
PREVIEW_LENGTH = 160


class DocumentLoadingError(Exception):
    """Raised when the knowledge base cannot be loaded at all.

    A custom exception makes the failure easy to recognise and explain, instead
    of surfacing a raw traceback that means nothing to a beginner.
    """


def find_markdown_files(documents_dir: Path) -> list[Path]:
    """Return every `.md` file in `documents_dir`, sorted by filename.

    Steps:
      1. Make sure the folder exists and really is a folder.
      2. List everything inside it, keeping only files ending in `.md`.
      3. Sort the result so the output order is the same on every run.
    """
    documents_dir = Path(documents_dir)

    if not documents_dir.exists():
        raise DocumentLoadingError(
            f"The documents folder was not found: {documents_dir}\n"
            "Create the folder and add your .md files, or pass a different "
            "path to load_documents(documents_dir=...)."
        )

    if not documents_dir.is_dir():
        raise DocumentLoadingError(
            f"Expected a folder but found a file: {documents_dir}"
        )

    # `.glob("*.md")` finds files in this folder that end in .md.
    # `if file.is_file()` skips sub-folders that happen to end in ".md".
    markdown_files = [file for file in documents_dir.glob("*.md") if file.is_file()]

    return sorted(markdown_files)


def portable_path(file_path: Path) -> str:
    """The path to `file_path` relative to the project folder, as text.

    An absolute path carries the user name and folder layout of the machine that
    built the index. Those paths are stored next to the chunks and the store is
    committed, so an absolute path would publish them with the repository: the
    first version of this index did exactly that. A file inside the project is
    recorded as `documents/report.md`; anything outside the project, which cannot
    be expressed relatively, falls back to its file name.
    """
    try:
        return file_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return file_path.name


def load_document(file_path: Path) -> Document:
    """Read one Markdown file and return it as a single LangChain `Document`.

    The whole file is kept as one piece of text — splitting into chunks is a
    later step, so it is deliberately not done here.
    """
    file_path = Path(file_path)

    # `read_text` reads the whole file into a Python string. We ask for UTF-8
    # explicitly so characters like "—" or "€" are read correctly on Windows.
    content = file_path.read_text(encoding="utf-8")

    # Normalise line endings: Windows files may use "\r\n". Converting to "\n"
    # keeps character counts identical across operating systems.
    content = content.replace("\r\n", "\n")

    metadata = {
        "source": file_path.name,           # e.g. "company_profile.md" (source reference)
        "file_path": portable_path(file_path),  # relative, never the absolute path
        "file_type": "markdown",
        "character_count": len(content),
        "word_count": len(content.split()),
    }

    return Document(page_content=content, metadata=metadata)


def load_documents(documents_dir: Path | str = DEFAULT_DOCUMENTS_DIR) -> list[Document]:
    """Load every Markdown file in `documents_dir` and return a list of Documents.

    Errors are handled per file so one bad file never stops the whole load:

      * empty or whitespace-only file -> skipped, with a warning
      * file that cannot be read     -> skipped, with a warning
      * missing folder               -> DocumentLoadingError (nothing to load)
    """
    documents_dir = Path(documents_dir)
    files = find_markdown_files(documents_dir)

    if not files:
        print(f"Warning: no .md files found in {documents_dir}")
        return []

    documents: list[Document] = []

    for file_path in files:
        try:
            document = load_document(file_path)
        except (OSError, UnicodeDecodeError) as error:
            # OSError covers "permission denied", "file is open elsewhere",
            # and similar disk problems. UnicodeDecodeError means the file is
            # not valid UTF-8 text.
            print(f"Warning: could not read {file_path.name} ({error}) - skipped")
            continue

        if not document.page_content.strip():
            print(f"Warning: {file_path.name} is empty - skipped")
            continue

        documents.append(document)

    return documents


def preview(text: str, length: int = PREVIEW_LENGTH) -> str:
    """Return a short single-line preview of a document's text."""
    # Newlines would break the terminal layout, so every whitespace run
    # becomes one space via `" ".join(text.split())`.
    flat_text = " ".join(text.split())

    if len(flat_text) <= length:
        return flat_text

    return flat_text[:length].rstrip() + "..."


def main() -> None:
    """Load the knowledge base and print a short report (used for testing)."""
    print(f"Documents folder: {DEFAULT_DOCUMENTS_DIR}")

    try:
        documents = load_documents()
    except DocumentLoadingError as error:
        print(f"Error: {error}")
        return

    print(f"Discovered {len(documents)} document(s)\n")

    for number, document in enumerate(documents, start=1):
        metadata = document.metadata
        print(f"[{number}] {metadata['source']}")
        print(f"    Words:      {metadata['word_count']}")
        print(f"    Characters: {metadata['character_count']}")
        print(f"    Preview:    {preview(document.page_content)}")
        print()


if __name__ == "__main__":
    main()
