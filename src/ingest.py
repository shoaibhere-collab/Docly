"""
ingest.py
=========

Step 10 (part 1): turn an uploaded **PDF** or **TXT** file into a document the
existing pipeline already understands.

Where this fits
---------------
Steps 2-9 built and tested a knowledge base made of Markdown files in
`documents/`. That pipeline is finished and is not changed here. The only thing
a web UI needs that the command line never did is a way to accept a file a
person drags in.

So this module does one job: extract plain text from an upload, write it as a
Markdown file next to the existing documents, and rebuild the search index using
the *existing* functions (`load_documents` -> `split_documents` ->
`embed_chunks` -> `VectorStore.save`). No chunking rule, embedding model or
retrieval setting is redefined here - if a number ever needs to change, it still
changes in one place.

Why convert to Markdown instead of keeping the original file?
-------------------------------------------------------------
Because the knowledge base is defined as "the .md files in `documents/`". One
definition means the web app and `python -m src.vector_store` can never disagree
about what is indexed: adding a document in the UI and rebuilding from the
command line produce the same store.

Uploads are written as `<original name>.md`, so `report.pdf` becomes
`report.pdf.md`. The original extension is kept on purpose - a citation can then
still be traced back to the file the person actually uploaded. The short
`display_name()` helper removes the added `.md` only for display.

The seeded documents (company profile, handbook, FAQ) are never modified. This
module only ever *adds* files, and `documents/` stays the single source of
truth.

What can go wrong, and what happens
-----------------------------------
Every rejection is an `UploadError` with a sentence saying what to do:

  * unsupported extension (only .pdf and .txt are accepted);
  * empty file, or larger than `MAX_UPLOAD_BYTES`;
  * a PDF that cannot be parsed, or is password-protected;
  * a file with no real text - a scanned PDF is pictures of words, not words,
    and needs OCR before it can be searched.

Errors are reported per file, so one bad upload never throws away the others.

How to run the check
--------------------
    python -m src.ingest

It works in a temporary folder: builds a tiny PDF and a TXT, ingests both, builds
a real index from them, and searches that index for a word only the new
documents contain. Your own library is never touched.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np

from src.chunking import split_documents
from src.document_loader import DEFAULT_DOCUMENTS_DIR, load_documents
from src.embeddings import MODEL_NAME, embed_chunks, load_embedding_model
from src.retrieval import retrieve
from src.vector_store import STORE_DIR, VectorStore

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# What the UI accepts. Anything else is refused with a readable message rather
# than being silently ignored.
SUPPORTED_EXTENSIONS = {".pdf", ".txt"}

# A local demo app, not a document archive: 15 MB is generous for a PDF of text
# and keeps a mistaken upload from filling the disk or freezing the embedding
# step for minutes.
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

# Below this, "text" is almost always a scanned page or a stray character, and
# indexing it would add noise to retrieval without answering anything.
MIN_TEXT_CHARACTERS = 40

# Characters allowed in a saved filename. Everything else becomes "_", because a
# browser can send any name at all and a path separator in it must never be able
# to write outside `documents/`.
SAFE_FILENAME_CHARACTERS = set(" ._-()[]")


class UploadError(Exception):
    """Raised when an uploaded file cannot be turned into knowledge-base text."""


# ---------------------------------------------------------------------------
# 1. Names and text
# ---------------------------------------------------------------------------
def safe_filename(name: str) -> str:
    """Strip a browser-supplied filename down to something safe to save.

    `Path(name).name` throws away any folder part, which is the important half:
    an upload called "../../.env" must land in `documents/`, not two folders up.
    """
    name = Path(str(name or "")).name.strip()
    cleaned = "".join(
        character if (character.isalnum() or character in SAFE_FILENAME_CHARACTERS) else "_"
        for character in name
    ).strip(" .")

    if not cleaned:
        cleaned = "document"

    # Long names are legal but awkward; keep the extension so the type is still
    # visible in the file list.
    if len(cleaned) > 80:
        stem, dot, suffix = cleaned.rpartition(".")
        cleaned = (stem[:70] + dot + suffix) if dot else cleaned[:80]

    return cleaned


def display_name(source: str) -> str:
    """The name to show a person for a stored document.

    Uploads are stored as `report.pdf.md`; people should see `report.pdf`. The
    seeded documents keep their real name (`employee_handbook.md`).
    """
    lowered = source.lower()
    if lowered.endswith((".pdf.md", ".txt.md")):
        return source[:-3]
    return source


def clean_text(text: str) -> str:
    """Normalise line endings and whitespace without changing the words.

    PDF extraction leaves lines broken mid-sentence and trailing spaces on most
    lines. Collapsing each line keeps the text readable in a chunk preview, and
    the single blank line between paragraphs is what the chunker splits on.
    """
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    cleaned = "\n".join(lines)

    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")

    return cleaned.strip()


def decode_text(data: bytes) -> str:
    """Decode a TXT upload.

    `utf-8-sig` first (Notepad on Windows adds a byte-order mark), then
    `cp1252` for older Windows files, then UTF-8 with replacement characters so
    an odd byte never blocks an otherwise readable document.
    """
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# 2. Extraction
# ---------------------------------------------------------------------------
def extract_pdf_text(data: bytes) -> dict:
    """Return `{"text": ..., "pages": n}` for a PDF uploaded as bytes."""
    try:
        from pypdf import PdfReader
    except ImportError as error:  # pragma: no cover - pypdf is in requirements
        raise UploadError(
            "Reading PDFs needs the 'pypdf' package, which is not installed.\n"
            "Install it with:  python -m pip install pypdf"
        ) from error

    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as error:
        raise UploadError(
            "This file could not be opened as a PDF. It may be damaged, or it "
            f"may not really be a PDF ({type(error).__name__})."
        ) from error

    if getattr(reader, "is_encrypted", False):
        # Some PDFs are "encrypted" with an empty owner password and open fine;
        # anything else needs the password, which we deliberately do not ask for.
        try:
            reader.decrypt("")
        except Exception as error:
            raise UploadError(
                "This PDF is password-protected. Remove the password (or export "
                "a copy without it) and upload that file instead."
            ) from error

    try:
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as error:
        raise UploadError(
            f"Text could not be read from this PDF ({type(error).__name__})."
        ) from error

    return {"text": clean_text("\n\n".join(pages)), "pages": len(pages)}


def extract_text(name: str, data: bytes) -> dict:
    """Validate an upload and return `{"text": ..., "pages": n | None}`."""
    suffix = Path(str(name or "")).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UploadError(
            f"'{suffix or 'unknown'}' files are not supported. Upload one of: {allowed}."
        )

    if not data:
        raise UploadError("This file is empty - there is nothing to read.")

    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadError(
            f"This file is {len(data) / (1024 * 1024):.1f} MB, over the "
            f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit. Split it or upload a "
            "smaller copy."
        )

    if suffix == ".pdf":
        result = extract_pdf_text(data)
    else:
        result = {"text": clean_text(decode_text(data)), "pages": None}

    if len(result["text"]) < MIN_TEXT_CHARACTERS:
        hint = ""
        if suffix == ".pdf":
            hint = (
                " A scanned PDF contains pictures of text, not text itself - run "
                "OCR on it first."
            )
        raise UploadError(f"No readable text was found in this file.{hint}")

    return result


# ---------------------------------------------------------------------------
# 3. Saving
# ---------------------------------------------------------------------------
def document_path(name: str, text: str, documents_dir: Path) -> Path:
    """Choose where to write `name`'s text, without ever overwriting a document.

    Re-uploading the same file returns the same path (one document, not two).
    A different file with the same name gets " (2)", " (3)", ... so an existing
    document is never replaced.
    """
    documents_dir = Path(documents_dir)
    base = f"{safe_filename(name)}.md"
    candidate = documents_dir / base

    if not candidate.exists():
        return candidate

    if candidate.read_text(encoding="utf-8", errors="replace").strip() == text.strip():
        return candidate

    stem = candidate.stem
    number = 2
    while True:
        candidate = documents_dir / f"{stem} ({number}).md"
        if not candidate.exists():
            return candidate
        if candidate.read_text(encoding="utf-8", errors="replace").strip() == text.strip():
            return candidate
        number += 1


def ingest_upload(name: str, data: bytes, documents_dir: Path | str = DEFAULT_DOCUMENTS_DIR) -> dict:
    """Extract one upload and save it into `documents_dir`.

    Returns `{"name", "saved_as", "characters", "pages", "path"}` - enough for the
    UI to report what happened without re-reading the file.
    """
    extracted = extract_text(name, data)

    documents_dir = Path(documents_dir)
    documents_dir.mkdir(parents=True, exist_ok=True)

    target = document_path(name, extracted["text"], documents_dir)
    target.write_text(extracted["text"] + "\n", encoding="utf-8")

    return {
        "name": str(name),
        "saved_as": target.name,
        "characters": len(extracted["text"]),
        "pages": extracted["pages"],
        "path": target,
    }


# ---------------------------------------------------------------------------
# 4. Rebuilding the index
# ---------------------------------------------------------------------------
def rebuild_index(
    model=None,
    documents_dir: Path | str = DEFAULT_DOCUMENTS_DIR,
    store_dir: Path | str = STORE_DIR,
) -> VectorStore:
    """Chunk, embed and save everything in `documents_dir`.

    This is the same four steps as `vector_store.build_vector_store()`, with the
    folder as a parameter so the check below can build a throwaway index in a
    temporary folder. The chunk sizes, embedding model and normalisation all come
    from the existing modules.
    """
    documents = load_documents(documents_dir)
    chunks = split_documents(documents)
    records = embed_chunks(chunks, model=model)

    if not records:
        store = VectorStore(np.empty((0, 0), dtype="float32"), [])
    else:
        vectors = np.array([record["embedding"] for record in records], dtype="float32")
        stored_records = [
            {key: value for key, value in record.items() if key != "embedding"}
            for record in records
        ]
        model_name = getattr(model, "model_name_or_path", None) or MODEL_NAME
        store = VectorStore(vectors, stored_records, model_name=str(model_name))

    store.save(store_dir)
    return store


def ingest_uploads(
    files,
    model=None,
    documents_dir: Path | str = DEFAULT_DOCUMENTS_DIR,
    store_dir: Path | str = STORE_DIR,
) -> dict:
    """Ingest `(name, bytes)` pairs, then rebuild the index once.

    Returns:

        {
          "saved":  [{"name", "saved_as", "characters", "pages", "path"}, ...],
          "errors": [{"name", "message"}, ...],
          "store":  the rebuilt VectorStore, or None when nothing was saved,
        }

    The index is rebuilt once at the end, not per file: embedding is the slow
    part and it has to see every new document anyway.
    """
    saved: list[dict] = []
    errors: list[dict] = []

    for name, data in files:
        try:
            saved.append(ingest_upload(name, data, documents_dir))
        except UploadError as error:
            errors.append({"name": str(name), "message": str(error)})
        except OSError as error:
            # Disk full, permission denied, file locked by another program.
            errors.append(
                {"name": str(name), "message": f"The file could not be saved: {error}"}
            )

    store = rebuild_index(model, documents_dir, store_dir) if saved else None
    return {"saved": saved, "errors": errors, "store": store}


def document_summary(store: VectorStore) -> list[dict]:
    """Count the chunks behind each document, for the sidebar list.

    Derived from the store rather than a separate list, so the sidebar can never
    show a document that retrieval does not actually know about.
    """
    counts: dict[str, int] = {}
    for record in store.records:
        source = record.get("source") or "unknown"
        counts[source] = counts.get(source, 0) + 1

    return [
        {"source": source, "name": display_name(source), "chunks": chunks}
        for source, chunks in sorted(counts.items())
    ]


# ---------------------------------------------------------------------------
# 5. The check
# ---------------------------------------------------------------------------
def make_test_pdf(lines: list[str]) -> bytes:
    """Build a tiny one-page PDF containing `lines`, for the check only.

    Hand-written rather than pulled from a library: the project must not gain a
    PDF *writer* dependency just to test a PDF *reader*.
    """
    def escape(text: str) -> str:
        return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")

    commands = ["BT", "/F1 12 Tf", "72 720 Td", "16 TL"]
    for number, line in enumerate(lines):
        if number:
            commands.append("0 -16 Td")
        commands.append(f"({escape(line)}) Tj")
    commands.append("ET")
    content = "\n".join(commands)

    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        "/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
    ]

    pdf = "%PDF-1.4\n"
    offsets: list[int] = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{obj}\nendobj\n"

    xref_offset = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    for offset in offsets:
        pdf += f"{offset:010d} 00000 n \n"
    pdf += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    )

    return pdf.encode("latin-1")


def main() -> None:
    """Prove the upload path works, in a temporary folder."""
    print("Docly ingestion check")
    print(f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}, "
          f"up to {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    print("Working in a temporary folder - your library is not touched.\n")

    pdf_bytes = make_test_pdf(
        [
            "Zorblax Operations Manual",
            "Retention window for zorblax audit logs is ninety days.",
            "The zorblax archive is reviewed every quarter.",
        ]
    )
    txt_bytes = (
        "Field Notes - Zorblax\n\n"
        "The zorblax onboarding checklist lives in the shared drive, and the "
        "zorblax escalation line is answered by the duty engineer.\n"
    ).encode("utf-8")

    failures = 0

    with tempfile.TemporaryDirectory() as temporary:
        documents_dir = Path(temporary) / "documents"
        store_dir = Path(temporary) / "vectorstore"

        report = ingest_uploads(
            [
                ("manual.pdf", pdf_bytes),
                ("notes.txt", txt_bytes),
                ("slides.docx", b"not a supported file"),
                ("scan.pdf", make_test_pdf([])),
            ],
            model=None,  # embedding model is loaded once, below
            documents_dir=documents_dir,
            store_dir=store_dir,
        )

        model = load_embedding_model()
        # The first call built records with a model it loaded itself; rebuild once
        # with this one so the check measures the same model the app uses.
        store = rebuild_index(model, documents_dir, store_dir)

        written = sorted(path.name for path in documents_dir.glob("*.md"))
        blocked = {error["name"] for error in report["errors"]}
        results = retrieve("What is the retention window for zorblax audit logs?", model, store)
        top = results[0] if results else {}

        checks = [
            ("two uploads saved as Markdown", len(report["saved"]) == 2),
            ("files written next to the documents", written == ["manual.pdf.md", "notes.txt.md"]),
            ("unsupported file refused", "slides.docx" in blocked),
            ("PDF without text refused", "scan.pdf" in blocked),
            ("index rebuilt from the new documents", len(store) > 0),
            ("both documents are in the index", {row["name"] for row in document_summary(store)} == {
                "manual.pdf", "notes.txt"
            }),
            ("new text is retrievable", bool(results)),
            ("top hit is the uploaded PDF", top.get("source") == "manual.pdf.md"),
            ("store was saved to disk", (store_dir / "manifest.json").exists()),
            ("display names hide the added .md", display_name("manual.pdf.md") == "manual.pdf"),
        ]

        print("Uploads:")
        for saved in report["saved"]:
            pages = f", {saved['pages']} page(s)" if saved["pages"] else ""
            print(f"  saved {saved['name']} -> {saved['saved_as']} "
                  f"({saved['characters']:,} characters{pages})")
        for error in report["errors"]:
            print(f"  refused {error['name']}: {error['message']}")

        print(f"\nIndex: {len(store)} chunks from {len(document_summary(store))} documents")
        if top:
            print(f"Query: 'retention window for zorblax audit logs'")
            print(f"  top hit: {top['source']} (score {top['score']:.3f})")

        print("\nVerification:")
        for label, passed in checks:
            print(f"  {'PASS' if passed else 'FAIL'}  {label}")
            if not passed:
                failures += 1

    if failures:
        print(f"\n{failures} check(s) failed.")
        raise SystemExit(1)

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
