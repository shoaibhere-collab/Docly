# NovaDesk Document AI — RAG Chatbot

A chatbot that answers questions about uploaded documents, with source references.

**Current status:** Steps 1–6 complete — documents are loaded, cut into chunks, turned into
embeddings, saved to a reusable vector store, and a question can now be answered with the most
relevant chunks plus the files they came from. The LLM answer step and the chat UI are still to come.

| Step | What it does | File | Run it with |
|---|---|---|---|
| 1 | Project scaffold and three sample NovaDesk documents | `documents/` | — |
| 2 | Load the documents and keep their metadata | `src/document_loader.py` | `python -m src.document_loader` |
| 3 | Cut each document into overlapping chunks | `src/chunking.py` | `python -m src.chunking` |
| 4 | Turn every chunk into a 384-number embedding | `src/embeddings.py` | `python -m src.embeddings` |
| 5 | Store embeddings in a reusable on-disk index | `src/vector_store.py` | `python -m src.vector_store` |
| 6 | Find the chunks that answer a question | `src/retrieval.py` | `python -m src.retrieval "your question"` |
| 7 | Generate an answer with Google Gemini | `src/llm.py` | `python -m src.llm` |

Every module can be run on its own, and each one prints a short verification report so you can see
that it worked before moving on.

## Requirements

- Python 3.10 or newer (this project was set up with Python 3.15.2)
- About 1.5 GB of disk space (PyTorch and the embedding model are the big parts)

## Setup

```bash
# 1. Create the virtual environment (only once)
python -m venv .venv

# 2. Activate it
# Windows - Git Bash:
source .venv/Scripts/activate
# Windows - Command Prompt:
.venv\Scripts\activate.bat
# Windows - PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies - TWO commands, in this order
pip install --only-binary=:all: --no-deps langchain-core==1.8.4
pip install --only-binary=:all: -r requirements.txt
```

Your prompt shows `(.venv)` when the environment is active. To leave it, run `deactivate`.

Two install notes are worth knowing, and both are explained in the comments inside `requirements.txt`:

- **`--only-binary=:all:`** — this machine has no C compiler, so every package must arrive as a
  ready-made wheel rather than being built from source.
- **The two-step install** — `langchain-core` pulls in `langsmith`, which needs `zstandard`, and no
  Python 3.15 wheel exists for it yet. Step 1 installs `langchain-core` without its dependencies to
  skip that chain; nothing in this project uses `langsmith`.

## The first embeddings run

`python -m src.embeddings` downloads the `all-MiniLM-L6-v2` model (~90 MB) on its first run and
caches it in `%USERPROFILE%\.cache\huggingface` (Windows) or `~/.cache/huggingface` (macOS/Linux).
Later runs start instantly and work offline.

## API key for Gemini (Step 7)

`src/llm.py` needs a Google Gemini API key. Get a free one at
<https://aistudio.google.com/apikey>, then create a file named `.env` in the project folder
(`document-ai-rag/.env`) containing exactly one line:

```
GEMINI_API_KEY=your-key-here
```

That file is already listed in `.gitignore`, so it is never committed. The key is read from the
environment and is never printed - the report shows only its length.

The default model is `gemini-3.5-flash`. It was chosen by measurement, not by version number:
`gemini-3.8-flash` timed out (504) on this account while `3.5-flash` answered in about 1.4 seconds.
To point at a different model without editing code, add a second line:

```
GEMINI_MODEL=gemini-3.5-flash-lite
```

## The vector store

Step 5 writes three files into `data/vectorstore/` (ignored by git, because they are generated):

| File | Contents |
|---|---|
| `vectors.npy` | 85 × 384 numpy array — the embeddings |
| `records.json` | one record per row: chunk id, source, text, metadata |
| `manifest.json` | format version, model name, dimension, chunk count, creation time |

Row `i` of the array belongs to record `i` of the JSON. That is the whole store: no server, no
extra dependency, about 220 KB. Rebuild it any time with `python -m src.vector_store`; it overwrites
rather than appending, so chunks can never be duplicated.

## Folder structure

```
document-ai-rag/
├── documents/                  # Knowledge base the chatbot will read
│   ├── company_profile.md
│   ├── employee_handbook.md
│   └── customer_support_faq.md
├── data/
│   ├── uploads/                # User-uploaded documents (later step)
│   └── vectorstore/            # Saved embeddings index (Step 5)
├── src/
│   ├── __init__.py
│   ├── document_loader.py      # Step 2: files -> Documents
│   ├── chunking.py             # Step 3: Documents -> chunks
│   ├── embeddings.py           # Step 4: chunks -> vectors
│   ├── vector_store.py         # Step 5: vectors -> saved, searchable index
│   ├── retrieval.py            # Step 6: question -> matching chunks + sources
│   └── llm.py                  # Step 7: prompt + context -> Gemini answer
├── requirements.txt
├── .gitignore
└── README.md
```

## The pipeline in one line

Each step hands the next a slightly different shape of the same data:

```
.md files  ->  Documents  ->  85 chunks  ->  85 embeddings (384 numbers each)  ->  vector store
            loader         chunking       embeddings                              Step 5
```

The saved store answers nearest-neighbour lookups today (`VectorStore.search`), and Step 6 wraps
that into a usable question -> cited chunks function. Writing an answer from those chunks is the
next step.

## Using retrieval

```bash
python -m src.retrieval                              # five built-in demo questions
python -m src.retrieval "How much is the Growth plan?"   # your own question
```

Two settings control it, both at the top of `src/retrieval.py`:

- `TOP_K = 4` — how many chunks to hand to the answer step.
- `MIN_SCORE = 0.30` — below this similarity a hit is discarded, so a question the documents
  cannot answer returns nothing instead of a confident guess.

Every result carries its `chunk_id` and `source` file, so any answer built from it can be cited.

## Documents

All three documents describe the same fictional company, NovaDesk, so answers stay consistent
across them (pricing, contact details, hours, and support targets match in every file).
