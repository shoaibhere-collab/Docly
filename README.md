# Docly — Document AI RAG Chatbot

![Python](https://img.shields.io/badge/python-3.15-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/streamlit-1.58-FF4B4B?logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=google&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-2E7D32)
![Evaluations](https://img.shields.io/badge/graded%20evaluations-11%2F11-1E4B8F)

**Ask your own documents questions in plain language and get answers written only from their contents —
with the exact passages that support every claim.**

Docly is a retrieval-augmented generation (RAG) application: a Streamlit interface over a local
vector search pipeline and Google Gemini. Upload a PDF or TXT file, ask a question, and the answer
comes back with `[n]` citations that point back at the chunks that were actually retrieved. If the
documents do not contain the answer, Docly says so instead of inventing one, and it does not spend an
API call to do it.

> [!IMPORTANT]
> **Live demo:** `https://<your-deployment-url>` — **placeholder, not deployed yet.** The Deployment
> section below contains the steps to publish it and replace this line.

![Docly welcome screen](docs/screenshots/01-welcome.png)

<p align="center"><sub>The welcome screen with the document library and upload panel in the sidebar.</sub></p>

---

## Table of contents

- [Overview](#overview)
- [Screenshots](#screenshots)
- [Features](#features)
- [Tech stack](#tech-stack)
- [How the RAG pipeline works](#how-the-rag-pipeline-works)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Usage](#usage)
- [Evaluation](#evaluation)
- [Multilingual questions](#multilingual-questions)
- [Deployment](#deployment)
- [Roadmap](#roadmap)
- [License](#license)

---

## Overview

Most "chat with your documents" demos ask a model to answer and hope. Docly is built the other way
around: retrieval is measured, grounded answers are enforced, and the failure modes are documented.

| Guarantee | How it is enforced |
|---|---|
| Answers come only from your documents | The prompt receives numbered passages and nothing else; the model is told to refuse when they do not contain the answer |
| Every claim is traceable | The model must cite `[n]`; citations are parsed and checked against the passages that were actually sent |
| No confident guesses | A chunk scoring below `MIN_SCORE = 0.30` is discarded, and if nothing survives, the model is never called |
| Quality is measured, not assumed | An evaluation harness grades retrieval, answers, citations and refusals on a fixed 11-question set |

The knowledge base in this repository is three fictional NovaDesk documents (company profile,
employee handbook, support FAQ) — 85 chunks in total — so the app works the moment you clone it, and
you can replace or extend them by uploading your own files.

## Screenshots

| Answer with citations | Retrieved passages |
|---|---|
| ![Chat answer](docs/screenshots/02-chat-answer.png) | ![Retrieved passages](docs/screenshots/03-retrieved-passages.png) |
| Answer written from the numbered passages, with the source document per citation group | Every retrieved chunk with its score, source file and whether the answer cited it |

| Mobile layout |
|---|
| ![Mobile layout](docs/screenshots/04-mobile.png) |
| The sidebar collapses on small screens; the reading column and input adapt without horizontal scrolling |

All four images are captures of this application running locally — no mockups.

## Features

**Retrieval**
- Semantic search over document chunks using `all-MiniLM-L6-v2` (384-dimension embeddings, cosine similarity).
- **Hybrid scoring:** a keyword score over the question's *rare* words (capped at `KEYWORD_BONUS = 0.20`) is added to the embedding score, so an exact word can rescue a chunk the embeddings underrated but can never outrank a clearly on-topic one.
- `TOP_K = 6` passages handed to the model — chosen by measurement, not habit (see [Evaluation](#evaluation)).

**Answers**
- Grounded generation through Google Gemini with a citation contract (`[n]` per passage).
- **Streaming** responses: tokens appear as they are written instead of after the last one.
- **Refusal path:** when nothing clears the threshold, Docly returns an honest "not in the documents" answer and makes no API call.

**Interface**
- Streamlit chat UI with a reading-first, paper-and-ink design (no gradients, no card kits), responsive down to phone width.
- Per-answer **Sources** block: one row per document, with the citation numbers it supplied.
- Expander with the exact retrieved chunk text, its source file, its score, and whether it was cited.
- **Document upload:** PDF or TXT, up to 15 MB each. PDFs are text-extracted with `pypdf`; scanned PDFs (pictures of words) are rejected with a clear message instead of being indexed as noise.
- **Conversation memory:** follow-ups like "and the Growth plan?" or "how much is it?" are searched together with the question they refer to; a new topic is searched exactly as typed.
- Readable error states for a missing API key, a rate limit, or a network failure — never a traceback.
- Missing index state that tells the user what to run instead of crashing.

**Multilingual**
- Answers are written in the language of the question (English, Urdu script, Roman Urdu, Spanish, and others).
- Non-English questions are translated **for the search only** — the embedding model is English-only — while the question itself is never rewritten.
- Refusals are localized too, and still cost no API call in English.

**Engineering**
- Every module runs standalone with its own self-check (`python -m src.<module>`).
- Deterministic grading harness; retrieval-only mode needs no API key and is fully repeatable.
- Pinned dependency set and a documented install procedure that reproduces the tested environment.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Interface | **Streamlit 1.58** | Chat input, uploader and session state without a frontend build step; a single Python entry point |
| Language | **Python 3.15** | Same runtime the project was developed and measured on |
| Embeddings | **sentence-transformers** (`all-MiniLM-L6-v2`) | Runs locally on CPU, no embedding API keys or per-query cost, 384 dimensions |
| Vector search | **NumPy** index stored on disk (`vectors.npy` + `records.json`) | 85 chunks need no vector database: 226 KB, zero infrastructure, exact cosine search |
| LLM | **Google Gemini** via `google-genai` | Free tier sufficient for a demo; streaming and strict grounded prompts |
| Chunking | **langchain-text-splitters** | Overlapping chunk windows with metadata preserved |
| PDF text | **pypdf** | Pure-Python extraction with readable failure messages |
| Tests | Built-in `--check` runners | Each module verifies itself without pytest infrastructure |

## How the RAG pipeline works

```
                         ┌──────────────────────────────────────────────┐
  documents/*.md  ──►    │ 1. load → 2. chunk → 3. embed → 4. index       │
  uploaded PDF/TXT ──►   │    (85 chunks, 384-d, saved to data/)         │
                         └──────────────────────────────────────────────┘
                                          │
  question ──► language detect ──► [translate for search only]
                                          │
                                          ▼
                         ┌──────────────────────────────────────────────┐
                         │ 5. hybrid retrieval                          │
                         │    cosine score + keyword bonus (≤ 0.20)     │
                         │    keep chunks ≥ 0.30, take best 6           │
                         └──────────────────────────────────────────────┘
                                          │
                     nothing above threshold ┤ answer found
                                          │            │
                          ┌───────────────▼──┐   ┌─────▼──────────────────┐
                          │ refusal, no API  │   │ 6. numbered passages   │
                          │ call             │   │ 7. Gemini writes answer│
                          └──────────────────┘   │    citing [n]          │
                                                 └─────┬──────────────────┘
                                                       ▼
                                        answer + sources + retrieved passages
```

**Stage by stage**

1. **Load** — the `.md` files in `documents/` become documents with metadata (source file, chunk id).
2. **Chunk** — overlapping windows, small enough to stay semantically tight and large enough to hold a fact.
3. **Embed** — every chunk becomes a 384-number vector with `all-MiniLM-L6-v2`.
4. **Index** — vectors and records are saved side by side; row *i* of the array belongs to record *i*.
5. **Retrieve** — the question is embedded, scored against every chunk, and the best six above the threshold are kept. A keyword score over rare question words is added to the cosine before ranking.
6. **Ground** — those chunks are sent as numbered passages with an instruction to answer only from them and cite the numbers used.
7. **Answer** — the reply is streamed, its citations are parsed, and each cited number is checked against the passages that were really sent. Unknown citation numbers are reported as warnings.

## Project structure

```
document-ai-rag/
├── src/
│   ├── ui.py                 # Docly: Streamlit interface, streaming, citations, uploads
│   ├── ingest.py             # PDF/TXT -> Markdown -> rebuilt index
│   ├── rag.py                # prepare/finish answer, prompt, citation parsing, follow-ups
│   ├── llm.py                # Gemini client, streaming, language detection, retries
│   ├── retrieval.py          # hybrid scoring, TOP_K / MIN_SCORE / KEYWORD_BONUS
│   ├── vector_store.py       # save/load/search the on-disk index
│   ├── embeddings.py         # all-MiniLM-L6-v2, normalised vectors
│   ├── chunking.py           # documents -> overlapping chunks
│   ├── document_loader.py    # .md files -> documents with metadata
│   └── evaluate.py           # graded evaluation harness
├── documents/                # knowledge base (3 seeded NovaDesk documents)
├── data/vectorstore/         # committed 85-chunk index (vectors.npy, records.json, manifest.json)
├── data/uploads/             # upload staging (ignored by git)
├── eval/
│   ├── questions.json        # 11 questions with required facts and acceptable sources
│   └── results/              # saved runs, so scores stay comparable over time
├── docs/screenshots/         # real captures used in this README
├── assets/docly-logo.png     # logo used by the interface
├── .streamlit/config.toml    # theme tokens and server settings
├── .env.example              # environment template (no secrets)
├── requirements.txt          # pinned dependency set
├── Dockerfile                # container image for deployment
└── README.md
```

## Getting started

**Requirements:** Python 3.15 (3.10+ is likely fine but was not tested), ~1.5 GB of disk space, and a
free Gemini API key from <https://aistudio.google.com/apikey>.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows Git Bash: source .venv/Scripts/activate
                                   # Windows PowerShell: .venv\Scripts\Activate.ps1

# 2. Install dependencies — TWO commands, in this order
pip install --only-binary=:all: --no-deps langchain-core==1.8.4
pip install --only-binary=:all: --no-deps -r requirements.txt

# 3. Configure the API key
cp .env.example .env               # then edit .env and paste your key

# 4. Run Docly
python -m streamlit run src/ui.py
```

Open <http://127.0.0.1:8501>.

**Why the install is two commands, both with `--no-deps`:** `langchain-core` declares `langsmith`,
which declares `zstandard`, and no Python 3.15 wheel for `zstandard` exists. A normal install tries to
build it and fails. Installing `langchain-core` alone without dependencies does not help, because pip
re-resolves it when it reads the requirement file and ends in `ResolutionImpossible` against the pinned
`uuid-utils==1.2.0` (this was verified on a fresh clone). Every package the project needs is pinned in
`requirements.txt`, so installing the file without dependency resolution reproduces the tested
environment exactly. Afterwards `pip check` reports `langsmith`, `langchain-protocol` and `httpx` as
missing; nothing in this project imports them.

**The index is already committed**, so step 4 works immediately. Rebuild it whenever you change the
documents:

```bash
python -m src.vector_store      # re-embed documents/ -> data/vectorstore/
```

The first embedding run downloads the ~90 MB model and caches it in `~/.cache/huggingface` (or
`%USERPROFILE%\.cache\huggingface` on Windows). Later runs start instantly and work offline.

**Windows note:** `torch` needs `VCRUNTIME140_1.dll`. If `import torch` fails with `[WinError 126]`,
either install the Microsoft Visual C++ 2015-2022 Redistributable, or create
`.venv\Lib\site-packages\zz_vc_runtime.pth` containing:

```
import os, sys; os.path.isdir(os.path.join(sys.prefix, "Scripts")) and os.add_dll_directory(os.path.join(sys.prefix, "Scripts"))
```

## Configuration

Copy `.env.example` to `.env` and set the values you need. `.env` is git-ignored; no key is ever
committed, printed, or sent to the browser.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | **yes** | — | Google Gemini API key used to write answers |
| `GEMINI_MODEL` | no | `gemini-3.5-flash` | Model name; the interface is usually run with `gemini-3.5-flash-lite` for lower latency |
| `HF_HUB_OFFLINE` | no | unset | `1` stops sentence-transformers from checking for model updates, for offline runs |

Tuning constants live at the top of their modules rather than in the environment:

| Constant | File | Value | Meaning |
|---|---|---|---|
| `TOP_K` | `src/retrieval.py` | `6` | passages handed to the model |
| `MIN_SCORE` | `src/retrieval.py` | `0.30` | below this a chunk is discarded |
| `KEYWORD_BONUS` | `src/retrieval.py` | `0.20` | maximum keyword contribution to the score |
| `MAX_UPLOAD_BYTES` | `src/ingest.py` | `15 MB` | per-file upload limit (mirrored in `.streamlit/config.toml`) |
| `MAX_OUTPUT_TOKENS` | `src/llm.py` | see file | output cap for a single answer |

Theme tokens (colours, radii, the reading-column width) live in `src/ui.py` and `.streamlit/config.toml`.

## Usage

**In the interface**

1. Ask a question in the box at the bottom, or click one of the three suggestions.
2. Read the answer; the **Sources** block lists the documents and the citation numbers they supplied.
3. Open **Show all N retrieved passages** to inspect the exact chunks, their scores and which ones were cited.
4. Add a PDF or TXT in the sidebar to extend the library — the index rebuilds once per upload batch.
5. **New chat** clears the conversation but keeps the library.

**From the command line**

```bash
python -m src.rag "How much is the Growth plan?"   # grounded answer with citations
python -m src.retrieval "How much is the Growth plan?"   # chunks + scores, no model call
python -m src.evaluate --retrieval-only            # graded retrieval, no API key needed
python -m src.evaluate                             # graded end-to-end run
python -m src.ui --check                           # 20 UI checks through Streamlit's test runner
python -m src.rag --languages                      # multilingual answers, same fact in four languages
python -m src.ingest                               # upload path, in a temporary folder
```

## Evaluation

`eval/questions.json` holds 11 hand-checked questions: single-document facts, cross-document questions
that need two files, and four questions whose answers are deliberately **not** in the knowledge base.
Grading is deterministic word/number matching, not a second model, so scores are comparable between
runs.

**Latest full run** (`gemini-3.5-flash-lite`, `TOP_K = 6`, `MIN_SCORE = 0.30`, `KEYWORD_BONUS = 0.20`):

| Metric | Result |
|---|---|
| Questions passed | **11 / 11** |
| Retrieval found the document | 11 / 11 |
| Answer matched the required facts | 11 / 11 |
| Citations valid, none invented | 11 / 11 |
| Cited the source that holds the fact | 11 / 11 |
| Unanswerable questions refused | 4 / 4 |
| Failed API calls | 0 |

Retrieval-only mode also passes 11/11. Saved runs are in `eval/results/`.

**What the numbers changed in the code** — two constants were set by measurement rather than intuition:

- `TOP_K` went from 4 to 6: at four chunks the model was handed near-misses for the P1 response-time table and the People-team email (both at rank 6) and honestly answered "I don't know".
- `KEYWORD_BONUS` was added after the same email question still failed at `TOP_K = 6`: its chunk scored 0.297 on cosine alone, below the threshold, behind three chunks with no address in them. The capped keyword score lifted it to rank 3.

**Known weaknesses** (documented rather than hidden): keyword matching helps only when the question
shares words with the text; the keyword weight is tuned on 11 questions and is evidence, not a
universal constant; answers are not bit-for-bit reproducible at `temperature = 0.2`; the free Gemini
tier allows 15 requests per minute, so the harness waits between questions.

## Multilingual questions

`detect_language()` labels a question ("Urdu (Arabic script)", "Roman Urdu (Latin letters)", …). Because
the embedding model is English-only, a non-English question is translated **for the search** only — the
question itself is never rewritten, and the answer is written in the language it was asked in. Refusals
are localized too, and still make no API call. Run the four-language check with
`python -m src.rag --languages` (English, Urdu script, Roman Urdu, Hindi — each asking for the same fact);
`python -m src.ui --check` also covers follow-up detection and citation handling.

## Deployment

The dependency set is pinned to Python 3.15 wheels, so the deployable unit is the **Dockerfile** in this
repository. That rules out hosts that only run `pip install -r requirements.txt` on their own Python
(many Streamlit platforms included) — they hit the `zstandard` / `uuid-utils` wall described above.

### Recommended: Render (Docker web service, free tier)

1. Push this repository to GitHub (see the checklist below).
2. In Render: **New → Web Service → Build and deploy from a Git repository**.
3. Select the repo. Render detects the `Dockerfile` automatically.
4. Add the environment variable **`GEMINI_API_KEY`** (Environment → Add Environment Variable). Do not
   commit it; do not paste it into the repository.
5. Deploy. The service listens on `$PORT` (Render injects it) and exposes the Streamlit app on a
   public `https://<name>.onrender.com` URL.
6. Paste that URL into the **Live demo** line at the top of this README.

Equivalent hosts that build a Dockerfile work the same way: Railway, Fly.io, or Hugging Face Spaces
(Docker SDK). Whichever you pick, the only required secret is `GEMINI_API_KEY`.

**Local container check** (Docker is not installed on the machine this was prepared on, so the image
was not built here):

```bash
docker build -t docly .
docker run --rm -p 8501:8501 -e GEMINI_API_KEY="your-key" docly
# open http://127.0.0.1:8501
```

**Free-tier caveats to expect:** the first request after idle time is slow (container start plus the
~90 MB embedding-model download, cached afterwards); the app is a single process with in-memory session
state, so there is no shared chat history between visitors; uploads live in the container filesystem
and disappear when it restarts.

**Security checklist before publishing**

- `.env` is git-ignored; only `.env.example` (placeholders) is committed.
- No key, token or credential appears anywhere in the tracked files.
- `.streamlit/secrets.toml` is git-ignored.
- Uploaded documents are user data: they are written to `documents/` on the server and are git-ignored
  for the `.pdf.md` / `.txt.md` conversions.

## Roadmap

- [ ] Deploy the public demo and replace the placeholder link
- [ ] Replace the NumPy index with a vector database to support large corpora without re-embedding
- [ ] Delete documents from the interface (today: remove the `.md` file and rebuild)
- [ ] Re-embed only new chunks on upload instead of the whole corpus
- [ ] Conversation history persisted per session instead of held in memory
- [ ] Expand the evaluation set beyond 11 questions and add a CI job that runs `--retrieval-only`

## License

Released under the **MIT License**. See [LICENSE](LICENSE) for the full text — replace the copyright
holder with your own name before publishing.

The three NovaDesk documents and the company they describe are fictional and were written for this
project.
