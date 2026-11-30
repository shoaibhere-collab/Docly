# NovaDesk Document AI — RAG Chatbot

A chatbot that answers questions about uploaded documents, with source references.

**Current status:** Steps 1–9 complete — the pipeline runs end to end and is now measured. A question
is embedded, matched against the vector store with both meaning and keywords, the best chunks are
sent to Gemini as numbered context, and the answer comes back with citations. Step 9 grades the
whole pipeline on a fixed 11-question set and scores it **11/11**: every question found the right
document, every answer was correct and correctly cited, and all four unanswerable questions were
refused. Only the chat UI is left.

| Step | What it does | File | Run it with |
|---|---|---|---|
| 1 | Project scaffold and three sample NovaDesk documents | `documents/` | — |
| 2 | Load the documents and keep their metadata | `src/document_loader.py` | `python -m src.document_loader` |
| 3 | Cut each document into overlapping chunks | `src/chunking.py` | `python -m src.chunking` |
| 4 | Turn every chunk into a 384-number embedding | `src/embeddings.py` | `python -m src.embeddings` |
| 5 | Store embeddings in a reusable on-disk index | `src/vector_store.py` | `python -m src.vector_store` |
| 6 | Find the chunks that answer a question | `src/retrieval.py` | `python -m src.retrieval "your question"` |
| 7 | Generate an answer with Google Gemini | `src/llm.py` | `python -m src.llm` |
| 8 | Ground the answer in retrieved chunks, with citations | `src/rag.py` | `python -m src.rag "your question"` |
| 9 | Measure retrieval, answers, citations and refusals on a fixed question set | `src/evaluate.py` + `eval/` | `python -m src.evaluate` |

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
pip install --only-binary=:all: --no-deps -r requirements.txt
```

Your prompt shows `(.venv)` when the environment is active. To leave it, run `deactivate`.

Two install notes are worth knowing, and both are explained in the comments inside `requirements.txt`:

- **`--only-binary=:all:`** — this machine has no C compiler, so every package must arrive as a
  ready-made wheel rather than being built from source.
- **The two-step install, `--no-deps` on both** — `langchain-core` pulls in `langsmith`, which needs
  `zstandard`, and no Python 3.15 wheel exists for it yet. Step 1 alone does not avoid it: pip
  re-resolves `langchain-core` when it reads the file, backtracks through older versions whose
  `uuid-utils<1.0` clashes with the pinned 1.2.0, and stops with `ResolutionImpossible` (checked on a
  fresh clone). Every package the project needs is pinned in `requirements.txt`, so installing the
  file without dependency resolution gives the environment this was tested against; nothing in this
  project imports `langsmith`, `langchain-protocol` or `httpx`, which are the only things `pip check`
  then reports as missing.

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
│   ├── llm.py                  # Step 7: prompt + context -> Gemini answer
│   ├── rag.py                  # Step 8: question -> grounded answer + citations
│   └── evaluate.py             # Step 9: run a fixed question set and grade the results
├── eval/
│   ├── questions.json          # the graded questions, facts and acceptable sources
│   └── results/                # saved runs (JSON), so scores can be compared over time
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

The saved store answers nearest-neighbour lookups (`VectorStore.search`), Step 6 wraps that into a
question -> cited chunks function, and Step 8 sends those chunks to Gemini as numbered context and
returns an answer whose `[n]` citations point back at them.

## Using retrieval

```bash
python -m src.retrieval                              # five built-in demo questions
python -m src.retrieval "How much is the Growth plan?"   # your own question
```

Three settings control it, all at the top of `src/retrieval.py`:

- `TOP_K = 6` — how many chunks to hand to the answer step. Step 9 measured that the usual 4 was
  too narrow for this knowledge base: two real answers sat at rank 5 and 6 and were cut, so the
  model was handed near-misses. Six is the smallest window that keeps every measured answer, and
  raising it to 8 changed nothing.
- `MIN_SCORE = 0.30` — below this score a hit is discarded, so a question the documents cannot
  answer returns nothing instead of a confident guess. Step 9 found one genuine answer scoring
  0.297 (the People-team email). Lowering the line to 0.25 would have rescued it, but no measurement
  shows that 0.25 still rejects off-topic questions - so the line stayed and the keyword bonus below
  fixes the case instead.
- `KEYWORD_BONUS = 0.20` — every chunk is scored twice. The embedding score says how close the
  meaning is; a **keyword score** says how much of the question's *rare* wording the chunk contains
  (common words are weighted almost to zero). Up to 0.20 of that keyword score is added to the
  cosine, so exact words can rescue a chunk the embeddings underrated, but can never lift a chunk
  above one that is clearly on topic. A chunk that shares no words gains nothing, which is why the
  chocolate-cake question still retrieves nothing at all.

Every result carries its `chunk_id` and `source` file, so any answer built from it can be cited.

## Asking a question (Step 8)

```bash
python -m src.rag                               # five built-in demo questions
python -m src.rag "How much is the Growth plan?"   # your own question
```

This is the whole pipeline in one command:

```
question -> embed -> retrieve top 6 chunks -> numbered context -> Gemini -> answer with [n] citations
```

Three rules make the answer trustworthy:

- The prompt lets the model use **only** the numbered context, and tells it to say it does not know
  when the answer is not there.
- Every chunk is labelled `[1]`...`[6]`, and the model must cite the number it used. The report
  prints which passages were sent and which ones were cited.
- If no chunk reaches `MIN_SCORE`, the model is **not called at all**: you get an honest "I don't
  know" and no API request is spent.

A citation number that was never in the sent context is reported as a warning - that is the one kind
of hallucination this script can catch by itself. Whether a sentence is genuinely supported by the
passage it cites still needs human eyes.

When the answer is genuinely not in the documents, the bot says so instead of guessing. The demo
question "How quickly does support reply to an urgent ticket?" once looked like a "the documents
don't say" case - that was wrong. The FAQ's response-time table (section 13) does state the minute
targets; the real problem was that the table's chunk was ranked sixth and a top-4 window cut it.
Step 9 caught this: with `TOP_K = 6` the table's chunk reaches the model, and the precisely worded
evaluation question ("How quickly must support give a first response to a P1 Critical ticket on the
Enterprise plan?") is answered with **30 minutes**, citing that table. An earlier version of this
README claimed the FAQ never gave those numbers; it does, and that claim has been removed.

## Evaluating the pipeline (Step 9)

Steps 1-8 prove that each part *works*. Step 9 asks a different question: **is it right?** A separate
script sends a fixed set of questions through the same pipeline and grades every result against
facts read by hand from the three documents.

```bash
python -m src.evaluate --retrieval-only        # retrieval only: no API key, no quota, repeatable
python -m src.evaluate                         # full run: retrieval + real Gemini answers
python -m src.evaluate --save eval/results/run.json
```

Every run prints one block per question and a summary at the end. The exit code is `0` only when
nothing failed, so it can be used as a pass/fail check.

### How grading works

`eval/questions.json` holds 11 questions in three groups: single-document facts, **cross-document**
questions that need two different files, and **unanswerable** questions whose answer is deliberately
not in the knowledge base. Each answerable question lists:

- `must_contain` — one inner list per required fact, each written as alternatives (`"25"`). Every
  inner list must match, so a two-part question cannot pass on half an answer.
- `sources_required` — one inner list per fact, each listing the files allowed to supply it. Two
  inner lists means two documents, which is how cross-document questions are expressed.

Grading is plain word and number matching, not a second AI. That is a deliberate trade: an LLM judge
would cost money and give a different verdict on the same answer twice, and the scores have to be
comparable between runs. The cost is that phrasing has to be anticipated - which is why each
alternative is written by hand. An answer that says the right thing in an unexpected way can be
marked wrong; every miss therefore prints the expected fact next to the actual answer so a human can
check whether the grader or the model was at fault.

An unanswerable question passes when the answer contains a refusal ("I don't know", "not in the
documents"), or when the model was never called because nothing passed `MIN_SCORE`. It fails when
the model invents an answer. Each answerable question gets four checks: the right document was
retrieved, the answer contains every required fact, every `[n]` citation points at a real chunk,
and the cited chunk's file is one of the files that actually holds the fact. A separate diagnostic
reports whether the fact was even present in the sent context - that is what separates "the model
was handed the answer and still got it wrong" from "retrieval never supplied it".

### Results (11 questions, `gemini-3.5-flash-lite`, `TOP_K = 6`, `KEYWORD_BONUS = 0.20`)

| # | Question | Type | Document found | Answer correct | Result |
|---|---|---|---|---|---|
| q1 | 25 vacation days | handbook | yes | yes | pass |
| q2 | Reset link: 60 minutes, single use | FAQ | yes | yes | pass |
| q3 | 240 employees, 12 countries | profile | yes | yes | pass |
| q4 | Weekend hours + 10 sick days | profile/FAQ + handbook | yes | yes | pass |
| q5 | Founded 2016 + 30 days' notice | profile + handbook | yes | yes | pass |
| q6 | P1 Enterprise first response: 30 min | FAQ table | yes | yes | pass |
| q7 | Parental leave | not in documents | yes | refused | pass |
| q8 | CEO name | not in documents | yes | refused | pass |
| q9 | Revenue | not in documents | yes | refused | pass |
| q10 | Chocolate cake recipe | not in documents | nothing retrieved | refused, no API call | pass |
| q11 | People-team email address | handbook + profile | yes | yes | pass |

Score: **11/11**, documents retrieved 11/11, answers correct 11/11, citations valid 11/11,
unanswerable questions refused 4/4. Progress on this set: 9/10 at `TOP_K = 4`, then 10/11 when the
window grew to 6 (the email question still failing), then 11/11 after keyword matching was added.
The four unanswerable questions were refused in every one of those runs.

### What the evaluation changed

**1. `TOP_K` went from 4 to 6**, because the harness measured it: at four chunks the model was handed
near-misses for the P1 response-time table (rank 6, score 0.481) and the People-team email (rank 6,
score 0.528) and honestly answered "I don't know". At six both arrive; at eight nothing further
changed, so six is the smallest fix.

**2. Retrieval became hybrid**, after the run at `TOP_K = 6` still failed q11. Cosine similarity
compares whole sentences, so this short question put the chunk holding `people@novadesk.example` at
**0.297** - under `MIN_SCORE`, behind three chunks that mention no address at all. Now every chunk
also gets a keyword score: the share of the question's *rarest* words it contains, weighted by how
unusual each word is across the 85 chunks. Up to `KEYWORD_BONUS = 0.20` of that is added to the
cosine. The cap is the point: without it a chunk could win by repeating one common word, with it the
email chunk rises from rank 5 to rank 3 (0.426) and q11 answers "people@novadesk.example", citing
both the handbook and the profile.

Why not simply lower `MIN_SCORE` to 0.25? That would have let the chunk through, but it also makes
every borderline chunk count as relevant, and nothing measured says 0.25 is still safe. The keyword
score is more selective: it only helps a chunk that actually contains the question's distinctive
words, and it leaves the chocolate-cake question returning nothing.

### Known weaknesses

- **Keyword matching only helps when the question shares words with the text.** q11 is fixed, but
  by exact words: the email chunk is now found because the question contains "people", "hr" and
  "email". A question with no shared vocabulary - "who handles hiring?" - still depends completely
  on the embedding score, and could land under `MIN_SCORE`. Hybrid retrieval narrows that gap; it
  does not close it.
- **Retrieval is still sensitive to wording.** Cosine similarity compares whole sentences, not key
  facts, which is why the same email chunk scored 0.297 for one phrasing. The keyword score
  compensates only when the rare words are present.
- **The keyword weight is tuned on 11 questions.** `KEYWORD_BONUS = 0.20` was measured against this
  knowledge base, so treat it as evidence, not a universal constant. A corpus with different
  vocabulary may need a different number, and this set is too small to prove the weight is optimal.
- **Answers are not bit-for-bit reproducible.** `temperature = 0.2` means two runs can word the same
  answer differently, so the pass/fail verdict can move even though retrieval is deterministic.
  The retrieval half (`--retrieval-only`) is fully repeatable and needs no API key.
- **The free API tier allows 15 requests per minute.** The harness therefore waits 4-6 seconds
  between questions (`--delay`); a run stopped by a quota error reports the failure honestly rather
  than marking the question as a pass.

## The interface (Step 10)

`src/ui.py` is **Docly**: a Streamlit page over the pipeline Steps 2-9 built. It adds layout, wording,
upload handling and error messages - retrieval, prompting and citations still come from the existing
modules, unchanged.

```bash
python -m streamlit run src/ui.py
```

Then open http://127.0.0.1:8501.

**What it does**

- **Sidebar** - upload PDF or TXT files (15 MB each). Each upload is converted to text, written to
  `documents/` as `<original name>.md`, and the index is rebuilt with the existing
  `load_documents -> split_documents -> embed_chunks` chain. The list underneath shows every indexed
  document and how many chunks each one contributes.
- **Chat** - questions go through `answer_question()` unchanged, so an answer is still written only
  from numbered passages, still cites `[n]`, and still refuses when nothing passes `MIN_SCORE`.
- **Evidence** - under each answer, one pill per passage sent; the expander shows the exact chunk
  text, its source file and its retrieval score, with the cited passages marked.
- **States** - a welcome screen with three questions the documents answer, a spinner while the model
  reads, a status block while a document is indexed, and readable cards for a missing key, a rate
  limit or a network failure.

**Uploads never modify the seeded documents.** The three NovaDesk files are only read; new files are
added beside them. PDFs are text-extracted with `pypdf`, so a scanned PDF (pictures of text) is
rejected with a message asking for OCR instead of being indexed as noise.

**The key** still comes from `GEMINI_API_KEY` in `.env`: read on the server, never rendered into the
page, and a missing key shows a setup card rather than a traceback.

**Check it**

```bash
python -m src.ingest        # the upload path, in a temporary folder
python -m src.ui --check    # the page itself, through Streamlit's test runner
```

`--check` boots the page, clicks a suggested question, verifies the answer and its citations, then
asks something the documents cannot answer and confirms the refusal made no API call. It costs one
Gemini request; the refusal costs none.

### Known weaknesses

- **The chat input is pinned to the bottom of the window**, which is Streamlit's native pattern. The
  hero and suggestion cards sit above it instead of around it.
- **Every document is re-embedded after an upload.** At 85 chunks that is a few seconds, and it means
  an upload never leaves a partially built index - but it does not scale to a large archive.
- **There is no delete button.** To remove an uploaded document, delete its `.md` file from
  `documents/` and rebuild the store with `python -m src.vector_store`.

## Documents

All three documents describe the same fictional company, NovaDesk, so answers stay consistent
across them (pricing, contact details, hours, and support targets match in every file).
