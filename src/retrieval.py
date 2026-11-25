"""
retrieval.py
============

Step 6 of the Document AI (RAG) project: given a user's question, find the
chunks of the knowledge base that actually answer it - and say where each one
came from.

What "retrieval" means here
---------------------------
The knowledge base is 85 chunks of text. A user types one sentence. Retrieval is
the step that decides which 3-6 chunks deserve to be shown to the language model
later. Everything after this point is writing an answer from what retrieval
found, so if retrieval is bad, the answer is bad - this is the step that decides
whether the chatbot is useful.

The whole idea, in four moves
-----------------------------
1. Take the question as text.
2. Embed it with **exactly the same model** that embedded the chunks. This is the
   critical detail: "similar meaning" only lines up if both sides were measured
   with the same ruler. Question and chunk become points in the same space.
3. Ask the vector store for the nearest chunk vectors. Because Step 4 normalised
   every vector to length 1, "nearest" is just a dot product - high score means
   close in meaning.
4. Return those chunks together with their `source` file, so any answer can cite
   where it came from. No citation, no trust.

Why a minimum score?
--------------------
Nearest-neighbour search always returns *something*, even for a question the
knowledge base cannot answer ("What is the capital of France?"). Feeding that
noise to an LLM invites a confident wrong answer. Dropping hits below
`MIN_SCORE` lets retrieval honestly say "I found nothing relevant" - which is
information the chatbot can act on.

Why not just keyword search?
----------------------------
Keyword search needs the same words. The question "How much holiday do I get?"
shares no keywords with "Permanent employees receive 25 days of paid annual
leave" - yet they mean the same thing, and their vectors are close. That gap is
the entire reason this project uses embeddings.

How to run it
-------------
From the project root, with the virtual environment activated:

    python -m src.retrieval                       # built-in demo questions
    python -m src.retrieval "How do I reset my password?"   # your own question

The store must exist first:  python -m src.vector_store
"""

from __future__ import annotations

import sys

import numpy as np

from src.embeddings import embed_texts, load_embedding_model
from src.vector_store import STORE_DIR, VectorStore, load_vector_store

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# How many chunks to hand to the next step.
#
# 3-5 is the usual advice: enough context to answer properly, small enough that
# the LLM is not distracted by near-misses (and cheap enough to be quick).
#
# Step 9's evaluation measured this knowledge base instead of trusting the rule of
# thumb, and found the window too narrow for two real questions: the People
# team's email address (employee/profile chunk at rank 6, score 0.528) and the
# P1 response-time table in the FAQ (rank 6, score 0.481). Both chunks are
# genuinely relevant - they were simply the fifth and sixth best, so a top-4
# window cut them and the model was handed near-misses, then correctly said it
# did not know. At top 6 both facts reach the model; top 8 changed nothing.
# Six is the smallest window that keeps every measured answer reachable.
#
# Window size is not the only limit. One phrasing of the People-team email
# question ("Who do I email about a payslip mistake?") produces a weaker query
# embedding: its best chunk scores 0.297 and is therefore removed by the
# MIN_SCORE filter, so no TOP_K fixes that one. The real fix there is chunking
# and keyword search, not a wider window - recorded in the Step 9 notes.
TOP_K = 6

# Below this cosine similarity a hit is treated as "not relevant". Chunks that
# genuinely answer a question score roughly 0.5-0.8 with this model; unrelated
# text lands around 0.1-0.3. 0.30 sits in that gap.
#
# Step 9 measured one genuine answer just below it: the People-team email chunk
# scored 0.297 for one short phrasing and was filtered out. Lowering the line to
# 0.25 would rescue that question, but nothing yet proves 0.25 still rejects
# off-topic questions reliably, so the threshold stays where the evidence is.
MIN_SCORE = 0.30

# Questions used when the script is run with no argument. They are chosen to hit
# different documents, so the sources printed below prove routing works.
DEMO_QUESTIONS = [
    "How many paid vacation days do employees get?",
    "How much does the Growth plan cost per month?",
    "How quickly does support reply to an urgent ticket?",
    "Where is NovaDesk headquartered?",
    # Deliberately outside the knowledge base - retrieval should admit that.
    "What is the best recipe for chocolate cake?",
]

PREVIEW_LENGTH = 150


def retrieve(
    question: str,
    model,
    store: VectorStore,
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
) -> list[dict]:
    """Return the chunks most likely to answer `question`.

    Each result is the stored record (`chunk_id`, `source`, `text`, `metadata`)
    plus `score`, the similarity between the question and that chunk:

        {"chunk_id": "employee_handbook.md::chunk-008",
         "source": "employee_handbook.md",
         "text": "## 4. Annual Leave - Permanent employees receive 25 days ...",
         "metadata": {...},
         "score": 0.61}

    Results are ordered best first and never include weak matches (below
    `min_score`). An empty list is a valid, honest answer: nothing relevant.
    """
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    if not len(store):
        return []

    # 1. Embed the question with the SAME model AND the same settings used for
    #    the chunks. Going through `embed_texts()` (Step 4) instead of calling
    #    `model.encode()` here means normalisation, array type and batching can
    #    never quietly differ between the two sides - there is one place that
    #    decides how text becomes a vector.
    question_vector = embed_texts(model, [question])[0]

    # 2. Nearest neighbours: scoring all 85 chunks is a single matrix multiply.
    results = store.search(question_vector, k=top_k)

    # 3. Keep only the hits that are actually relevant.
    relevant = [hit for hit in results if hit["score"] >= min_score]

    return relevant


def describe_sources(results: list[dict]) -> dict[str, int]:
    """Count how many hits came from each source file.

    Used by the report to show at a glance whether a question was answered from
    the handbook, the FAQ, or the company profile.
    """
    counts: dict[str, int] = {}
    for result in results:
        source = result.get("source") or "unknown"
        counts[source] = counts.get(source, 0) + 1
    return counts


def preview(text: str, length: int = PREVIEW_LENGTH) -> str:
    """Collapse whitespace and shorten text, for one-line terminal output."""
    flat = " ".join(text.split())
    if len(flat) <= length:
        return flat
    return flat[:length].rstrip() + "..."


def print_results(
    question: str,
    results: list[dict],
    min_score: float = MIN_SCORE,
) -> None:
    """Print one question and its cited hits in a readable block.

    `min_score` is passed in rather than read from the global, so the message
    always names the threshold that was actually applied - a custom threshold
    would otherwise be reported as the default and look like a bug.
    """
    print(f'Question: "{question}"')

    if not results:
        print(f"  No relevant chunks found (nothing scored {min_score} or higher).")
        print("  Correct behaviour: the chatbot should say it does not know,")
        print("  rather than invent an answer.\n")
        return

    print(f"  {len(results)} relevant chunk(s):")
    for rank, result in enumerate(results, start=1):
        print(f"\n  {rank}. score {result['score']:.3f}   source: {result['source']}")
        print(f"     chunk:  {result['chunk_id']}")
        print(f"     text:   {preview(result['text'])}")

    counts = describe_sources(results)
    summary = ", ".join(f"{source} ({count})" for source, count in counts.items())
    print(f"\n  Sources used: {summary}\n")


def main(argv: list[str] | None = None) -> None:
    """Load the store, run retrieval, and report what happened."""
    argv = sys.argv[1:] if argv is None else argv

    # If the user typed a question after the module name, ask just that one.
    custom_question = " ".join(argv).strip()

    print(f"Store: {STORE_DIR}")

    # -- load the saved index (built in Step 5) ----------------------------
    try:
        store = load_vector_store()
    except (FileNotFoundError, ValueError) as error:
        # FileNotFoundError: never built.  ValueError: an old or inconsistent
        # store (wrong format version, manifest count mismatch). Both are
        # explained by the message, so neither needs a traceback here.
        print(f"\n{error}")
        return

    print(f"Loaded {len(store)} chunks of {store.dimension} dimensions each.")
    print(f"Retrieval settings: top {TOP_K} chunks, minimum score {MIN_SCORE}\n")

    # -- load the embedding model once (it is reused for every question) ----
    model = load_embedding_model()

    questions = [custom_question] if custom_question else DEMO_QUESTIONS
    all_results: list[tuple[str, list[dict]]] = []

    for question in questions:
        results = retrieve(question, model, store)
        all_results.append((question, results))
        print_results(question, results)

    # -- verification ------------------------------------------------------
    # These are structural checks on real output, not on a mock: they confirm
    # ordering, citation data, and that weak hits really were filtered out.
    answered = [(q, r) for q, r in all_results if r]
    empty = [q for q, r in all_results if not r]

    print("Verification:")
    print(f"  Store loaded from disk:        {len(store) > 0} ({len(store)} chunks)")
    print(f"  Questions asked:               {len(all_results)}")
    print(f"  Questions with results:        {len(answered)}")
    print(f"  Questions honestly unanswered: {len(empty)}"
          + (f" ({empty[0][:45]}...)" if empty else ""))

    if answered:
        every_hit_cited = all(
            result.get("chunk_id") and result.get("source") and result.get("text")
            for _, results in answered
            for result in results
        )
        sorted_desc = all(
            all(results[i]["score"] >= results[i + 1]["score"] for i in range(len(results) - 1))
            for _, results in answered
        )
        above_threshold = all(
            result["score"] >= MIN_SCORE for _, results in answered for result in results
        )
        scores = [result["score"] for _, results in answered for result in results]
        # Every returned id must really exist in the store - proves the vectors
        # and the records stayed aligned across save/load.
        store_ids = {record["chunk_id"] for record in store.records}
        ids_known = all(result["chunk_id"] in store_ids for _, results in answered for result in results)

        print(f"  Every hit has id/source/text:  {every_hit_cited}")
        print(f"  Results ordered best first:    {sorted_desc}")
        print(f"  All hits above min score:      {above_threshold}")
        print(f"  Scores in valid range:         "
              f"{bool(np.all((np.array(scores) >= -1.0) & (np.array(scores) <= 1.0)))} "
              f"({min(scores):.3f} to {max(scores):.3f})")
        print(f"  Every chunk id exists in store: {ids_known}")
        print(f"  No duplicate chunks returned:  "
              f"{all(len({r['chunk_id'] for r in results}) == len(results) for _, results in answered)}")


if __name__ == "__main__":
    main()
