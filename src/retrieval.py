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

Why keywords *as well as* embeddings?
-------------------------------------
Keyword search alone needs the same words. The question "How much holiday do I
get?" shares no keywords with "Permanent employees receive 25 days of paid
annual leave" - yet they mean the same thing, and their vectors are close. That
gap is the entire reason this project uses embeddings.

Embeddings have an opposite gap: they compare whole sentences, so a short
question built from names and rare words can score lower than a long paragraph
that merely talks about the same area. Step 9 measured the concrete case - "what
is the email address of the People (HR) team?" put the chunk holding
people@novadesk.example at cosine 0.297, under MIN_SCORE, while three chunks
that mention no address at all scored higher.

So retrieval now uses both signals. The cosine score still decides the order, and
a keyword score adds a capped bonus when a chunk contains the rarest words from
the question. The cap matters: keywords can rescue a chunk the embeddings
underrated, but they can never push a chunk above one that is clearly about the
question.

How to run it
-------------
From the project root, with the virtual environment activated:

    python -m src.retrieval                       # built-in demo questions
    python -m src.retrieval "How do I reset my password?"   # your own question

The store must exist first:  python -m src.vector_store
"""

from __future__ import annotations

import math
import re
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
# Window size is not the only limit. The People-team email chunk scores 0.297
# for this question, under MIN_SCORE, so no TOP_K reaches it - the keyword bonus
# below is what brings it back.
TOP_K = 6

# Below this cosine similarity a hit is treated as "not relevant". Chunks that
# genuinely answer a question score roughly 0.5-0.8 with this model; unrelated
# text lands around 0.1-0.3. 0.30 sits in that gap.
#
# Step 9 measured one genuine answer just below it: the People-team email chunk
# scored 0.297. Lowering the line to 0.25 would rescue that question, but nothing
# proves 0.25 still rejects off-topic questions, so instead of moving the line the
# keyword bonus below lifts that chunk over it - and off-topic chunks, which
# match no words from the question, still gain nothing.
MIN_SCORE = 0.30

# How much a strong keyword match can add to a chunk's score.
#
# The score stays a cosine similarity (0-1) plus at most this much, so printed
# scores are still directly comparable to MIN_SCORE. 0.20 was chosen by
# measurement: the email chunk above needs +0.11 to clear 0.30, and a chunk that
# matches none of the question's words gains nothing at all. Since the maximum
# lift is 0.20, a chunk at cosine 0.55 still outranks any chunk whose only virtue
# is matching words.
KEYWORD_BONUS = 0.20

# Words too common to say anything about what a question is asking. They are
# ignored by the keyword score, so "what is the address" is scored on "address",
# not on "what" and "the".
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from get has have how i if in is it "
    "many much my of on or our per that the their they this to was we what when "
    "where which who why will with you your".split()
)

# A word is a run of letters and digits. Splitting email addresses this way is
# deliberate: people@novadesk.example becomes "people", "novadesk", "example",
# so a question about the People team matches the address itself.
WORD_PATTERN = re.compile(r"[a-z0-9]+")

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


def question_terms(question: str) -> list[str]:
    """The meaningful words of a question, in order, without repeats.

    Used only for the keyword score. "How much paid vacation do I get?" becomes
    ["paid", "vacation"] - the stopwords carry no topic, so matching them would
    reward every chunk equally.
    """
    terms: list[str] = []
    for word in WORD_PATTERN.findall(question.lower()):
        if word not in STOPWORDS and word not in terms:
            terms.append(word)
    return terms


def keyword_scores(store: VectorStore, question: str) -> dict[str, float]:
    """Score every chunk by how many of the question's *rare* words it contains.

    Each question word is weighted by how unusual it is across the knowledge
    base (its inverse document frequency): a word in one chunk is strong evidence,
    a word in every chunk is nearly worthless. A chunk's score is the share of
    that total weight it matches, from 0.0 to 1.0:

        score = (weight of matched words) / (weight of all question words)

    The division is what makes a question with an unanswerable subject behave:
    a word that appears in *no* chunk carries the highest weight of all, and no
    chunk can match it, so every chunk's share stays small. "Parental leave"
    cannot easily be faked by a chunk about sick leave.

    Cost: 85 short chunks are re-tokenised on every call, about a millisecond.
    That is far cheaper than caching a second index and having it go stale.
    """
    terms = question_terms(question)
    if not terms:
        return {}

    # One set of words per chunk; sets make "is this word present" instant.
    words_by_chunk = {
        record["chunk_id"]: set(WORD_PATTERN.findall(record["text"].lower()))
        for record in store.records
    }
    total_chunks = len(words_by_chunk) or 1

    weights = {}
    for term in terms:
        chunks_with_term = sum(1 for words in words_by_chunk.values() if term in words)
        # +1 in both places keeps a word that appears nowhere finite (and large).
        weights[term] = math.log(1 + total_chunks / (1 + chunks_with_term))

    total_weight = sum(weights.values()) or 1.0
    return {
        chunk_id: sum(weights[term] for term in terms if term in words) / total_weight
        for chunk_id, words in words_by_chunk.items()
    }


def retrieve(
    question: str,
    model,
    store: VectorStore,
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
) -> list[dict]:
    """Return the chunks most likely to answer `question`.

    Each result is the stored record (`chunk_id`, `source`, `text`, `metadata`)
    plus three numbers:

        {"chunk_id": "employee_handbook.md::chunk-008",
         "source": "employee_handbook.md",
         "text": "## 4. Annual Leave - Permanent employees receive 25 days ...",
         "metadata": {...},
         "score": 0.66,          # ranking score: vector_score + keyword bonus
         "vector_score": 0.648,  # cosine similarity, meaning only
         "keyword_score": 0.06}  # share of the question's rare words present

    Results are ordered best first and never include weak matches (`score` below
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
    #    Every chunk is scored, not just the top few, because the keyword bonus
    #    can lift a chunk that the vectors alone ranked outside the window.
    results = store.search(question_vector, k=len(store))

    # 3. Add the keyword signal, then order by the combined score.
    keyword = keyword_scores(store, question)
    for hit in results:
        hit["vector_score"] = hit["score"]
        hit["keyword_score"] = keyword.get(hit["chunk_id"], 0.0)
        hit["score"] = hit["vector_score"] + KEYWORD_BONUS * hit["keyword_score"]

    results.sort(key=lambda hit: hit["score"], reverse=True)

    # 4. Keep the best few, then drop anything that is still weak. The threshold
    #    is applied last so a keyword-heavy chunk still has to look relevant.
    relevant = [hit for hit in results[:top_k] if hit["score"] >= min_score]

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
        # Show the two ingredients whenever keywords changed the ranking, so a
        # surprising score can be explained without re-running anything.
        detail = ""
        if result.get("keyword_score"):
            detail = (f"   (vector {result['vector_score']:.3f}"
                      f" + keyword {KEYWORD_BONUS * result['keyword_score']:.3f})")
        print(f"\n  {rank}. score {result['score']:.3f}{detail}   source: {result['source']}")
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
    print(f"Retrieval settings: top {TOP_K} chunks, minimum score {MIN_SCORE}, "
          f"keyword bonus up to {KEYWORD_BONUS}\n")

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
        # The ceiling is 1.0 (cosine) plus the keyword bonus, which is why the
        # check allows a little over 1 instead of pretending the score is a cosine.
        ceiling = 1.0 + KEYWORD_BONUS
        print(f"  Scores in valid range:         "
              f"{bool(np.all((np.array(scores) >= -1.0) & (np.array(scores) <= ceiling)))} "
              f"({min(scores):.3f} to {max(scores):.3f})")
        print(f"  Every chunk id exists in store: {ids_known}")
        print(f"  No duplicate chunks returned:  "
              f"{all(len({r['chunk_id'] for r in results}) == len(results) for _, results in answered)}")


if __name__ == "__main__":
    main()
