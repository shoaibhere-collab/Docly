"""
rag.py
======

Step 8 of the Document AI (RAG) project: the whole pipeline, end to end.

    question -> embed -> retrieve chunks -> numbered context -> Gemini -> cited answer

Until now the pieces were separate. Step 6 ended with "here are four chunks that
probably answer this". Step 7 ended with "here is the model's reply to whatever
text you hand it". This file is the two sentences of glue between them - and
that glue is where a RAG system is actually won or lost.

What makes an answer "grounded"?
--------------------------------
Grounded means every claim in the answer can be traced to a specific passage we
retrieved. Three things do that work here:

  1. **The instructions.** The prompt says: answer ONLY from the numbered
     context, and if it is not there, say you do not know. Without that sentence
     the model answers from its training data - fluently, plausibly, and wrongly.
  2. **Numbered passages.** Each chunk is labelled `[1]`, `[2]`, ... and the model
     is told to cite the number it used. A citation is a claim about where the
     text came from, which makes the answer checkable.
  3. **A refusal path.** If retrieval finds nothing above `MIN_SCORE`, this file
     does not call the model at all. It returns "I don't know". Asking an LLM to
     answer with no context is how chatbots invent holiday policies.

What this file does NOT fix
---------------------------
Citations are only as honest as the model. A model can cite `[2]` for a sentence
that `[2]` does not support, and no amount of string matching catches that - it
needs a human or a second model reading both. What `parse_citations()` *does*
catch is the mechanical half: a citation number that does not exist in the
context at all (a hallucinated `[7]` when four chunks were sent). So this file
can promise "the numbers are real", not "the sentences are true".

How to run it
-------------
From the project root, with the virtual environment activated:

    python -m src.rag                          # five built-in questions
    python -m src.rag "How much is the Growth plan?"   # your own question

Needs the saved store (python -m src.vector_store) and GEMINI_API_KEY in .env.
Each answer costs one API request; a refused question costs none.
"""

from __future__ import annotations

import re
import sys
import time

from src.embeddings import load_embedding_model
from src.llm import (
    LLMError,
    MissingAPIKeyError,
    create_client,
    generate_response,
    load_environment,
)
from src.retrieval import (
    DEMO_QUESTIONS as RETRIEVAL_DEMO_QUESTIONS,
    MIN_SCORE,
    TOP_K,
    retrieve,
)
from src.vector_store import STORE_DIR, load_vector_store

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# The same questions Step 6 uses, including one the documents cannot answer
# ("chocolate cake"). Reusing them keeps the two steps comparable: if Step 6
# found four chunks and Step 8 refuses, something is wrong in between.
DEMO_QUESTIONS = RETRIEVAL_DEMO_QUESTIONS

# What the user sees when retrieval found nothing. Deliberately plain and
# deliberate: no hedging, no invented alternative, no API call.
NOT_FOUND_ANSWER = (
    "I don't know - the documents I have access to do not contain an answer to "
    "that question."
)

# How citations look in an answer. Models write them in several ways and all of
# them are correct:
#
#     [1]      [2, 4]      [1; 3]      [1][2]
#
# So the pattern captures a whole bracket group of numbers and the group is split
# afterwards. A single-number pattern is a real bug: it reported "nothing cited"
# for a perfectly good answer that said [2, 4] - the parser was wrong, not the
# model, which is why the first Step 8 run failed its own check.
CITATION_PATTERN = re.compile(r"\[\s*(\d+(?:\s*[,;]\s*\d+)*)\s*\]")
CITATION_SEPARATOR = re.compile(r"[,;]")

# Used by the terminal report only.
ANSWER_PREVIEW_LENGTH = 600


# ---------------------------------------------------------------------------
# 1. Chunks -> numbered context
# ---------------------------------------------------------------------------
def build_context(results: list[dict]) -> tuple[str, list[dict]]:
    """Turn retrieved chunks into numbered passages, plus the citation list.

    One passage per chunk, numbered from 1, keeps three things aligned: the
    `[n]` the model writes, the citation list this file returns, and the chunk
    the user can read. That alignment is the only reason citations are worth
    anything, so the numbering is generated here and nowhere else.

    Returns `(context_text, sources)` where `sources` holds, per passage, the
    number, source file, chunk id and similarity score.

    Example passage:

        [2] employee_handbook.md (employee_handbook.md::chunk-008)
        ... Annual Leave - Permanent employees receive 25 days of paid ...
    """
    if not results:
        return "", []

    blocks: list[str] = []
    sources: list[dict] = []

    for index, result in enumerate(results, start=1):
        source = result.get("source") or "unknown"
        chunk_id = result.get("chunk_id") or "unknown"

        sources.append(
            {
                "index": index,
                "source": source,
                "chunk_id": chunk_id,
                "score": round(float(result.get("score", 0.0)), 4),
            }
        )

        # Collapse newlines and repeated spaces: the model reads paragraphs of
        # equal weight, the terminal report stays readable, and the chunk's
        # meaning is unchanged.
        text = " ".join((result.get("text") or "").split())
        blocks.append(f"[{index}] {source} ({chunk_id})\n{text}")

    return "\n\n".join(blocks), sources


# ---------------------------------------------------------------------------
# 2. Answer -> which citations are real
# ---------------------------------------------------------------------------
def parse_citations(answer: str, sources: list[dict]) -> tuple[list[int], list[int]]:
    """Split the numbers cited in `answer` into (valid, invalid).

    Valid means "this passage number was actually in the context we sent". An
    invalid number is a fabrication the model made up - the mechanical kind of
    hallucination we can detect without a second model.

    Note the deduplication: an answer that says `[1] ... [1] ... [1]` cites one
    source, not three.
    """
    limit = len(sources)
    numbers = extract_citations(answer)
    valid = sorted(number for number in numbers if 1 <= number <= limit)
    invalid = sorted(number for number in numbers if not 1 <= number <= limit)
    return valid, invalid


def extract_citations(answer: str) -> set[int]:
    """Every passage number cited in `answer`, in any of the usual bracket styles."""
    numbers: set[int] = set()

    for group in CITATION_PATTERN.findall(answer):
        for part in CITATION_SEPARATOR.split(group):
            part = part.strip()
            if part.isdigit():
                numbers.add(int(part))

    return numbers


def cited_sources(answer: str, sources: list[dict]) -> list[dict]:
    """Return the passages the answer actually cited, in citation order."""
    valid, _invalid = parse_citations(answer, sources)
    return [source for source in sources if source["index"] in valid]


# ---------------------------------------------------------------------------
# 3. The pipeline
# ---------------------------------------------------------------------------
def answer_question(
    question: str,
    model,
    store,
    client=None,
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
) -> dict:
    """Answer `question` from the knowledge base, and say where it came from.

    Returns one dictionary, so a caller (a CLI today, a web UI later) needs
    nothing from this module's internals:

        {
          "question":           the question as asked,
          "answer":             prose with [n] citations, or the refusal text,
          "sources":            every passage sent, numbered,
          "cited":              the passages the answer referred to,
          "invalid_citations":  citation numbers that do not exist (should be []),
          "retrieved":          how many chunks passed the score threshold,
          "model_called":       False when nothing was relevant,
          "elapsed":            seconds, including retrieval,
        }

    The refusal path matters as much as the answer path: with no relevant chunk
    there is nothing to ground an answer in, so the model is never asked, and the
    user gets "I don't know" instead of an invention.
    """
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    started = time.perf_counter()

    # -- 1. find the evidence ------------------------------------------------
    results = retrieve(question, model, store, top_k=top_k, min_score=min_score)

    if not results:
        return {
            "question": question,
            "answer": NOT_FOUND_ANSWER,
            "sources": [],
            "cited": [],
            "invalid_citations": [],
            "retrieved": 0,
            "model_called": False,
            "elapsed": round(time.perf_counter() - started, 2),
        }

    context, sources = build_context(results)

    # -- 2. write an answer from it -----------------------------------------
    if client is None:
        client = create_client()

    answer = generate_response(
        question,
        context=context,
        client=client,
        require_citations=True,
    )

    valid, invalid = parse_citations(answer, sources)

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "cited": [source for source in sources if source["index"] in valid],
        "invalid_citations": invalid,
        "retrieved": len(results),
        "model_called": True,
        "elapsed": round(time.perf_counter() - started, 2),
    }


# ---------------------------------------------------------------------------
# 4. Report
# ---------------------------------------------------------------------------
def print_answer(result: dict) -> None:
    """Print one question, its answer, and the passages behind it."""
    print(f'Question: "{result["question"]}"')

    answer = " ".join(result["answer"].split())
    if len(answer) > ANSWER_PREVIEW_LENGTH:
        answer = answer[:ANSWER_PREVIEW_LENGTH].rstrip() + "..."
    print(f"  Answer:   {answer}")

    if not result["sources"]:
        print("  Sources:  none - nothing in the documents scored high enough.")
        print("  Model:    not called (there was no context to ground an answer in)")
        print(f"  Time:     {result['elapsed']}s\n")
        return

    print("  Sources sent:")
    for source in result["sources"]:
        marker = "cited" if source in result["cited"] else "     "
        print(
            f"    [{source['index']}] {marker}  {source['source']}  "
            f"({source['chunk_id']}, score {source['score']})"
        )

    cited_numbers = ", ".join(f"[{source['index']}]" for source in result["cited"])
    print(f"  Cited:    {cited_numbers or 'nothing (the answer used no passage)'}")

    if result["invalid_citations"]:
        print(
            "  WARNING:  the answer cites passage(s) that were never sent: "
            + ", ".join(f"[{number}]" for number in result["invalid_citations"])
        )

    print(
        f"  Model:    called ({result['retrieved']} chunk(s) sent)   "
        f"Time: {result['elapsed']}s\n"
    )


def main(argv: list[str] | None = None) -> None:
    """Answer the demo questions (or one of your own) and verify the output."""
    argv = sys.argv[1:] if argv is None else argv
    custom_question = " ".join(argv).strip()

    load_environment()
    print(f"Store: {STORE_DIR}")
    print(f"Settings: top {TOP_K} chunks, minimum score {MIN_SCORE}, citations required\n")

    try:
        store = load_vector_store()
    except (FileNotFoundError, ValueError) as error:
        print(f"\n{error}")
        return

    if not len(store):
        print("The store is empty - run:  python -m src.vector_store")
        return

    # Loaded once and shared by every question: both the model and the client are
    # expensive to build and cheap to reuse.
    model = load_embedding_model()

    try:
        client = create_client()
    except (MissingAPIKeyError, ImportError) as error:
        print(f"\n{error}")
        return

    questions = [custom_question] if custom_question else DEMO_QUESTIONS
    results: list[dict] = []
    failures = 0

    for question in questions:
        try:
            result = answer_question(question, model, store, client=client)
        except LLMError as error:
            # A rejected key, an unavailable model, a rate limit or a network
            # failure. Reported per question so one bad call does not abort the
            # report; a bug in our own code would not be caught here on purpose.
            failures += 1
            print(f'Question: "{question}"')
            print(f"  FAILED: {error}\n")
            continue

        results.append(result)
        print_answer(result)

    # -- verification ------------------------------------------------------
    # Structural checks on the real output of this run, not on a mock.
    grounded = [result for result in results if result["retrieved"]]
    refused = [result for result in results if not result["retrieved"]]

    every_citation_valid = all(not result["invalid_citations"] for result in results)
    grounded_answers_cite = all(result["cited"] for result in grounded) if grounded else True
    refusals_free = all(not result["model_called"] for result in refused)
    sources_complete = all(
        source["source"] and source["chunk_id"] and source["index"] == position
        for result in results
        for position, source in enumerate(result["sources"], start=1)
    )
    no_empty_answers = all(result["answer"].strip() for result in results)

    # A grounded question can still be honestly unanswerable: a retrieved chunk
    # can be on-topic without containing the fact that was asked for. The
    # "urgent ticket" demo question is exactly that - the FAQ names P1-P4
    # priorities but never gives their minute targets - so "I don't know" there is
    # the correct answer. Asserting that a grounded answer must never say it is a
    # wrong check, and an earlier version of this file made that mistake.
    refusals_use_standard_message = all(
        result["answer"] == NOT_FOUND_ANSWER for result in refused
    )
    admitted_gaps = [
        result for result in grounded if "I don't know" in result["answer"]
    ]

    print("Verification:")
    print(f"  Store loaded from disk:        {len(store) > 0} ({len(store)} chunks)")
    print(f"  Questions asked:               {len(questions)}")
    print(f"  API calls that failed:         {failures}")
    print(f"  Answers grounded in chunks:    {len(grounded)}")
    print(f"  Honest refusals (no chunks):   {len(refused)}")
    print(f"  Grounded answers cite a source:{str(grounded_answers_cite):>6}")
    print(f"  Every citation number is real: {every_citation_valid}")
    print(f"  Refusals made no API call:     {refusals_free}")
    print(f"  Sources numbered 1..n intact:  {sources_complete}")
    print(f"  No empty answers:              {no_empty_answers}")
    print(f"  Refusals use the standard reply: {refusals_use_standard_message}")
    print(
        f"  Grounded answers admitting a gap: {len(admitted_gaps)} "
        "(correct when the chunks do not contain the fact)"
    )

    checks = [
        failures == 0,
        grounded_answers_cite,
        every_citation_valid,
        refusals_free,
        sources_complete,
        no_empty_answers,
        refusals_use_standard_message,
    ]

    if not all(checks):
        print("\nOne or more checks failed. Read the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
