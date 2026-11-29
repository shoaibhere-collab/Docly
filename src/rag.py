"""
rag.py
======

Step 8 of the Document AI (RAG) project: the whole pipeline, end to end.

    question -> embed -> retrieve chunks -> numbered context -> Gemini -> cited answer

Until now the pieces were separate. Step 6 ended with "here are six chunks that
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
context at all (a hallucinated `[7]` when six chunks were sent). So this file
can promise "the numbers are real", not "the sentences are true".

How to run it
-------------
From the project root, with the virtual environment activated:

    python -m src.rag                          # five built-in questions
    python -m src.rag "How much is the Growth plan?"   # your own question
    python -m src.rag --languages              # asks in English, Urdu, Roman Urdu, Hindi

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
    answer_language,
    create_client,
    detect_language,
    explicit_language_request,
    english_search_query,
    generate_response,
    load_environment,
    refusal_in_language,
    roman_urdu_markers,
)
from src.retrieval import (
    DEMO_QUESTIONS as RETRIEVAL_DEMO_QUESTIONS,
    KEYWORD_BONUS,
    MIN_SCORE,
    STOPWORDS,
    TOP_K,
    WORD_PATTERN,
    retrieve,
)
from src.vector_store import STORE_DIR, load_vector_store

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# The same questions Step 6 uses, including one the documents cannot answer
# ("chocolate cake"). Reusing them keeps the two steps comparable: if Step 6
# found several chunks and Step 8 refuses, something is wrong in between.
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

# Questions for `python -m src.rag --languages`. All four ask for the same fact,
# in four languages and two scripts, so any difference in the answers is about
# language handling and nothing else.
LANGUAGE_TESTS = (
    ("English", "How many paid vacation days do employees get?"),
    ("Urdu", "ملازمین کو کتنے دن کی ادا شدہ چھٹیاں ملتی ہیں؟"),
    ("Roman Urdu", "Mujhe batao ke employees ko kitne din ki paid chutti milti hai?"),
    ("Hindi", "कर्मचारियों को कितने दिन की सवैतनिक छुट्टी मिलती है?"),
)

# A question the documents cannot answer. The refusal must still arrive in the
# language it was asked in, which is a separate check from the four above.
REFUSAL_LANGUAGE_TEST = (
    "Urdu",
    "کیا آپ کے پاس چاکلیٹ کیک بنانے کی ترکیب ہے؟",
)

# Seconds between live checks. The free tier allows a limited number of requests
# per minute, and a non-English question costs two, so the pace is the test's
# business, not a detail to leave to chance.
LANGUAGE_CHECK_PAUSE = 6

# An explicit request for a language has to beat both the language the question
# is written in and the language of earlier answers, so it is checked on its own,
# without the API. None means "no request here, use the detected language".
EXPLICIT_REQUEST_TESTS = (
    ("And for contractors? Please answer in English.", "English"),
    ("ملازمین کو کتنی چھٹیاں ملتی ہیں؟ جواب انگریزی میں دیں۔", "English"),
    ("Aur contractors ke liye kya rule hai? Urdu mein jawab dein.", "Urdu"),
    ("How many vacation days? Answer in Roman Urdu, please.", "Roman Urdu"),
    ("कितनी छुट्टियाँ मिलती हैं? जवाब हिंदी में दें।", "Hindi"),
    # Not requests: a language mentioned, not asked for.
    ("What does the handbook say about Urdu translations?", None),
    ("क्या दस्तावेज़ अंग्रेज़ी में उपलब्ध हैं?", None),
)

# Detection is checked without the API, on texts whose language is not in doubt.
DETECTION_TESTS = (
    ("How many paid vacation days do employees get?", "English"),
    ("ملازمین کو کتنی چھٹیاں ملتی ہیں؟", "Urdu"),
    ("Mujhe batao ke kitni chuttiyan milti hain?", "Roman Urdu"),
    ("कर्मचारियों को कितनी छुट्टी मिलती है?", "Hindi"),
    ("كم يوم إجازة للموظفين؟", "Arabic"),
    ("员工有多少天假期？", "Chinese"),
    ("Сколько дней отпуска у сотрудников?", "Russian"),
)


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
# 3. The conversation -> the query to search with
# ---------------------------------------------------------------------------
# A follow-up like "and for contractors?" carries a pronoun instead of a topic, so
# embedding it on its own finds nothing useful - there is no "contractors" vector
# waiting for a question that never names the subject. The fix is to search with
# the earlier question included, which is what these helpers decide.
#
# Why a rule and not a model call: rewriting the query with Gemini would double
# every question's latency and halve the free tier's 15-requests-per-minute
# budget. The rule covers the patterns that actually occur in use ("and...",
# "what about...", "how much is it?"), and when it is wrong the only cost is one
# slightly wider search - the answer is still written from the context.
FOLLOW_UP_PREFIXES = (
    "and ", "also ", "then ", "so ", "but ", "or ", "plus ", "ok ", "okay ",
    "what about", "how about", "what if", "and what", "and how", "and why",
)

# Words that point back at something already said. Checked against the first word
# ("they get what?") and against short questions ("how much is it?").
FOLLOW_UP_OPENERS = frozenset(
    "it its they them their theirs this that these those he she him her one ones".split()
)

# Turns kept for the prompt: four is two question/answer pairs, enough for "it"
# and "the second one" to resolve without crowding the retrieved passages.
PROMPT_HISTORY_TURNS = 4

# Short questions that lean on a pronoun. "How much is it?" has no meaningful
# words at all once stopwords are gone, so length alone is the signal.
FOLLOW_UP_MAX_WORDS = 3


def normalize_history(
    history: list[dict] | None,
    limit: int = PROMPT_HISTORY_TURNS,
) -> list[dict]:
    """Keep only usable turns, flattened to one line each and trimmed.

    Accepts `[{"role": "user"|"assistant", "content": str}, ...]` in the order the
    conversation happened. Anything else (an error card with no text, an unknown
    role) is dropped rather than passed to the prompt.
    """
    turns: list[dict] = []

    for turn in history or []:
        role = turn.get("role")
        content = " ".join(str(turn.get("content") or "").split())
        if role not in {"user", "assistant"} or not content:
            continue
        turns.append({"role": role, "content": content})

    return turns[-limit:]


def is_follow_up(question: str, history: list[dict] | None = None) -> bool:
    """True when `question` only makes sense together with the previous turn.

    Three signals, cheapest first: a leading "and/what about/then", a pronoun as
    the first word ("they"), or a very short question containing a pronoun
    ("how much is it?"). With no earlier turns nothing can be a follow-up, so the
    first question of a conversation is always searched exactly as written.
    """
    if not history:
        return False

    lowered = " ".join((question or "").lower().split())
    if not lowered:
        return False

    if lowered.startswith(FOLLOW_UP_PREFIXES):
        return True

    words = WORD_PATTERN.findall(lowered)
    if not words:
        return False

    if words[0] in FOLLOW_UP_OPENERS:
        return True

    meaningful = [word for word in words if word not in STOPWORDS]
    return len(meaningful) <= FOLLOW_UP_MAX_WORDS and any(
        word in FOLLOW_UP_OPENERS for word in words
    )


def build_search_query(question: str, history: list[dict] | None = None) -> str:
    """The text to embed: the question alone, or with what it refers to.

    "And for contractors?" after "How many paid vacation days do employees get?"
    becomes the two questions joined, so the embedding is about leave and
    contractors instead of being about nothing in particular. The question as the
    user typed it is still what the model answers - only retrieval sees this.

    Only the *most recent* earlier question is used, and that was measured rather
    than guessed. Folding in two questions pulled an unrelated older topic into
    the search: after a question about Growth pricing, "And for contractors?"
    searched for three topics at once and the one handbook line that mentions
    contractors ("Contractors follow the terms of their individual agreements")
    fell out of the top 6 - a pricing chunk scored 0.59 for it, and the model
    rightly refused because its evidence was gone. With the preceding question
    alone, that line is retrieved again. One question is also the honest limit of
    the rule's knowledge: a follow-up refers to what was just said, and if the
    previous turn was a follow-up too, its own words still name the topic.
    """
    question = " ".join((question or "").split())
    turns = normalize_history(history)

    if not is_follow_up(question, turns):
        return question

    earlier = [turn["content"] for turn in turns if turn["role"] == "user"]
    if not earlier:
        return question

    return f"{earlier[-1]} {question}"


# ---------------------------------------------------------------------------
# 4. The pipeline
# ---------------------------------------------------------------------------
def prepare_answer(
    question: str,
    model,
    store,
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
    history: list[dict] | None = None,
    client=None,
) -> dict:
    """The retrieval half of `answer_question`, split out so a UI can stream.

    Returns everything `answer_question()` reports about the evidence, plus the
    context the model will read and the query retrieval actually used:

        {"question", "language", "search_query", "context", "sources",
         "retrieved", "model_called", "answer", "history", "_started"}

    `answer` is the refusal text when `model_called` is False, and None otherwise -
    the answer itself is written by the caller, streamed or not, and handed back
    to `finish_answer()` to be parsed for citations.

    `history` is the conversation so far, oldest first: it supplies both the
    earlier question a follow-up refers to and the turns the prompt may mention.

    A question that is not in English also gets an English `search_query` (see
    `english_search_query`), because the embedding model only understands English.
    That translation is for the search alone - `question` stays exactly as the user
    wrote it, and that is what the answer is written from. `client` is only needed
    for that translation, so a refusal in English still costs no API call and
    works without a key.

    `language` is the language the *answer* will be in, which is the language of
    the question unless the user asked for another one by name ("please answer in
    English"). The search translation follows the question, because that is the
    text being translated - a request to answer in English does not make Urdu
    words searchable by an English-only embedding model.
    """
    question = " ".join((question or "").split())
    if not question:
        raise ValueError("question must not be empty")

    started = time.perf_counter()
    turns = normalize_history(history)
    search_query = build_search_query(question, turns)
    question_language = detect_language(question)
    language = answer_language(question)

    if not question_language.startswith("English"):
        search_query = english_search_query(
            search_query, client=client or create_client()
        )

    results = retrieve(search_query, model, store, top_k=top_k, min_score=min_score)

    if not results:
        # Nothing relevant. The model is still not asked to answer - but a refusal
        # in English to a question asked in Urdu is the wrong language for the one
        # message the user gets, so the refusal itself is written in their language
        # when it is not English. If that call fails, the English sentence is used;
        # a failure to explain should not become a second failure.
        answer = NOT_FOUND_ANSWER
        refusal_error = None
        if not language.startswith("English"):
            try:
                answer = refusal_in_language(
                    language, question, client=client or create_client()
                )
            except LLMError as error:
                # Kept, not swallowed: the user still gets an honest refusal, and
                # whoever reads the result can see that it came back in English
                # because the API failed rather than because the language was lost.
                answer = NOT_FOUND_ANSWER
                refusal_error = str(error)

        return {
            "question": question,
            "language": language,
            "search_query": search_query,
            "context": "",
            "sources": [],
            "retrieved": 0,
            "model_called": False,
            "answer": answer,
            "refusal_error": refusal_error,
            "history": turns,
            "_started": started,
        }

    context, sources = build_context(results)

    return {
        "question": question,
        "language": language,
        "search_query": search_query,
        "context": context,
        "sources": sources,
        "retrieved": len(results),
        "model_called": True,
        "answer": None,
        "history": turns,
        "_started": started,
    }


def finish_answer(prepared: dict, answer: str) -> dict:
    """Combine prepared evidence with a written answer into the result dict.

    Citation parsing happens here, on the finished text, which is what keeps it
    correct when the answer arrives in pieces: the caller joins the stream first,
    so a `[2, 4]` split across two pieces is one string again by the time
    `parse_citations()` reads it.
    """
    sources = prepared["sources"]
    valid, invalid = parse_citations(answer, sources)

    return {
        "question": prepared["question"],
        "language": prepared["language"],
        "search_query": prepared["search_query"],
        "answer": answer,
        "sources": sources,
        "cited": [source for source in sources if source["index"] in valid],
        "invalid_citations": invalid,
        "retrieved": prepared["retrieved"],
        "model_called": prepared["model_called"],
        "refusal_error": prepared.get("refusal_error"),
        "elapsed": round(time.perf_counter() - prepared["_started"], 2),
    }


def answer_question(
    question: str,
    model,
    store,
    client=None,
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
    history: list[dict] | None = None,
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
    # -- 1. find the evidence (a follow-up is searched with its context) -----
    prepared = prepare_answer(
        question,
        model,
        store,
        top_k=top_k,
        min_score=min_score,
        history=history,
    )

    # Nothing relevant: no model call, the standard refusal, no invention.
    if not prepared["model_called"]:
        return finish_answer(prepared, prepared["answer"])

    # -- 2. write an answer from it -----------------------------------------
    if client is None:
        client = create_client()

    answer = generate_response(
        question,
        context=prepared["context"],
        client=client,
        require_citations=True,
        history=prepared["history"],
    )

    return finish_answer(prepared, answer)


# ---------------------------------------------------------------------------
# 5. Report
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


def answer_language_matches(expected: str, answer: str) -> bool:
    """Whether an answer really came back in the language it was asked in.

    Comparing a label is enough for every script we test, with one exception:
    Roman Urdu shares its letters with English, so an answer that names product
    names in English can be labelled "English" while the sentence around them is
    plainly Roman Urdu ("employees ko 25 din ki chutti milti hai"). For that case
    the Urdu function words are the proof, not the label.
    """
    detected = detect_language(answer)

    if expected == "Roman Urdu":
        return detected.startswith("Roman Urdu") or (
            detected.startswith("English") and len(roman_urdu_markers(answer)) >= 2
        )

    return detected.startswith(expected)


def run_language_checks() -> int:
    """Check detection offline, then ask the same question in four languages.

    The four questions ask for one fact from the handbook, so the answers are
    comparable: each should say 25 days, cite a passage, and be written in the
    language it was asked in.
    """
    load_environment()
    failures = 0

    print("Language detection (no API call):")
    for text, expected in DETECTION_TESTS:
        detected = detect_language(text)
        passed = detected.startswith(expected)
        failures += 0 if passed else 1
        print(f"  {'PASS' if passed else 'FAIL'}  {expected:<10} {text[:32]!r} -> {detected}")

    try:
        store = load_vector_store()
    except (FileNotFoundError, ValueError) as error:
        print(f"\n{error}")
        return 1

    model = load_embedding_model()

    try:
        client = create_client()
    except (MissingAPIKeyError, ImportError) as error:
        print(f"\n{error}")
        return 1

    print("\nThe same question in four languages (one Gemini request each):")

    # A question in another language costs two requests (search translation, then
    # the answer), so the cases are paced to stay inside the free tier's
    # requests-per-minute budget instead of meeting the rate limit halfway through
    # - which is what happened at two seconds: the fifth check got a 429 and fell
    # back to the English refusal (correctly reported, but not the thing being
    # tested).
    for language, question in LANGUAGE_TESTS:
        time.sleep(LANGUAGE_CHECK_PAUSE)
        try:
            result = answer_question(question, model, store, client=client)
        except LLMError as error:
            failures += 1
            print(f"\n  FAIL  {language}: {error}")
            continue

        answer = " ".join(result["answer"].split())
        in_language = answer_language_matches(language, answer)
        cited = bool(result["cited"]) and not result["invalid_citations"]
        failures += 0 if (in_language and cited) else 1

        print(f"\n  {language} - asked: {question}")
        print(f"    answered in: {detect_language(answer)}")
        print(f"    answer:      {answer[:300]}")
        print(f"    citations:   {[source['index'] for source in result['cited']]}")
        print(f"    {'PASS' if in_language else 'FAIL'}  same language as the question")
        print(f"    {'PASS' if cited else 'FAIL'}  cites a real passage, no invented numbers")

    print("\nA language the user asked for by name (no API call):")
    for text, expected in EXPLICIT_REQUEST_TESTS:
        found = explicit_language_request(text)
        passed = (
            found is None
            if expected is None
            else bool(found and found.startswith(expected))
        )
        failures += 0 if passed else 1
        print(
            f"  {'PASS' if passed else 'FAIL'}  {text[:40]!r} -> "
            f"{found or 'no request (detected: ' + detect_language(text) + ')'}"
        )

    print("\nA question the documents cannot answer:")
    time.sleep(LANGUAGE_CHECK_PAUSE)
    language, question = REFUSAL_LANGUAGE_TEST
    try:
        result = answer_question(question, model, store, client=client)
        refusal = " ".join(result["answer"].split())
        in_language = answer_language_matches(language, refusal)
        kept_english_sentence = refusal == NOT_FOUND_ANSWER
        passed = in_language and not kept_english_sentence
        failures += 0 if passed else 1
        print(f"  {language} - asked: {question}")
        print(f"    answered in: {detect_language(refusal)}")
        print(f"    answer:      {refusal[:300]}")
        print(f"    {'PASS' if in_language else 'FAIL'}  the refusal is in the question's language")
        print(f"    {'PASS' if not kept_english_sentence else 'FAIL'}  no English sentence in the middle of it")
        if result.get("refusal_error"):
            print(f"    note: fell back to English - {result['refusal_error'].splitlines()[0]}")
    except LLMError as error:
        failures += 1
        print(f"  FAIL  {language}: {error}")

    print("\nVerification:")
    print(f"  Every check passed: {failures == 0}")
    if failures:
        print(f"\n{failures} check(s) failed. Read the output above.")
        return 1
    return 0


def main(argv: list[str] | None = None) -> None:
    """Answer the demo questions (or one of your own) and verify the output."""
    argv = sys.argv[1:] if argv is None else argv

    if "--languages" in argv:
        raise SystemExit(run_language_checks())

    custom_question = " ".join(argument for argument in argv if not argument.startswith("--")).strip()

    load_environment()
    print(f"Store: {STORE_DIR}")
    print(f"Settings: top {TOP_K} chunks, minimum score {MIN_SCORE}, "
          f"keyword bonus up to {KEYWORD_BONUS}, citations required\n")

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
