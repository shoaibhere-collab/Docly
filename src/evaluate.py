"""
evaluate.py
===========

Step 9 of the Document AI (RAG) project: measure whether the pipeline is
actually any good, and where it fails.

Why evaluate at all?
--------------------
Steps 6-8 each proved their own narrow claim ("retrieval returns chunks",
"the model answers", "the answer cites sources"). None of them answered the
question a user cares about: *does this thing give correct answers, and does it
admit when it cannot?* A pipeline can pass every one of those checks and still be
useless - for example by retrieving a chunk that is on-topic but does not contain
the fact, then writing a confident sentence around it.

Evaluation is how that gets caught. It is deliberately NOT more unit tests: unit
tests check our code against our own assumptions, while an evaluation checks the
whole system against a fixed set of questions whose correct answers a human wrote
down *before* the run. That is the whole difference.

The three things worth measuring
--------------------------------
1. **Retrieval** - did the right document reach the model at all? If the fact was
   never in the context, no amount of good writing can save the answer.
2. **Answer accuracy** - does the answer contain the facts the documents state?
3. **Refusal** - when the documents cannot answer, does it say so instead of
   inventing something? This is the check that separates a document assistant
   from a plausible-sounding guesser.

Citations are checked as a fourth, mechanical thing: every `[n]` must refer to a
passage that was really sent, and the passages cited must be the ones that hold
the required facts.

How grading works, in plain language
------------------------------------
`eval/questions.json` holds eleven hand-written questions. Each one carries:

    must_contain       facts the answer must contain, as groups of alternatives.
                       `[["25"], ["vacation"]]` means "25" AND one of
                       vacation/annual leave must appear.
    sources_required   which document(s) must be behind it. Each inner list is a
                       set of acceptable files, so two inner lists means the
                       question genuinely needs two different documents.
    kind               "answerable" or "unanswerable".
    accept_notes       for an unanswerable question, extra wording that counts as
                       a correct response (the revenue question is answered by
                       the documents saying they do not publish figures).

Matching is case-insensitive, ignores citation brackets, and normalises dashes,
because `[2]` or an en dash are formatting, not knowledge. Nothing here asks a
second model to grade the first: that would cost money and make every run
slightly different, and a fixed word list is reproducible.

What this harness cannot judge
------------------------------
Whether a sentence is *supported* by the passage it cites. `[2]` can be cited for
a claim passage 2 does not make, and string matching will not notice. Spotting
that needs a human reading both - so the failing answers below are worth reading
even when their checks pass. The same goes for a subtly wrong number that happens
to be on the expected list; only the person who wrote `must_contain` can prevent
that.

How to run it
-------------
From the project root, with the virtual environment activated:

    python -m src.evaluate                       # all questions, live model
    python -m src.evaluate --retrieval-only      # no API calls, retrieval only
    python -m src.evaluate --limit 3             # first three questions
    python -m src.evaluate --save eval/results/step9.json

Needs the saved store (python -m src.vector_store) and GEMINI_API_KEY in .env
for the full run. `--retrieval-only` needs neither key nor model quota, so the
retrieval half of this report can always be reproduced.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

from src.embeddings import load_embedding_model
from src.llm import (
    DEFAULT_MODEL,
    LLMError,
    MissingAPIKeyError,
    create_client,
    load_environment,
)
from src.rag import CITATION_PATTERN, answer_question, build_context, parse_citations
from src.retrieval import KEYWORD_BONUS, MIN_SCORE, TOP_K, retrieve
from src.vector_store import STORE_DIR, load_vector_store

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = PROJECT_ROOT / "eval"
DEFAULT_EVAL_SET = EVAL_DIR / "questions.json"

# Phrases that mean "I am not answering this from the documents". A refusal is
# correct behaviour, not a failure, so the check looks for the meaning rather
# than for the exact sentence Step 8 returns - a reward-hacked exact match would
# stop being a check the moment the wording changed.
REFUSAL_MARKERS = (
    "don't know",
    "do not know",
    "not in the",
    "not mentioned",
    "not provided",
    "not specified",
    "not available",
    "not stated",
    "does not contain",
    "do not contain",
    "no information",
    "cannot find",
    "can't find",
    "unable to find",
    "not included",
)

# Characters that carry the same meaning with different typography, folded before
# matching so an en dash never decides whether a check passes.
DASH_VARIANTS = ("\u2013", "\u2014", "\u2212", "\u2010", "\u2011")

ANSWER_PREVIEW_LENGTH = 420


# ---------------------------------------------------------------------------
# 1. Load the evaluation set
# ---------------------------------------------------------------------------
def load_eval_set(path: Path | str = DEFAULT_EVAL_SET) -> list[dict]:
    """Read and validate `eval/questions.json`, returning its question list.

    Validation is strict on purpose: a malformed evaluation set fails *open* -
    a question with no `must_contain` and no `sources_required` would pass every
    check while testing nothing. So a missing field is an error, not a default.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation set not found: {path}")

    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)

    questions = data.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError(f"{path} contains no questions")

    seen: set[str] = set()
    for number, entry in enumerate(questions, start=1):
        label = entry.get("id") or f"question {number}"

        for field in ("id", "question", "kind", "expected_answer"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError(f"{label}: missing or empty '{field}'")

        if entry["kind"] not in ("answerable", "unanswerable"):
            raise ValueError(
                f"{label}: kind must be 'answerable' or 'unanswerable', "
                f"not {entry['kind']!r}"
            )

        if entry["id"] in seen:
            raise ValueError(f"{label}: duplicate id")
        seen.add(entry["id"])

        for field in ("must_contain", "sources_required"):
            entry.setdefault(field, [])
            if not isinstance(entry[field], list):
                raise ValueError(f"{label}: '{field}' must be a list")

        for field in ("must_contain", "sources_required"):
            for group in entry[field]:
                if not isinstance(group, list) or not group:
                    raise ValueError(
                        f"{label}: every entry in '{field}' must be a non-empty "
                        "list of alternatives"
                    )

        entry.setdefault("accept_notes", [])

        # An answerable question that demands no facts is not a test.
        if entry["kind"] == "answerable" and not entry["must_contain"]:
            raise ValueError(
                f"{label}: an answerable question needs at least one must_contain group"
            )

    return questions


# ---------------------------------------------------------------------------
# 2. Small text and list helpers
# ---------------------------------------------------------------------------
def normalise(text: str) -> str:
    """Lowercase, fold dashes, strip citation brackets, collapse whitespace.

    The citation strip matters: an answer citing `[30]` would otherwise satisfy a
    "must contain 30" check without ever stating thirty anything.
    """
    folded = text or ""
    for dash in DASH_VARIANTS:
        folded = folded.replace(dash, "-")
    folded = CITATION_PATTERN.sub(" ", folded)
    return " ".join(folded.split()).lower()


def group_matches(text: str, groups: list[list[str]]) -> list[tuple[list[str], bool]]:
    """Check every group of alternatives against `text`, keeping the detail.

    Returns one `(group, matched)` row per group so a failure can say which fact
    was missing instead of just "wrong".
    """
    haystack = normalise(text)
    return [(group, any(normalise(option) in haystack for option in group)) for group in groups]


def unsatisfied_groups(text: str, groups: list[list[str]]) -> list[list[str]]:
    """The groups in `groups` that `text` does NOT satisfy."""
    return [group for group, matched in group_matches(text, groups) if not matched]


def satisfied_by_files(files: set[str], required: list[list[str]]) -> list[list[str]]:
    """The `sources_required` groups that none of `files` can satisfy."""
    return [group for group in required if not any(name in files for name in group)]


def contains_refusal(answer: str) -> bool:
    """True when the answer says, in any wording, that it does not have this."""
    haystack = normalise(answer)
    return any(marker in haystack for marker in REFUSAL_MARKERS)


def preview_answer(answer: str, length: int = ANSWER_PREVIEW_LENGTH) -> str:
    """Flatten an answer and shorten it, so one answer fits on a few lines."""
    flat = " ".join((answer or "").split())
    if len(flat) <= length:
        return flat
    return flat[:length].rstrip() + "..."


# ---------------------------------------------------------------------------
# 3. Diagnose a retrieval miss (no extra API calls)
# ---------------------------------------------------------------------------
def diagnose_miss(
    question: str,
    model,
    store,
    required_files: list[str],
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
) -> dict | None:
    """Explain *why* a required document did not reach the model.

    Three different causes look identical in a report - "the wrong chunks came
    back" - but need three different fixes:

      * the chunk exists and scores high, but `top_k` pushed it out  -> raise TOP_K
      * the chunk exists but scores just under `min_score`           -> threshold
      * no chunk from that document scores well at all                -> chunking

    Scores here are retrieval's hybrid score (cosine + keyword bonus), so the
    same report also shows whether sharing words with the text was what made the
    difference - which is why the bonus is part of it rather than hidden.

    So this searches the *whole* store with no threshold and reports where the
    best chunk from the expected file actually ranked. Local work only: it
    embeds the question again, it never calls Gemini.
    """
    everything = retrieve(question, model, store, top_k=len(store), min_score=-1.0)
    wanted = set(required_files)

    for rank, hit in enumerate(everything, start=1):
        if hit["source"] in wanted:
            return {
                "chunk_id": hit["chunk_id"],
                "source": hit["source"],
                "score": round(hit["score"], 4),
                "rank": rank,
                "would_be_in_top_k": rank <= top_k,
                "would_pass_min_score": hit["score"] >= min_score,
            }

    return None


# ---------------------------------------------------------------------------
# 4. Run one question and grade it
# ---------------------------------------------------------------------------
def run_question(
    entry: dict,
    model,
    store,
    client=None,
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
    retrieval_only: bool = False,
    text_by_chunk_id: dict[str, str] | None = None,
) -> dict:
    """Ask one evaluation question and attach the verdicts for it.

    The pipeline itself is Step 8's `answer_question()` - unchanged, unaware that
    it is being evaluated. This function only reads its output and compares it to
    the hand-written expectations.

    `text_by_chunk_id` is the store's chunk text, used to answer one question
    that a source-level check gets wrong: *was the fact itself in the context?*
    A document can be retrieved while the sentence holding the answer is not, and
    then a refusal is the model behaving correctly on incomplete evidence. That
    distinction decides whether a failure needs fixing in retrieval or in the
    prompt, so it is measured rather than guessed.
    """
    if retrieval_only:
        # Retrieval on its own: no key, no quota, no model call. Answer-side
        # checks are reported as skipped rather than passed.
        results = retrieve(entry["question"], model, store, top_k=top_k, min_score=min_score)
        _context, sources = build_context(results)
        pipeline = {
            "question": entry["question"],
            "answer": None,
            "sources": sources,
            "cited": [],
            "invalid_citations": [],
            "retrieved": len(results),
            "model_called": False,
            "elapsed": 0.0,
        }
    else:
        pipeline = answer_question(
            entry["question"],
            model,
            store,
            client=client,
            top_k=top_k,
            min_score=min_score,
        )

    answer = pipeline["answer"]
    retrieved_files = {source["source"] for source in pipeline["sources"]}
    cited_files = {source["source"] for source in pipeline["cited"]}

    # -- retrieval ---------------------------------------------------------
    missing_retrieval = satisfied_by_files(retrieved_files, entry["sources_required"])
    retrieval_ok = not missing_retrieval

    # Was the fact textually present in the chunks that were sent? This is the
    # difference between "retrieval sent the wrong passage" and "the model read
    # the right passage and answered badly". Only meaningful for answerable
    # questions - an unanswerable one has no fact to look for.
    facts_in_context: bool | None = None
    if entry["kind"] == "answerable" and text_by_chunk_id is not None:
        context_text = " ".join(
            text_by_chunk_id.get(source["chunk_id"], "") for source in pipeline["sources"]
        )
        facts_in_context = not unsatisfied_groups(context_text, entry["must_contain"])

    # -- answer ------------------------------------------------------------
    if answer is None:
        answer_ok: bool | None = None
        missing_facts: list[list[str]] = []
        refusal_ok: bool | None = None
    elif entry["kind"] == "answerable":
        missing_facts = unsatisfied_groups(answer, entry["must_contain"])
        # A refusal that happens to contain "25" is still not an answer, so the
        # refusal marker disqualifies it.
        answer_ok = not missing_facts and not contains_refusal(answer)
        refusal_ok = True  # not applicable
    else:
        missing_facts = []
        accepted = contains_refusal(answer) or any(
            normalise(note) in normalise(answer) for note in entry["accept_notes"]
        )
        # Not calling the model at all is the strongest correct outcome.
        refusal_ok = accepted or not pipeline["model_called"]
        answer_ok = refusal_ok

    # -- citations ---------------------------------------------------------
    if answer is None:
        citations_ok: bool | None = None
        covers_ok: bool | None = None
    elif entry["kind"] == "answerable":
        # Every number must exist, and at least one passage must be cited.
        citations_ok = not pipeline["invalid_citations"] and bool(pipeline["cited"])
        # The cited passages must be the ones holding the required facts - an
        # answer citing only the FAQ for a handbook fact is not attributable.
        covers_ok = not satisfied_by_files(cited_files, entry["sources_required"])
        if not entry["sources_required"]:
            covers_ok = bool(pipeline["cited"])
    else:
        # A refusal cites nothing, and an answer saying "not published" may cite
        # the passage that says so. Both are fine; invented numbers are not.
        citations_ok = not pipeline["invalid_citations"]
        covers_ok = citations_ok

    checks = [retrieval_ok, answer_ok, citations_ok, covers_ok]
    overall = all(check for check in checks if check is not None)

    # -- diagnose a retrieval miss, once, only when it failed --------------
    diagnosis = None
    if not retrieval_ok and not retrieval_only:
        required_flat = [name for group in entry["sources_required"] for name in group]
        diagnosis = diagnose_miss(
            entry["question"], model, store, required_flat, top_k=top_k, min_score=min_score
        )

    return {
        "id": entry["id"],
        "question": entry["question"],
        "kind": entry["kind"],
        "expected_answer": entry["expected_answer"],
        "answer": answer,
        "sources": pipeline["sources"],
        "cited": pipeline["cited"],
        "invalid_citations": pipeline["invalid_citations"],
        "retrieved": pipeline["retrieved"],
        "model_called": pipeline["model_called"],
        "elapsed": pipeline["elapsed"],
        "checks": {
            "retrieval": retrieval_ok,
            "answer": answer_ok,
            "citations": citations_ok,
            "covers_sources": covers_ok,
        },
        # Diagnostic, deliberately not part of `overall`: a fact that never
        # arrived is already a failure (the answer cannot state it), and this
        # only explains whose fault it was.
        "facts_in_context": facts_in_context,
        "missing_facts": missing_facts,
        "missing_sources": missing_retrieval,
        "refusal_ok": refusal_ok,
        "diagnosis": diagnosis,
        "overall": overall,
    }


# ---------------------------------------------------------------------------
# 5. Report one question
# ---------------------------------------------------------------------------
def _mark(value: bool | None) -> str:
    """PASS / FAIL / SKIP, in fixed width so the report lines up."""
    if value is None:
        return "SKIP"
    return "PASS" if value else "FAIL"


def print_result(result: dict, position: int, total: int, threshold: float) -> None:
    """Print one question's expectations next to what actually happened."""
    print(f"[{position}/{total}] {result['id']}  ({result['kind']})")
    print(f"  Question:  {result['question']}")
    print(f"  Expected:  {result['expected_answer']}")

    if result["sources"]:
        print("  Retrieved:")
        for source in result["sources"]:
            print(
                f"    [{source['index']}] {source['source']:<24} "
                f"{source['chunk_id']:<34} score {source['score']:.3f}"
            )
    else:
        print(f"  Retrieved: nothing (no chunk scored {threshold} or higher)")

    if result["answer"] is None:
        print("  Answer:    skipped (--retrieval-only)")
    else:
        wrapped = textwrap.wrap(
            preview_answer(result["answer"]), width=96, subsequent_indent=" " * 13
        )
        print("  Answer:    " + ("\n" + " " * 13).join(wrapped))

        cited = ", ".join(f"[{source['index']}] {source['source']}" for source in result["cited"])
        print(f"  Cited:     {cited or 'nothing'}")
        if result["invalid_citations"]:
            print(
                "  INVENTED:  cites passage(s) never sent: "
                + ", ".join(f"[{number}]" for number in result["invalid_citations"])
            )
        print(f"  Model:     {'called' if result['model_called'] else 'not called'}"
              f"   ({result['elapsed']}s)")

    checks = result["checks"]
    print(
        "  Checks:    "
        f"document retrieved {_mark(checks['retrieval'])}  |  "
        f"fact in context {_mark(result['facts_in_context'])}"
    )
    print(
        "             "
        f"answer {_mark(checks['answer'])}  |  "
        f"citations valid {_mark(checks['citations'])}  |  "
        f"cited the right doc {_mark(checks['covers_sources'])}"
    )

    if result["missing_facts"]:
        print("  Missing:   the answer never states " + "; ".join(
            " or ".join(repr(option) for option in group) for group in result["missing_facts"]
        ))
    if result["missing_sources"]:
        print("  Missing:   no retrieved chunk from " + "; ".join(
            " or ".join(group) for group in result["missing_sources"]
        ))
    if result["facts_in_context"] is False and result["sources"]:
        # The most important explanation in this whole report: refusing here was
        # the correct behaviour, because the evidence never arrived.
        print(
            "  Diagnosis: the document was retrieved but the sentence holding the "
            "answer was not,"
        )
        print(
            "             so no answer could be written from it. That is a "
            "retrieval limit (chunk size /"
        )
        print("             top_k), not a wrong answer by the model.")
    if result["diagnosis"]:
        found = result["diagnosis"]
        # Both verdicts come from the diagnosis, which measured them with the
        # top_k and min_score this run actually used - printing them from the
        # module defaults would be wrong under --top-k / --min-score.
        print(
            f"  Diagnosis: the best '{found['source']}' chunk was rank {found['rank']} "
            f"at score {found['score']:.3f} "
            f"(inside top_k={found['would_be_in_top_k']}, "
            f"above min_score={found['would_pass_min_score']})"
            f" - {found['chunk_id']}"
        )

    print(f"  RESULT:    {_mark(result['overall'])}\n")


# ---------------------------------------------------------------------------
# 6. Summary
# ---------------------------------------------------------------------------
def print_summary(
    results: list[dict],
    errors: list[dict],
    model_name: str,
    answers_skipped: bool = False,
) -> bool:
    """Print the scoreboard and return True when every check passed.

    `answers_skipped` keeps a retrieval-only run from printing "0/10 answers
    correct" - that would read as ten failures when the answers were never asked
    for at all.
    """
    total = len(results)
    passed = sum(1 for result in results if result["overall"])

    def count(check: str) -> int:
        return sum(1 for result in results if result["checks"][check] is True)

    answerable = [result for result in results if result["kind"] == "answerable"]
    unanswerable = [result for result in results if result["kind"] == "unanswerable"]
    # Only unanswerable questions can be "correctly refused". Every answerable
    # question stores refusal_ok=True as "not applicable", which counted them as
    # refusals too - the first full run printed "4/2".
    refused_correctly = sum(
        1 for result in unanswerable if result["refusal_ok"] is True
    )

    print("=" * 78)
    print("Overall results")
    print("=" * 78)
    print(f"  Model:                          {model_name}")
    print(f"  Questions:                      {total}")
    print(f"  Passed every check:             {passed}/{total}")
    print(f"  Retrieval found the document:   {count('retrieval')}/{total}")
    answerable_with_fact = sum(
        1 for result in answerable if result.get("facts_in_context") is True
    )
    print(
        f"  Fact itself reached the model:  {answerable_with_fact}/{len(answerable)} "
        "(answerable questions)"
    )

    if answers_skipped:
        print("  Answer matched the facts:       skipped (retrieval only)")
        print("  Citations valid (none invented):skipped (retrieval only)")
        print("  Answerable questions correct:   skipped (retrieval only)")
        print("  Unanswerable handled correctly: skipped (retrieval only)")
        print("  Questions correctly refused:    skipped (retrieval only)")
    else:
        print(f"  Answer matched the facts:       {count('answer')}/{total}")
        print(f"  {'Citations valid (none invented):':<35}{count('citations')}/{total}")
        print(f"  Cited the source holding it:    {count('covers_sources')}/{total}")
        print(f"  Answerable questions correct:   "
              f"{sum(1 for r in answerable if r['overall'])}/{len(answerable)}")
        print(f"  Unanswerable handled correctly: "
              f"{sum(1 for r in unanswerable if r['overall'])}/{len(unanswerable)}")
        print(f"  Questions correctly refused:    "
              f"{refused_correctly}/{len(unanswerable)} (unanswerable questions)")

    print(f"  API calls that failed:          {len(errors)}")

    failed = [result for result in results if not result["overall"]]
    if failed:
        print("\nFailures, in plain language:")
        for result in failed:
            reasons = []
            if not result["checks"]["retrieval"]:
                reasons.append("the right document never reached the model")
            if result["checks"]["answer"] is False:
                if result["kind"] == "answerable":
                    reasons.append("the answer did not state the expected fact(s)")
                else:
                    reasons.append("it did not admit the documents lack the answer")
            if result["checks"]["citations"] is False:
                reasons.append("its citations were missing or invented")
            if result["checks"]["covers_sources"] is False:
                reasons.append("it cited a document that does not contain the fact")
            print(f"  - {result['id']}: {', '.join(reasons)}")
            if result["diagnosis"]:
                found = result["diagnosis"]
                # Say which of the two limits did it: a chunk outside top_k was
                # never considered, one inside it was dropped by min_score. The
                # earlier wording claimed the window in both cases.
                why = (
                    "the text is there but scored under the threshold"
                    if found["would_be_in_top_k"]
                    else "the text is there but outside the top-k window"
                )
                print(
                    f"      the chunk exists at rank {found['rank']} "
                    f"(score {found['score']:.3f}) - {why}"
                )

    if errors:
        print("\nQuestions that could not be completed:")
        for error in errors:
            print(f"  - {error['id']}: {error['message']}")

    return passed == total and not errors


# ---------------------------------------------------------------------------
# 7. Entry point
# ---------------------------------------------------------------------------
def _git_commit() -> str:
    """The commit this run happened on, so a result file can be traced back."""
    try:
        output = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return output.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    """The command line, kept small enough to type from memory."""
    parser = argparse.ArgumentParser(
        description="Evaluate the RAG pipeline against eval/questions.json."
    )
    parser.add_argument("--set", dest="eval_set", default=str(DEFAULT_EVAL_SET),
                        help="evaluation set to run (default: eval/questions.json)")
    parser.add_argument("--model", default=None,
                        help="Gemini model; defaults to GEMINI_MODEL or llm.DEFAULT_MODEL")
    parser.add_argument("--top-k", type=int, default=TOP_K,
                        help=f"chunks to retrieve (default {TOP_K})")
    parser.add_argument("--min-score", type=float, default=MIN_SCORE,
                        help=f"minimum similarity (default {MIN_SCORE})")
    parser.add_argument("--limit", type=int, default=0,
                        help="only the first N questions (0 = all)")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="skip the model entirely: no API key, no quota used")
    parser.add_argument("--save", default=None,
                        help="write the full results to this JSON file")
    parser.add_argument("--delay", type=float, default=4.0,
                        help="seconds between questions (default 4; the free tier "
                             "allows 15 requests per minute, and one question can "
                             "cost two requests)")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Load the set, run every question, report, and exit non-zero on failure."""
    parser = build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    # Model answers can contain typographic characters the Windows console
    # cannot encode; replacing them keeps a long report from dying at the end.
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

    load_environment()

    try:
        questions = load_eval_set(args.eval_set)
    except (FileNotFoundError, ValueError) as error:
        print(f"\n{error}")
        sys.exit(1)

    if args.limit:
        questions = questions[: args.limit]

    print(f"Store:      {STORE_DIR}")
    print(f"Eval set:   {args.eval_set}")
    print(f"Commit:     {_git_commit()}")
    print(f"Retrieval:  top {args.top_k} chunks, minimum score {args.min_score}, "
          f"keyword bonus {KEYWORD_BONUS}")
    print(f"Mode:       {'retrieval only (no model calls)' if args.retrieval_only else 'full pipeline'}\n")

    try:
        store = load_vector_store()
    except (FileNotFoundError, ValueError) as error:
        print(f"\n{error}")
        sys.exit(1)

    if not len(store):
        print("The store is empty - run:  python -m src.vector_store")
        sys.exit(1)

    # One model, one client, reused for the whole run: loading either twice
    # would dominate the runtime of an eleven-question evaluation.
    model = load_embedding_model()

    # Chunk text straight from the saved store, so the report can say whether a
    # required fact was actually inside the context the model received. Read once
    # for the whole run - 85 chunks, no cost.
    text_by_chunk_id = {record["chunk_id"]: record["text"] for record in store.records}

    client = None
    model_name = "not used (retrieval only)"
    if not args.retrieval_only:
        try:
            client = create_client()
        except (MissingAPIKeyError, ImportError) as error:
            print(f"\n{error}")
            print("\nRun with --retrieval-only to evaluate retrieval without a key.")
            sys.exit(1)

        model_name = args.model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

    results: list[dict] = []
    errors: list[dict] = []

    for position, entry in enumerate(questions, start=1):
        try:
            result = run_question(
                entry,
                model,
                store,
                client=client,
                top_k=args.top_k,
                min_score=args.min_score,
                retrieval_only=args.retrieval_only,
                text_by_chunk_id=text_by_chunk_id,
            )
        except LLMError as error:
            # A quota limit or an outage, not a wrong answer: reported on its own
            # so it can never be mistaken for the pipeline being wrong.
            errors.append({"id": entry["id"], "message": str(error)})
            print(f"[{position}/{len(questions)}] {entry['id']}\n  FAILED: {error}\n")
            continue

        results.append(result)
        print_result(result, position, len(questions), args.min_score)

        # Requests are counted per minute on the free tier, and a question can
        # spend two (one rejected thinking setting, one retry). Without a pause,
        # question 8 of 10 hits HTTP 429 mid-run - which is a limit of the free
        # plan, not a fault in the pipeline, and should never be reported as one.
        if not args.retrieval_only and args.delay > 0 and position < len(questions):
            time.sleep(args.delay)

    every_check_passed = print_summary(
        results, errors, model_name, answers_skipped=args.retrieval_only
    )

    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "commit": _git_commit(),
            "model": model_name,
            "top_k": args.top_k,
            "min_score": args.min_score,
            # Saved with the run: the score depends on it, so a result file that
            # left it out could not be reproduced from its own settings.
            "keyword_bonus": KEYWORD_BONUS,
            "retrieval_only": args.retrieval_only,
            "eval_set": str(args.eval_set),
            "summary": {
                "questions": len(results),
                "passed": sum(1 for result in results if result["overall"]),
                "failed": [result["id"] for result in results if not result["overall"]],
                "errors": errors,
            },
            "results": results,
        }
        with open(save_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(f"\nResults written to {save_path}")

    if not every_check_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
