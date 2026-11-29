"""
llm.py
======

Step 7 of the Document AI (RAG) project: talk to Google's Gemini model.

Where this fits
---------------
Steps 2-6 built a retrieval pipeline that turns a question into a handful of
relevant, cited chunks. Chunks are not an answer - they are raw material. This
step is the part that reads those chunks and writes a sentence or two of human
prose. It stays deliberately standalone: `generate_response()` takes any text,
so the wiring to retrieval lives in `src/rag.py` (Step 8), not here.

What is an LLM, in one paragraph?
---------------------------------
A large language model is a program trained on an enormous amount of text to
predict what should come next. Given a prompt, it produces a completion. It has
no database inside it and no idea what is in *your* documents - which is exactly
why RAG exists: we find the relevant text first, paste it into the prompt, and
ask the model to answer only from that. The model writes; retrieval supplies the
facts.

Why Gemini?
-----------
It has a generous free tier, a simple HTTP API, and a Flash model that answers in
about a second on text this short. "Flash" is Google's fast/cheap tier; the Pro
models are slower and pricier. For a support bot answering from a few paragraphs,
Flash is the right tool.

Which SDK?
----------
`google-genai` - Google's official, current Python SDK. The older
`google-generativeai` package is the legacy one and is not used here.

What is retried, and what is not
--------------------------------
This is the one design decision in this file worth reading twice.

A retry is a bet that the same request might succeed if sent again. That bet is
only reasonable for failures that are *outside our code*:

  * a network failure (Wi-Fi dropped, DNS, timeout, TLS reset);
  * a temporary status from Google (429 rate limit, 500/502/503/504).

A bug *inside our code* - a wrong argument type, a misspelled attribute, a None
where a string belongs - will fail identically every single time. Retrying it
three times with a sleep in between does not fix it: it hides it. Worse, if the
retry handler catches every exception and then prints "check your internet
connection", a real bug is reported as a network problem, and the actual error
message and traceback are thrown away. The bug then looks like an outage, and
the person debugging it goes looking in the wrong place.

So `generate_response()` catches **only** the two families above (see
`_transport_error_types()`). Anything else is deliberately not caught: Python's
own traceback names the file and line, which is exactly what is needed to fix
it. `_check_error_policy()` proves this with fake clients and no network access,
and its result is printed by `python -m src.llm --check`.

Keeping the key secret
----------------------
An API key is a password that spends your money. The rules this file follows:

  * the key lives in `.env` (or a real environment variable), never in code;
  * `.env` is already listed in `.gitignore`, so it is never committed;
  * the key is never printed - not even partially. The report shows only
    whether it was found and how many characters it has;
  * if the SDK ever repeats the key in an error message, it is redacted before
    that message is shown.

How to run it
-------------
From the project root, with the virtual environment activated:

    python -m src.llm           # error-policy check, then two calls to Gemini
    python -m src.llm --check   # error-policy check only, no network call
"""

from __future__ import annotations

import importlib
import os
import re
import sys
import time
import unicodedata
from collections.abc import Iterator
from pathlib import Path

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# The environment variable Gemini's SDK and its documentation both use.
API_KEY_ENV_VAR = "GEMINI_API_KEY"

# Where the key is expected to live during development.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

# Fast, cost-efficient Flash tier. Model names change over time, so this can be
# overridden without editing code:  GEMINI_MODEL=gemini-3.5-flash-lite
#
# Why 3.5 Flash and not the newest 3.8 Flash: measured on this account,
# gemini-3.8-flash returned 504 DEADLINE_EXCEEDED twice (and 503 high demand),
# while gemini-3.5-flash answered in 1.4s and gemini-3.5-flash-lite in 0.8s.
# A model that answers is worth more than a newer model that times out. Both
# remain one environment variable away.
DEFAULT_MODEL = "gemini-3.5-flash"

# Transient failures are retried a few times before giving up: rate limits and
# capacity spikes are temporary conditions on Google's side, and one retry can
# turn a failed run into a slow one.
#
# These retries apply ONLY to network failures and the status codes below. A bug
# in our code is never retried - see "What is retried, and what is not" above.
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}

# 0.0-1.0. Low temperature = literal, repeatable answers - what a support bot
# answering from documents wants. Raise it only for creative writing.
TEMPERATURE = 0.2

# A cap so a runaway reply cannot cost more than expected. With thinking turned
# off below, all of it is available to the answer itself.
MAX_OUTPUT_TOKENS = 512

# How much hidden "thinking" the model may do before it starts answering.
#
# Measured on this account with gemini-3.5-flash: at the default setting the model
# spent 487 of a 512-token output budget on reasoning nobody sees and returned a
# 107-character answer cut off mid-sentence (finish_reason MAX_TOKENS). Raising
# the budget did not help - the thinking grew with it (979 of 1024). With thinking
# disabled the same prompt finishes cleanly (STOP, 115 answer tokens).
#
# Reading four numbered paragraphs and quoting them is not a reasoning task, so
# the reasoning budget is 0 here: faster, cheaper, and complete answers.
#
# Not every model accepts this: gemini-3.5-flash-lite answers it with 400
# INVALID_ARGUMENT. `generate_response` therefore drops the setting and retries
# once when a model refuses it, so switching model never breaks the pipeline.
# Set to None to leave the model's own default alone.
THINKING_BUDGET = 0

# How long to wait for the network before giving up (seconds).
TIMEOUT_MS = 60_000


class MissingAPIKeyError(RuntimeError):
    """Raised when no Gemini API key can be found."""


class LLMError(RuntimeError):
    """Raised for any failure while talking to Gemini, with a readable reason.

    Only used for failures that are *not* our own bug: a rejected key, an
    unavailable model, a rate limit, or a network that is down. A mistake in our
    own code is allowed to raise its own exception, so the traceback stays
    useful.
    """


# ---------------------------------------------------------------------------
# 1. Configuration: find the key without ever revealing it
# ---------------------------------------------------------------------------
def load_environment(env_file: Path | str = ENV_FILE) -> bool:
    """Load variables from `.env` into the environment, if the file exists.

    This is what makes `GEMINI_API_KEY=...` in a local file behave like a real
    environment variable. Variables already set in the real environment win, so a
    value exported in your shell is never silently overwritten by a file.

    Returns True if a `.env` file was found and read.
    """
    env_path = Path(env_file)
    if not env_path.exists():
        return False

    # Imported here so a missing package gives one clear message instead of a
    # wall of import errors at the top of the file.
    from dotenv import load_dotenv

    load_dotenv(env_path, override=False)
    return True


def get_api_key(env_var: str = API_KEY_ENV_VAR) -> str:
    """Return the API key from the environment, or raise a helpful error.

    The value is returned for use and never logged. Note the error message says
    what to do, not what was found.
    """
    key = os.environ.get(env_var, "").strip()

    if not key:
        raise MissingAPIKeyError(
            f"No Gemini API key found in the environment variable {env_var}.\n"
            "\n"
            "To fix this:\n"
            f"  1. Create a file named .env in the project folder ({PROJECT_ROOT})\n"
            f"  2. Add one line:  {env_var}=your-key-here\n"
            "  3. Get a free key at https://aistudio.google.com/apikey\n"
            "\n"
            "Do not put the key in source code, and do not paste it into a chat."
        )

    return key


def describe_api_key(api_key: str, env_var: str = API_KEY_ENV_VAR) -> str:
    """Describe the key safely: where it came from and how long it is.

    Length and presence are not secret; the characters are. This is what the
    report prints so you can confirm the right key loaded without it being shown.
    """
    return f"loaded from {env_var} ({len(api_key)} characters, value hidden)"


def redact(text: str, secret: str) -> str:
    """Remove `secret` from `text` before it is shown or logged.

    Defensive: SDKs generally do not echo keys, but one line here means a future
    error message cannot leak one either.
    """
    if secret and secret in text:
        return text.replace(secret, "***REDACTED***")
    return text


# ---------------------------------------------------------------------------
# 2. Client creation (reusable, so the connection is built once)
# ---------------------------------------------------------------------------
def _require_genai():
    """Import the SDK once, with an actionable message if it is missing.

    Both the client and the generator need it, so the import (and its friendly
    failure) lives in one place. Without this, a missing package inside
    `generate_response()` would raise a bare ImportError and look like a crash.
    """
    try:
        from google import genai
        from google.genai import errors as genai_errors
        from google.genai import types
    except ImportError as error:
        raise ImportError(
            "google-genai is not installed in this environment.\n"
            "Install it with:\n"
            "    python -m pip install --only-binary=:all: google-genai"
        ) from error

    return genai, genai_errors, types


def create_client(api_key: str | None = None):
    """Create and return a Gemini client.

    Building a client is cheap and does no network work; the first real request
    is what connects. Create one per program (not per request) so the underlying
    HTTP connection pool is reused.

    `api_key` is optional: pass one explicitly in tests, or omit it to read the
    key from the environment.
    """
    genai, _genai_errors, _types = _require_genai()

    key = api_key if api_key is not None else get_api_key()

    return genai.Client(
        api_key=key,
        # A timeout stops a stalled connection hanging the whole program.
        #
        # No `retry_options` here on purpose: retrying is handled one level up in
        # `generate_response()`, and two independent retry layers would multiply
        # (3 x 3 = 9 requests) every time Google hiccups.
        http_options={"timeout": TIMEOUT_MS},
    )


# ---------------------------------------------------------------------------
# 3. Prompt building
# ---------------------------------------------------------------------------
# How much of the conversation the prompt may see: the last four turns (two
# question/answer pairs), each trimmed to a line. Enough for "it" and "the second
# one" to resolve, short enough not to crowd the retrieved passages.
PROMPT_HISTORY_TURNS = 4
PROMPT_HISTORY_CHARS = 280


# ---------------------------------------------------------------------------
# 3a. Which language was the question asked in?
# ---------------------------------------------------------------------------
# The user never picks a language, so it is read off the question itself. Two
# signals are enough, and together they cover the languages people actually type
# here: the Unicode script a letter belongs to, and - for Latin letters, which
# carry no such signal - a small vocabulary of Roman Urdu function words.
#
# Script first, because it is nearly free and nearly perfect: a Devanagari letter
# is Hindi, a Hangul syllable is Korean, and no word list is involved. The one
# ambiguous script is Arabic, which several languages share; Urdu is recognised
# inside it by the letters it added (retroflex t/d/r, the final heh, the noon
# ghunna) and by a handful of function words.
#
# This is deliberately not a language model call. Detection happens on every
# question, including refusals that cost no request, and a second API call per
# question would double latency on a 15-requests-per-minute free tier for a
# decision that is a string comparison.
SCRIPT_FAMILIES: tuple[tuple[str, str, str], ...] = (
    ("DEVANAGARI", "Hindi", "Devanagari"),
    ("BENGALI", "Bengali", "Bengali"),
    ("GURMUKHI", "Punjabi", "Gurmukhi"),
    ("GUJARATI", "Gujarati", "Gujarati"),
    ("TAMIL", "Tamil", "Tamil"),
    ("TELUGU", "Telugu", "Telugu"),
    ("KANNADA", "Kannada", "Kannada"),
    ("MALAYALAM", "Malayalam", "Malayalam"),
    ("HEBREW", "Hebrew", "Hebrew"),
    ("GREEK", "Greek", "Greek"),
    ("CYRILLIC", "Russian", "Cyrillic"),
    ("THAI", "Thai", "Thai"),
    ("HANGUL", "Korean", "Hangul"),
    ("HIRAGANA", "Japanese", "Japanese"),
    ("KATAKANA", "Japanese", "Japanese"),
    ("CJK", "Chinese", "Chinese characters"),
    ("ARABIC", "Arabic", "Arabic"),
)

# Letters Urdu added to the Arabic script, and words that are Urdu rather than
# Arabic. Either is enough to tell the two apart in practice.
URDU_LETTERS = frozenset("ٹڈڑںھہےۓۂ")
URDU_WORDS = frozenset("کیا ہے ہیں کی کے کا میں آپ نہیں کیسے کتنے کتنا کیوں".split())
ARABIC_SCRIPT_WORD = re.compile(r"[\u0600-\u06FF]+")

# Roman Urdu: Urdu typed in Latin letters, the way most people here actually ask.
# Every word below is Urdu-only, so none of them can turn an English question
# into a misread Roman Urdu one - "main", "or" and "is" are deliberately absent
# for exactly that reason. Two matches are required, because a single word can be
# a coincidence and two rarely are.
ROMAN_URDU_WORDS = frozenset(
    """
    aap aapka aapki aapke apna apni kya kia hai hain hy hoga hogi honge
    ka ki ke ko mein mujhe humein hum tumhe tum ye yeh woh wo aur nahi nahin
    nai kyun kion kaise kesay kitna kitne kitni kab kahan kaha batao bata
    bataye chahiye chahta chahti karna karo sakta sakti sakte matlab baat
    koi kuch bahut bohat abhi aaj phir sirf wala wali walay log kaisa kaisi
    theek thik milta milti milte chutti chuttiyan chhutti parh likh
    """.split()
)
ROMAN_URDU_THRESHOLD = 2


def _script_family(character: str) -> str | None:
    """The script a letter belongs to, as the first word of its Unicode name.

    `unicodedata` is in the standard library, so this costs no dependency: the
    name of a letter is literally where Unicode records its script
    ("DEVANAGARI LETTER KA", "ARABIC LETTER TTEH").
    """
    name = unicodedata.name(character, "")
    for prefix, _language, _script in SCRIPT_FAMILIES:
        if name.startswith(prefix):
            return prefix
    return None


def roman_urdu_markers(text: str) -> set[str]:
    """The Roman Urdu function words in `text` - the evidence, not a verdict."""
    words = set(re.findall(r"[a-z']+", (text or "").lower()))
    return words & ROMAN_URDU_WORDS


def _arabic_script_language(text: str) -> tuple[str, str]:
    """Urdu or Arabic? Both share a script, so the letters and words decide."""
    if any(character in URDU_LETTERS for character in text):
        return "Urdu", "Arabic"
    if set(ARABIC_SCRIPT_WORD.findall(text)) & URDU_WORDS:
        return "Urdu", "Arabic"
    return "Arabic", "Arabic"


def detect_language(text: str) -> str:
    """Describe the language `text` is written in, in words a prompt can use.

    Returns a label such as "Urdu (Arabic script)" or "Roman Urdu (Latin
    letters)". It is a description, not a switch: the prompt tells
    the model to answer in the language of the question, so a wrong label still
    produces the right language, and the label never has to be perfect to be
    useful.

    Latin letters are the hard case - English, Spanish, Indonesian and Roman Urdu
    all use them - so the answer there is "English" unless Urdu function words are
    present. Other Latin-script languages are left to the model, which can read
    the question itself; no word list here would be more reliable.
    """
    text = text or ""
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return "English (Latin letters)"

    latin_count = sum(1 for character in letters if character.isascii())
    counts: dict[str, int] = {}
    for character in letters:
        if character.isascii():
            continue
        prefix = _script_family(character)
        if prefix:
            counts[prefix] = counts.get(prefix, 0) + 1

    non_latin_count = sum(counts.values())
    if counts and non_latin_count > latin_count:
        prefix = max(counts, key=counts.get)
        if prefix == "ARABIC":
            language, script = _arabic_script_language(text)
        else:
            language, script = next(
                (lang, scr) for pre, lang, scr in SCRIPT_FAMILIES if pre == prefix
            )
        return f"{language} ({script})"

    if len(roman_urdu_markers(text)) >= ROMAN_URDU_THRESHOLD:
        return "Roman Urdu (Latin letters)"
    return "English (Latin letters)"


# ---------------------------------------------------------------------------
# 3b. A language the user asked for by name
# ---------------------------------------------------------------------------
# Detection reads the question; it cannot see a *request*. "And for
# contractors? Please answer in English." is written in English, so detection
# says English - but in an Urdu conversation the interesting part is that the
# user has just said which language they want, and it must beat both the
# question's own language and the language of earlier turns.
#
# The rule needs two signals together: a language named in a phrase that points
# at how to answer ("in English", "Urdu mein", "اردو میں", "उर्दू में") *and* a
# word that makes the sentence a request ("answer", "reply", "jawab", "جواب",
# "जवाब", ...). One alone is not enough: "What does the handbook say about
# Urdu?" names a language without asking for one, and an Urdu sentence uses
# "میں" ("in") for almost everything.
#
# Like detection, this is a rule, not a model call: it runs on every question at
# no cost, and a miss is not fatal - the detected language still applies, and the
# prompt keeps its "if the user asks for a specific language, that request wins"
# fallback for languages listed nowhere below.
ANSWER_LANGUAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Roman Urdu first: "Roman Urdu" contains "Urdu", and the longer name is the
    # more specific request.
    ("Roman Urdu (Latin letters)", ("roman urdu", "romi urdu", "رومن اردو", "रोमन उर्दू")),
    ("English (Latin letters)", ("english", "angrezi", "angrezee", "انگریزی", "अंग्रेज़ी", "अंग्रेजी")),
    ("Urdu (Arabic script)", ("urdu", "اردو", "उर्दू")),
    ("Hindi (Devanagari)", ("hindi", "ہندی", "हिन्दी", "हिंदी")),
    ("Arabic (Arabic script)", ("arabic", "عربي", "अरबी")),
    ("Bengali (Bengali)", ("bengali", "bangla", "বাংলা")),
    ("Punjabi (Gurmukhi)", ("punjabi", "ਪੰਜਾਬੀ")),
    ("Tamil (Tamil)", ("tamil", "தமிழ்")),
    ("Chinese (Chinese characters)", ("chinese", "中文", "汉语")),
    ("Japanese (Japanese)", ("japanese", "日本語")),
    ("Russian (Cyrillic)", ("russian", "русский")),
    ("Spanish (Latin letters)", ("spanish", "espanol", "español")),
    ("French (Latin letters)", ("french", "francais", "français")),
    ("German (Latin letters)", ("german", "deutsch")),
)

# Words that turn a mention of a language into a request for it. The three
# scripts are listed because the request is often typed in the same language it
# asks for ("جواب انگریزی میں دیں"). Substring matching is deliberate: "answers",
# "likho", "bataein" and "जवाब" all need to count.
REQUEST_CUES = (
    "answer", "reply", "respond", "response", "write", "written", "say",
    "speak", "explain", "translate", "switch", "continue", "tell", "please",
    "plz", "jawab", "jawaab", "likh", "likho", "batao", "bata", "bataye",
    "bolo", "bolen", "zaban", "zubaan", "tarjuma",
    "جواب", "لکھ", "بتا", "بول", "زبان", "ترجمہ", "برائے",
    "जवाब", "लिख", "बता", "बोल", "भाषा", "अनुवाद", "कृपया",
)


def _language_frame(text: str, alias: str) -> bool:
    """Whether `alias` appears in a phrase that says *which language to use*.

    Five shapes cover what people actually type: "in Urdu" / "into English",
    "Urdu mein", "اردو میں" / "उर्दू में", and "the Urdu language". A bare mention
    of a language does not match.
    """
    escaped = re.escape(alias)
    name = rf"\b{escaped}\b" if alias.isascii() else escaped
    patterns = (
        rf"(?:\bin\b|\binto\b|\bto\b)\s+{name}",
        rf"{name}\s+(?:mein|me)\b",
        rf"{name}\s+(?:میں|में)",
        rf"{name}\s+(?:language|script)\b",
    )
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def explicit_language_request(text: str) -> str | None:
    """The language the user asked the answer to be in, or None.

    Returns a label in the same form `detect_language()` produces, so callers can
    treat the two interchangeably. Two signals are required - a named language in
    a "how to answer" phrase, and a request cue - because either alone is common
    in ordinary questions.

    It can be wrong in one direction: a question *about* languages that happens to
    read like a request ("کیا انگریزی میں جواب دیا جا سکتا ہے؟") is taken at its
    word. That is the safer mistake - the answer arrives in the language the
    sentence mentions, rather than ignoring a request that was really made.
    """
    text = " ".join((text or "").split())
    if not text:
        return None

    lowered = text.lower()
    if not any(cue in lowered for cue in REQUEST_CUES):
        return None

    for label, aliases in ANSWER_LANGUAGES:
        if any(_language_frame(text, alias) for alias in aliases):
            return label

    return None


def answer_language(question: str) -> str:
    """The language the answer should be written in.

    An explicit request wins over the language the question is written in, which
    is the only way "And for contractors? Please answer in English" can switch an
    Urdu conversation to English without the user starting a new one.
    """
    return explicit_language_request(question) or detect_language(question)


def language_instruction(question: str) -> str:
    """The rule that makes the answer arrive in the right language.

    Written as an instruction about *the answer*, not a translation task, because
    those are different jobs: a translated document is long and contains passages
    nobody asked about, while the answer here must say only what the numbered
    context supports, in the user's language, with the citations intact.
    """
    requested = explicit_language_request(question)
    written_in = detect_language(question)

    if requested:
        # A request is stated as an override, in so many words: the earlier turns
        # in the prompt are in another language, and "answer in that same
        # language" would otherwise compete with what the user just asked for.
        return (
            f"\nLanguage: the user has explicitly asked for the answer in "
            f"{requested}. That request wins - write your answer in that language "
            f"and script even though the question itself is written in "
            f"{written_in} and earlier answers may be in another language. Write "
            "your own answer to the question rather than a translation of the "
            "passages, preserving the meaning and accuracy of what the context "
            "says. Keep names, product names, prices and technical terms as they "
            "appear in the context, and keep the passage numbers in square "
            "brackets. Stay in that language until the user asks for another."
        )

    return (
        f"\nLanguage: the question is written in {written_in}. "
        "Write your answer in that same language and script - not a translation of "
        "the passages, but your own answer to the question, preserving the meaning "
        "and accuracy of what the context says. Keep names, product names, prices "
        "and technical terms as they appear in the context, and keep the passage "
        "numbers in square brackets. Stay in that language for the rest of the "
        "conversation unless the user writes in another language; if the user asks "
        "for a specific language, that request wins. If this language label looks "
        "wrong to you, follow the language the question is actually written in."
    )


# The retrieval step embeds questions with an English-only model
# (all-MiniLM-L6-v2), so a question written in Urdu does not land near an English
# passage - not because the fact is missing, but because the two texts live in
# different corners of the vector space. Measured: the Urdu version of the
# vacation question retrieved nothing at all and the pipeline refused with
# "I don't know", while its English version answered from [2] at 0.71.
#
# So the *search* is translated, and only the search: the answer is still written
# from the question as the user typed it, in their language. One extra request,
# and only for a question that is not already English.
RETRIEVAL_TRANSLATION_PROMPT = (
    "Rewrite the question below as one short English search query for a company "
    "document library. Keep names, product names, numbers and technical terms "
    "exactly as they are. Reply with the query only - no explanation, no quotes, "
    "no answer to the question."
)


def english_search_query(question: str, client=None) -> str:
    """The English form of `question`, used only to search an English index.

    A translation is checked before it is used, and asked for once more if it came
    back in the original language: a model that answers "paid time off days
    employees" gets the job done, but one that echoes the Urdu question back has
    produced a query the index cannot read, and searching with it fails silently as
    "I don't know" (seen once in the app, not in the script). If the second attempt
    is still not English, the original question is used - an honest miss beats a
    query that pretends to be translated.

    An `LLMError` is left to the caller: it means Gemini is unreachable, which is
    worth reporting rather than silently searching in a language the index cannot
    read.
    """
    question = " ".join((question or "").split())
    if not question:
        return question

    prompt = f"{RETRIEVAL_TRANSLATION_PROMPT}\n\nQuestion: {question}\nEnglish query:"
    translated = question

    for _attempt in range(2):
        translated = " ".join(
            generate_response(prompt, client=client, temperature=0.0).split()
        ).strip(' "\u201c\u201d')
        if translated and detect_language(translated).startswith("English"):
            return translated

    return translated or question


REFUSAL_PROMPT = (
    "The question below cannot be answered from the documents available to you. "
    "Write one short sentence in {language} saying that the available documents do "
    "not contain the answer to that question. Do not guess, do not offer other "
    "help, and reply with that one sentence only.\n"
    "\n"
    "Question: {question}"
)


def refusal_in_language(language: str, question: str, client=None) -> str:
    """The standard refusal, written in the language the question was asked in.

    The English refusal is a fixed sentence in `src/rag.py`, which is right for an
    English question and wrong for an Urdu one: a support bot that answers in Urdu
    and then refuses in English reads as two different systems. This is only used
    when retrieval found nothing, so it costs a request only on questions the
    documents cannot answer - and the instruction forbids inventing anything, so
    nothing is answered that the refusal should not answer.

    The caller falls back to the fixed English sentence if this fails.
    """
    return " ".join(
        generate_response(
            REFUSAL_PROMPT.format(language=language, question=question),
            client=client,
            temperature=0.0,
        ).split()
    )


def build_prompt(
    question: str,
    context: str | None = None,
    require_citations: bool = False,
    history: list[dict] | None = None,
) -> str:
    """Combine a question (and optional context) into one prompt string.

    When `context` is given, the instructions tell the model to answer *only*
    from it. That single sentence is what turns a general chatbot into a
    document assistant: without it the model happily answers from its own memory
    and can be confidently wrong about your company's policies.

    `require_citations` adds one more rule: cite the passage number each claim
    came from. Step 8 passes numbered chunks and uses those numbers to show the
    user where the answer came from. It is off by default so a caller with
    unnumbered context is not told to cite numbers that do not exist.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("question must not be empty")

    if not context or not context.strip():
        return question

    instruction = (
        "You are a helpful assistant for NovaDesk. Answer the question using ONLY "
        "the context below. If the answer is not in the context, say that you "
        "don't know based on the provided documents."
    )

    if require_citations:
        instruction += (
            "\nCite the passages you use by their number in square brackets, for "
            "example [1]. Only cite numbers that appear in the context. Answer in "
            "a few sentences."
        )

    # Same language in, same language out - for every language, not a chosen
    # pair. Placed after the grounding rules so it refines them (same facts, same
    # citations) rather than competing with them.
    instruction += language_instruction(question)

    # Earlier turns are here for one reason: a follow-up ("and for contractors?",
    # "how much is it?") cannot be understood without them. They are explicitly
    # labelled as context for *interpretation only*, so the model does not start
    # quoting its own previous answer as if it were a document - the grounding
    # rule above still says the numbered passages are the only source of facts.
    turns = _prompt_history(history)
    if turns:
        instruction += (
            "\nEarlier in this conversation (use it only to understand what the "
            "current question refers to; take facts only from the context below):\n"
            + "\n".join(turns)
        )

    return (
        f"{instruction}\n"
        "\n"
        "Context:\n"
        f"{context.strip()}\n"
        "\n"
        f"Question: {question}\n"
        "\n"
        "Answer:"
    )


# ---------------------------------------------------------------------------
# 4. Generation (the one function the rest of the project will call)
# ---------------------------------------------------------------------------
def _transport_error_types() -> tuple[type[BaseException], ...]:
    """The exception classes that really do mean "the network failed".

    Only these are retried. The list depends on which HTTP library is installed,
    because `google-genai` works with either `httpx` or its drop-in fork
    `httpx2` (this machine has only `httpx2`), and their classes are unrelated
    Python types - `httpx2.ConnectError` is not a subclass of anything in
    `httpx`. Hard-coding one of them would make the other's errors look like an
    unknown bug, so both are collected by name.

    `TransportError` is the base class covering ConnectError, ReadError,
    WriteError, TimeoutException and friends, so one entry per library is enough.
    """
    types: list[type[BaseException]] = [
        # Raised by the standard library / socket layer (DNS, refused, reset).
        ConnectionError,
        TimeoutError,
    ]

    for module_name in ("httpx", "httpx2"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            # Not installed - nothing to catch from it.
            continue

        transport_error = getattr(module, "TransportError", None)
        if isinstance(transport_error, type) and issubclass(transport_error, BaseException):
            types.append(transport_error)

    return tuple(types)


def _finish_reason(response) -> str | None:
    """The model's own reason for stopping: "STOP", "MAX_TOKENS", ...

    The SDK returns an enum; its `name` is the readable form. `None` means the
    response had no candidate at all, which is handled as an empty reply.
    """
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return None

    reason = getattr(candidates[0], "finish_reason", None)
    return getattr(reason, "name", None) or (str(reason) if reason is not None else None)


def _thought_tokens(response) -> int | None:
    """How many tokens the model spent thinking, for the truncation message."""
    usage = getattr(response, "usage_metadata", None)
    return getattr(usage, "thoughts_token_count", None) if usage is not None else None


def generate_response(
    prompt: str,
    context: str | None = None,
    client=None,
    model: str | None = None,
    temperature: float = TEMPERATURE,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    thinking_budget: int | None = THINKING_BUDGET,
    retry_backoff: float | None = None,
    require_citations: bool = False,
    history: list[dict] | None = None,
) -> str:
    """Send `prompt` (plus optional `context`) to Gemini and return the reply text.

    Returns a plain string - the answer, not a wrapper object - so callers do not
    need to know anything about the SDK.

    Error policy (see the module docstring for the reasoning):

      * rejected key / unknown model / rate limit  -> `LLMError`, no retry;
      * 500/502/503/504, 429, and network failures -> retry up to
        `MAX_RETRIES` times, then `LLMError`;
      * anything else - a bug in our own code      -> propagates unchanged, on
        the first attempt, so the traceback points at the real line.

    `retry_backoff` overrides the sleep between attempts; the self-test passes 0
    so it can run instantly. `require_citations` asks the model to cite the
    numbered passages in `context` (Step 8 uses it; Step 7 did not).
    """
    _genai, genai_errors, types = _require_genai()

    if not prompt or not prompt.strip():
        raise ValueError("prompt must not be empty")

    if client is None:
        client = create_client()

    model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

    # The key is only needed for redaction here; if the caller supplied a client
    # we may not have it, which is fine.
    key_for_redaction = os.environ.get(API_KEY_ENV_VAR, "")

    backoff = RETRY_BACKOFF_SECONDS if retry_backoff is None else retry_backoff
    network_errors = _transport_error_types()

    # Built once, then possibly dropped - see the HTTP 400 branch below.
    thinking = (
        types.ThinkingConfig(thinking_budget=thinking_budget)
        if thinking_budget is not None
        else None
    )
    dropped_thinking = False

    started = time.perf_counter()
    response = None

    try:
        for attempt in range(1, MAX_RETRIES + 1):
            # The thinking setting is optional, so it is only added when asked for:
            # a model that does not support it must still get a valid request.
            extra = {"thinking_config": thinking} if thinking is not None else {}

            try:
                response = client.models.generate_content(
                    model=model,
                    contents=build_prompt(
                        prompt,
                        context,
                        require_citations=require_citations,
                        history=history,
                    ),
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        **extra,
                    ),
                )
                break

            except (genai_errors.ClientError, genai_errors.ServerError) as error:
                # An HTTP-level error from the API itself. `code` is the status.
                code = getattr(error, "code", None)

                # Not every model accepts a thinking budget (measured:
                # gemini-3.5-flash-lite rejects 0 with 400 INVALID_ARGUMENT).
                # Thinking is an optimisation, not a requirement, so the setting is
                # dropped and the same request is sent once more. Bounded by
                # `attempt < MAX_RETRIES`, and only for 400 - a real bad-argument
                # error will simply fail again and be reported properly.
                if code == 400 and thinking is not None and attempt < MAX_RETRIES:
                    thinking = None
                    dropped_thinking = True
                    continue

                # Temporary conditions: wait a little and try the same request again.
                if code in TRANSIENT_STATUS_CODES and attempt < MAX_RETRIES:
                    time.sleep(backoff * attempt)
                    continue

                if isinstance(error, genai_errors.ClientError):
                    raise LLMError(
                        redact(_describe_client_error(error, model), key_for_redaction)
                    ) from None
                raise LLMError(
                    redact(_describe_server_error(error, attempt, model), key_for_redaction)
                ) from None

            except network_errors as error:
                # Connection refused, DNS failure, timeout, TLS reset, proxy gone.
                if attempt < MAX_RETRIES:
                    time.sleep(backoff * attempt)
                    continue

                raise LLMError(
                    redact(
                        "Could not reach Gemini. Check your internet connection and "
                        "try again.\n"
                        f"Tried {attempt} times. Details: "
                        f"{type(error).__name__}: {error}",
                        key_for_redaction,
                    )
                ) from None

            # NOTE: there is deliberately no `except Exception` here. Any other
            # exception is a bug in this file or its caller, and it must reach
            # the surface immediately and unchanged - retrying it would hide it
            # behind a "network error" message and a traceback pointing nowhere.
    finally:
        # Recorded even when the call fails, so the report never shows a timing
        # left over from an earlier successful call.
        generate_response.last_elapsed = time.perf_counter() - started
        # True when this model refused the thinking setting, so nothing about the
        # downgrade is invisible to whoever is debugging.
        generate_response.last_thinking_dropped = dropped_thinking

    if response is None:
        # Unreachable with MAX_RETRIES >= 1: every path above either breaks with
        # a response or raises. The check exists so a misconfiguration reports
        # itself instead of an AttributeError about NoneType.
        raise LLMError("Gemini request finished without a response (internal error).")

    # A reply cut off by the output cap is not an answer - it stops mid-sentence,
    # and a half sentence reads like a confident wrong answer rather than a
    # failure. So this is an error with the cause and the fix, never a silent
    # partial answer. (This is exactly how the Step 8 test caught the thinking
    # budget eating the whole cap.)
    finish_reason = _finish_reason(response)
    if finish_reason == "MAX_TOKENS":
        raise LLMError(
            "The answer was cut off: Gemini reached the "
            f"{max_output_tokens}-token output cap before it finished "
            "(finish_reason MAX_TOKENS).\n"
            f"Hidden thinking used: {_thought_tokens(response)} token(s).\n"
            "Raise max_output_tokens (MAX_OUTPUT_TOKENS in src/llm.py), or keep "
            "THINKING_BUDGET at 0 so the answer gets the whole budget."
        )

    # `response.text` is None when the reply is blocked or empty (for example by
    # a safety filter) - that is not a crash, but it is not an answer either.
    text = (response.text or "").strip()
    if not text:
        reason = getattr(response, "prompt_feedback", None)
        raise LLMError(
            "Gemini returned an empty response (it may have been blocked by a "
            f"safety filter). Details: {reason}"
        )

    return text


# Citation markers seen in earlier answers, e.g. "[1]", "[2, 4]".
HISTORY_CITATION_PATTERN = re.compile(r"\[\s*\d+(?:\s*[,;]\s*\d+)*\s*\]")


def _prompt_history(history: list[dict] | None) -> list[str]:
    """The last few turns as one-line `User: ...` / `Assistant: ...` strings.

    Citation numbers are removed on the way in. Passage numbers are assigned per
    question, so `[1]` in a previous answer points at a different chunk than `[1]`
    in today's context - leaving it in invites the model to copy a number that now
    means something else, which is precisely the kind of confidently wrong citation
    this project is built to avoid.
    """
    lines: list[str] = []

    for turn in (history or [])[-PROMPT_HISTORY_TURNS:]:
        role = turn.get("role")
        text = " ".join(str(turn.get("content") or "").split())
        if role not in {"user", "assistant"} or not text:
            continue
        text = " ".join(HISTORY_CITATION_PATTERN.sub("", text).split())
        if not text:
            continue
        if len(text) > PROMPT_HISTORY_CHARS:
            text = text[:PROMPT_HISTORY_CHARS].rstrip() + "…"
        lines.append(f"{'User' if role == 'user' else 'Assistant'}: {text}")

    return lines


def generate_response_stream(
    prompt: str,
    context: str | None = None,
    client=None,
    model: str | None = None,
    temperature: float = TEMPERATURE,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    thinking_budget: int | None = THINKING_BUDGET,
    retry_backoff: float | None = None,
    require_citations: bool = False,
    history: list[dict] | None = None,
) -> Iterator[str]:
    """Send the same request as `generate_response()` and yield the reply in pieces.

    The model writes at roughly the speed a person reads, so waiting for the last
    token before showing anything wastes most of a second and a half. This opens
    the request as a stream and hands each piece to the caller as it arrives; the
    caller joins the pieces to get the answer.

    Two deliberate differences from `generate_response()`:

      * A failure *after* the first piece has been sent raises `LLMError` at
        once. Re-sending the request would repeat the answer on screen, so a
        partial reply cannot be retried - it is reported instead.
      * A reply cut off by the output cap is not an error here, because the words
        are already visible. The reason is recorded in
        `generate_response_stream.last_finish_reason` ("MAX_TOKENS") so the caller
        can say the answer may be incomplete.

    Citations are unaffected by streaming: the caller parses the *joined* text,
    so a `[2, 4]` split across two pieces is one citation again by the time it is
    read.
    """
    _genai, genai_errors, types = _require_genai()

    if not prompt or not prompt.strip():
        raise ValueError("prompt must not be empty")

    if client is None:
        client = create_client()

    model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    key_for_redaction = os.environ.get(API_KEY_ENV_VAR, "")
    backoff = RETRY_BACKOFF_SECONDS if retry_backoff is None else retry_backoff
    network_errors = _transport_error_types()

    thinking = (
        types.ThinkingConfig(thinking_budget=thinking_budget)
        if thinking_budget is not None
        else None
    )
    received = False
    finish_reason: str | None = None

    try:
        for attempt in range(1, MAX_RETRIES + 1):
            extra = {"thinking_config": thinking} if thinking is not None else {}

            try:
                stream = client.models.generate_content_stream(
                    model=model,
                    contents=build_prompt(
                        prompt,
                        context,
                        require_citations=require_citations,
                        history=history,
                    ),
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                        **extra,
                    ),
                )

                for chunk in stream:
                    reason = _finish_reason(chunk)
                    if reason:
                        finish_reason = reason
                    piece = getattr(chunk, "text", None) or ""
                    if piece:
                        received = True
                        yield piece
                break

            except (genai_errors.ClientError, genai_errors.ServerError) as error:
                code = getattr(error, "code", None)

                # Retries are only possible before the first word is on screen.
                if (
                    not received
                    and code == 400
                    and thinking is not None
                    and attempt < MAX_RETRIES
                ):
                    thinking = None
                    continue

                if (
                    not received
                    and code in TRANSIENT_STATUS_CODES
                    and attempt < MAX_RETRIES
                ):
                    time.sleep(backoff * attempt)
                    continue

                if received:
                    raise LLMError(
                        redact(
                            "The answer stopped part-way through: the connection or "
                            f"the model failed after it had started (attempt {attempt}). "
                            "Ask again to get a complete answer. Details: "
                            f"{type(error).__name__}: {getattr(error, 'message', error)}",
                            key_for_redaction,
                        )
                    ) from None

                if isinstance(error, genai_errors.ClientError):
                    raise LLMError(
                        redact(_describe_client_error(error, model), key_for_redaction)
                    ) from None
                raise LLMError(
                    redact(_describe_server_error(error, attempt, model), key_for_redaction)
                ) from None

            except network_errors as error:
                if not received and attempt < MAX_RETRIES:
                    time.sleep(backoff * attempt)
                    continue

                raise LLMError(
                    redact(
                        "Could not reach Gemini. Check your internet connection and "
                        "try again.\n"
                        f"Tried {attempt} times. Details: "
                        f"{type(error).__name__}: {error}",
                        key_for_redaction,
                    )
                ) from None

            # As in `generate_response`: no bare `except Exception`. A bug here
            # must surface unchanged, not be disguised as a network problem.
        else:
            raise LLMError("Gemini produced no response after several attempts.")
    finally:
        # Read by the caller after the stream ends; recorded even on failure so a
        # stale reason from an earlier answer is never reported.
        generate_response_stream.last_finish_reason = finish_reason

    if not received:
        raise LLMError(
            "Gemini returned an empty response (it may have been blocked by a "
            "safety filter). Details: see the terminal running Streamlit."
        )


# Set by `generate_response_stream`: the reason this stream ended ("STOP",
# "MAX_TOKENS", ...), for the caller to report a cut-off answer.
generate_response_stream.last_finish_reason = None  # type: ignore[attr-defined]


# Set by `generate_response` after each call, for the report only.
generate_response.last_elapsed = 0.0  # type: ignore[attr-defined]
generate_response.last_thinking_dropped = False  # type: ignore[attr-defined]


def _describe_server_error(error, attempts: int, model: str) -> str:
    """Explain a 5xx failure, which is always Google's side, not your code."""
    code = getattr(error, "code", None)
    message = str(getattr(error, "message", "") or error)

    hint = (
        "This is on Gemini's side, not your code. Wait a minute and try again.\n"
        f"Tried {attempts} time(s). Details: {message}"
    )

    if code in (503, 504):
        # Capacity and timeouts are usually specific to one model, so a different
        # Flash model is a real workaround rather than a guess.
        hint += (
            f"\nIf '{model}' keeps failing, switch model by adding this to .env:\n"
            "    GEMINI_MODEL=gemini-3.5-flash-lite"
        )

    return hint


def _describe_client_error(error, model: str) -> str:
    """Turn an SDK 4xx error into something a beginner can act on.

    The HTTP status is the only reliable signal, so it is what we branch on.
    """
    code = getattr(error, "code", None)
    message = str(getattr(error, "message", "") or error)

    if code in (401, 403):
        # A bad key is the overwhelmingly common cause here.
        return (
            "Gemini rejected the API key (HTTP 401/403): it is invalid, expired, or "
            "not allowed to use this API.\n"
            "Check that GEMINI_API_KEY in your .env is a current key from "
            f"https://aistudio.google.com/apikey\nDetails: {message}"
        )
    if code == 400:
        # 400 INVALID_ARGUMENT is a problem with the *request*, not the key - for
        # example an option the chosen model does not support, or a bad model
        # name. Reporting it as "bad key" sends the reader to the wrong place.
        return (
            "Gemini rejected the request as invalid (HTTP 400). The key was "
            "accepted, so the problem is in what was sent - most often the model "
            "name in GEMINI_MODEL, or a setting that model does not support.\n"
            f"Details: {message}"
        )
    if code == 404:
        return (
            f"The model '{model}' is not available to your API key (HTTP 404).\n"
            "The model name may have changed. Set another one in .env, for example:\n"
            "    GEMINI_MODEL=gemini-3.5-flash-lite\n"
            f"Details: {message}"
        )
    if code == 429:
        return (
            "Rate limit or free-tier quota reached (HTTP 429).\n"
            "Wait a minute and try again, or check your usage at "
            f"https://aistudio.google.com/apikey\nDetails: {message}"
        )
    return f"Gemini returned an error (HTTP {code}): {message}"


# ---------------------------------------------------------------------------
# 5. Error-policy self-check (fake clients, no key, no network)
# ---------------------------------------------------------------------------
class _StubModels:
    """Stands in for `client.models`: every call raises the same exception."""

    def __init__(self, error: BaseException, calls: list[int]) -> None:
        self._error = error
        self._calls = calls

    def generate_content(self, **_kwargs):
        self._calls.append(1)
        raise self._error


class _StubClient:
    """A fake Gemini client that fails on purpose, and counts the attempts."""

    def __init__(self, error: BaseException) -> None:
        self.calls: list[int] = []
        self.models = _StubModels(error, self.calls)


def _simulated_network_error() -> BaseException:
    """An exception of the same class the SDK raises when the network is down.

    Uses whichever HTTP library google-genai is actually running on, so the test
    cannot silently pass by raising something the real code would never see.
    """
    for module_name in ("httpx", "httpx2"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue

        connect_error = getattr(module, "ConnectError", None)
        if isinstance(connect_error, type):
            return connect_error("simulated connection failure")

    return ConnectionError("simulated connection failure")


def _check_error_policy() -> list[tuple[str, bool, str]]:
    """Prove the retry rules with fake clients.

    Returns one (label, passed, detail) row per check. Nothing here touches the
    network or the API key, so it also runs under `--check`.
    """
    checks: list[tuple[str, bool, str]] = []

    # -- 1. A bug in our code must escape immediately, unchanged, un-retried --
    bug = _StubClient(TypeError("simulated bug in our own code"))
    try:
        generate_response("test", client=bug)
        raised = "nothing"
    except TypeError:
        raised = "TypeError"
    except BaseException as error:
        raised = type(error).__name__

    checks.append(
        (
            "a code bug is raised, not retried",
            raised == "TypeError" and len(bug.calls) == 1,
            f"{raised} after {len(bug.calls)} attempt(s)",
        )
    )

    # -- 2. A network failure must be retried, then reported as LLMError ------
    outage = _StubClient(_simulated_network_error())
    try:
        generate_response("test", client=outage, retry_backoff=0)
        escalated = "nothing"
        message = ""
    except LLMError as error:
        escalated = "LLMError"
        message = str(error)
    except BaseException as error:
        escalated = type(error).__name__
        message = str(error)

    checks.append(
        (
            "a network failure is retried, then explained",
            escalated == "LLMError"
            and len(outage.calls) == MAX_RETRIES
            and "internet connection" in message,
            f"{escalated} after {len(outage.calls)} attempt(s)",
        )
    )

    return checks


# ---------------------------------------------------------------------------
# 6. Report / tests
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    """Check configuration, then exercise the client end to end."""
    argv = sys.argv[1:] if argv is None else argv
    check_only = "--check" in argv

    # Loaded FIRST: otherwise GEMINI_MODEL from .env would not appear in the
    # settings printed below, and the report would show the wrong model.
    env_file_found = load_environment()

    print("Gemini configuration")
    print("  SDK:                google-genai (official)")
    print(f"  Model:              {os.environ.get('GEMINI_MODEL', DEFAULT_MODEL)}")
    print(f"  Key source:         {API_KEY_ENV_VAR}")
    print(f"  .env file found:    {env_file_found} ({ENV_FILE})")

    # -- test 1: the retry rules, proven without a key or a network ----------
    print("\nError policy (fake clients, no network call):")
    policy_results = _check_error_policy()
    for label, passed, detail in policy_results:
        print(f"  {label:<42} {passed}  ({detail})")
    policy_ok = all(passed for _, passed, _ in policy_results)

    # -- test 2: is a key present? (never printed) -------------------------
    try:
        api_key = get_api_key()
    except MissingAPIKeyError as error:
        print("  Key loaded:         False")
        print(f"\n{error}")
        sys.exit(1)

    print(f"\n  Key loaded:         True - {describe_api_key(api_key)}")

    if check_only:
        print("\n--check requested: stopping before any network call.")
        print(f"Error policy verified: {policy_ok}")
        if not policy_ok:
            sys.exit(1)
        return

    # -- test 3: does the client build? ------------------------------------
    try:
        client = create_client(api_key=api_key)
    except Exception as error:
        # Reported and stopped, not retried: building a client is local work,
        # so a failure here is configuration or a bug, never a slow network.
        # The class name is included so the kind of failure is still visible.
        print(f"\nFAILED to create the client: {type(error).__name__}: {error}")
        sys.exit(1)

    print("  Client created:     True")

    # -- test 4: a real, simple round trip ---------------------------------
    print('\nTest 1 - connection, plain prompt: "Reply with the single word: ready"')
    try:
        plain_answer = generate_response("Reply with the single word: ready", client=client)
    except LLMError as error:
        print(f"\n  FAILED: {error}")
        print("\nThe key was found but the request did not succeed. Fix the issue")
        print("above and run this module again.")
        sys.exit(1)

    print(f"  Reply:              {plain_answer[:120]!r}")
    print(f"  Round trip:         {generate_response.last_elapsed:.2f}s")

    # -- test 5: a prompt with context, proving context is honoured --------
    # A tiny inline context, not the vector store: this step must stay
    # independent of the RAG pipeline.
    context = "NovaDesk was founded in 2019 in Toronto, Canada."
    question = "Where and when was NovaDesk founded?"
    print(f'\nTest 2 - context handling: "{question}"')
    print(f'  Context:            "{context}"')

    try:
        context_answer = generate_response(question, context=context, client=client)
    except LLMError as error:
        print(f"\n  FAILED: {error}")
        sys.exit(1)

    print(f"  Reply:              {context_answer[:300]!r}")

    # -- verification ------------------------------------------------------
    # Each line checks the variable it names. (An earlier version printed
    # "Plain reply received" using the *second* answer, because the name had
    # been reused - a label that could report the wrong thing.)
    grounded = any(word in context_answer.lower() for word in ("2019", "toronto"))
    print("\nVerification:")
    print("  SDK importable:             True")
    print("  Key found in environment:   True")
    print("  Key never printed:          True (only length shown)")
    print("  Client constructed:         True")
    print(f"  Plain reply received:       {bool(plain_answer)}")
    print(f"  Reply uses the context:     {grounded}")
    print(f"  Bugs are not retried:       {policy_ok}")

    if not (policy_ok and plain_answer and grounded):
        sys.exit(1)


if __name__ == "__main__":
    main()
