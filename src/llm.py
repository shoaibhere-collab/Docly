"""
llm.py
======

Step 7 of the Document AI (RAG) project: talk to Google's Gemini model.

Where this fits
---------------
Steps 2-6 built a retrieval pipeline that turns a question into a handful of
relevant, cited chunks. Chunks are not an answer - they are raw material. This
step is the part that reads those chunks and writes a sentence or two of human
prose. It is deliberately standalone: `generate_response()` takes any text, so
wiring it to retrieval is a later step, not this one.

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

    python -m src.llm           # checks the key, then calls Gemini twice
    python -m src.llm --check   # checks the key only, no network call
"""

from __future__ import annotations

import os
import sys
import time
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
# turn a failed run into a slow one. A bad key is NOT retried - retrying a wrong
# key just wastes time.
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}

# 0.0-1.0. Low temperature = literal, repeatable answers - what a support bot
# answering from documents wants. Raise it only for creative writing.
TEMPERATURE = 0.2

# A cap so a runaway reply cannot cost more than expected.
MAX_OUTPUT_TOKENS = 512

# How long to wait for the network before giving up (seconds).
TIMEOUT_MS = 60_000


class MissingAPIKeyError(RuntimeError):
    """Raised when no Gemini API key can be found."""


class LLMError(RuntimeError):
    """Raised for any failure while talking to Gemini, with a readable reason."""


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
def create_client(api_key: str | None = None):
    """Create and return a Gemini client.

    Building a client is cheap and does no network work; the first real request
    is what connects. Create one per program (not per request) so the underlying
    HTTP connection pool is reused.

    `api_key` is optional: pass one explicitly in tests, or omit it to read the
    key from the environment.
    """
    try:
        from google import genai
    except ImportError as error:
        raise ImportError(
            "google-genai is not installed in this environment.\n"
            "Install it with:\n"
            "    python -m pip install --only-binary=:all: google-genai"
        ) from error

    key = api_key if api_key is not None else get_api_key()

    return genai.Client(
        api_key=key,
        # A timeout stops a stalled connection hanging the whole program.
        http_options={"timeout": TIMEOUT_MS},
    )


# ---------------------------------------------------------------------------
# 3. Prompt building
# ---------------------------------------------------------------------------
def build_prompt(question: str, context: str | None = None) -> str:
    """Combine a question (and optional context) into one prompt string.

    When `context` is given, the instructions tell the model to answer *only*
    from it. That single sentence is what turns a general chatbot into a
    document assistant: without it the model happily answers from its own memory
    and can be confidently wrong about your company's policies.

    Step 8 will pass retrieved chunks here; this step just proves the plumbing
    works with any text.
    """
    question = (question or "").strip()
    if not question:
        raise ValueError("question must not be empty")

    if not context or not context.strip():
        return question

    return (
        "You are a helpful assistant for NovaDesk. Answer the question using ONLY "
        "the context below. If the answer is not in the context, say that you "
        "don't know based on the provided documents.\n"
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
def generate_response(
    prompt: str,
    context: str | None = None,
    client=None,
    model: str | None = None,
    temperature: float = TEMPERATURE,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
) -> str:
    """Send `prompt` (plus optional `context`) to Gemini and return the reply text.

    Returns a plain string - the answer, not a wrapper object - so callers do not
    need to know anything about the SDK.

    Errors are converted into `LLMError` with a sentence that says what went
    wrong and what to do about it. A missing key, a wrong key, an exhausted free
    tier and a dead network are all different problems; lumping them into one
    "something failed" message costs an hour of guessing.
    """
    from google.genai import errors as genai_errors
    from google.genai import types

    if not prompt or not prompt.strip():
        raise ValueError("prompt must not be empty")

    if client is None:
        client = create_client()

    model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

    # The key is only needed for redaction here; if the caller supplied a client
    # we may not have it, which is fine.
    key_for_redaction = os.environ.get(API_KEY_ENV_VAR, "")

    started = time.perf_counter()
    response = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=build_prompt(prompt, context),
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                ),
            )
            break
        except (genai_errors.ClientError, genai_errors.ServerError) as error:
            code = getattr(error, "code", None)

            # Temporary conditions: wait a little and try the same request again.
            if code in TRANSIENT_STATUS_CODES and attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
                continue

            if isinstance(error, genai_errors.ClientError):
                raise LLMError(redact(_describe_client_error(error, model), key_for_redaction)) from None
            raise LLMError(_describe_server_error(error, attempt, model)) from None
        except Exception as error:  # network down, DNS, TLS, timeout
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
                continue
            raise LLMError(
                redact(
                    "Could not reach Gemini. Check your internet connection and try again.\n"
                    f"Tried {attempt} times. Details: {type(error).__name__}: {error}",
                    key_for_redaction,
                )
            ) from None

    elapsed = time.perf_counter() - started

    # `response.text` is None when the reply is blocked or empty (for example by
    # a safety filter) - that is not a crash, but it is not an answer either.
    text = (response.text or "").strip()
    if not text:
        reason = getattr(response, "prompt_feedback", None)
        raise LLMError(
            "Gemini returned an empty response (it may have been blocked by a "
            f"safety filter). Details: {reason}"
        )

    # Attach timing for the report without changing the return type.
    generate_response.last_elapsed = elapsed  # type: ignore[attr-defined]
    return text


# Set by `generate_response` after each call, for the report only.
generate_response.last_elapsed = 0.0  # type: ignore[attr-defined]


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

    if code in (400, 401, 403):
        # A bad key is the overwhelmingly common cause here.
        return (
            "Gemini rejected the request: the API key is invalid or not allowed to "
            "use this API (HTTP 400/401/403).\n"
            "Check that GEMINI_API_KEY in your .env is a current key from "
            f"https://aistudio.google.com/apikey\nDetails: {message}"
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
# 5. Report / tests
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    """Check configuration, then exercise the client end to end."""
    argv = sys.argv[1:] if argv is None else argv
    check_only = "--check" in argv

    print("Gemini configuration")
    print(f"  SDK:                google-genai (official)")
    print(f"  Model:              {os.environ.get('GEMINI_MODEL', DEFAULT_MODEL)}")
    print(f"  Key source:         {API_KEY_ENV_VAR}")
    print(f"  .env file found:    {load_environment()} ({ENV_FILE})")

    # -- test 1: is a key present? (never printed) -------------------------
    try:
        api_key = get_api_key()
    except MissingAPIKeyError as error:
        print(f"  Key loaded:         False")
        print(f"\n{error}")
        sys.exit(1)

    print(f"  Key loaded:         True - {describe_api_key(api_key)}")

    if check_only:
        print("\n--check requested: stopping before any network call.")
        return

    # -- test 2: does the client build? ------------------------------------
    try:
        client = create_client(api_key=api_key)
    except Exception as error:
        print(f"\nFAILED to create the client: {error}")
        sys.exit(1)

    print("  Client created:     True")

    # -- test 3: a real, simple round trip ---------------------------------
    print('\nTest 1 - connection, plain prompt: "Reply with the single word: ready"')
    try:
        answer = generate_response("Reply with the single word: ready", client=client)
    except LLMError as error:
        print(f"\n  FAILED: {error}")
        print("\nThe key was found but the request did not succeed. Fix the issue")
        print("above and run this module again.")
        sys.exit(1)

    print(f"  Reply:              {answer[:120]!r}")
    print(f"  Round trip:         {generate_response.last_elapsed:.2f}s")

    # -- test 4: a prompt with context, proving context is honoured --------
    # A tiny inline context, not the vector store: this step must stay
    # independent of the RAG pipeline.
    context = "NovaDesk was founded in 2019 in Toronto, Canada."
    question = "Where and when was NovaDesk founded?"
    print(f'\nTest 2 - context handling: "{question}"')
    print(f'  Context:            "{context}"')

    answer = generate_response(question, context=context, client=client)
    print(f"  Reply:              {answer[:300]!r}")

    # -- verification ------------------------------------------------------
    grounded = any(word in answer.lower() for word in ("2019", "toronto"))
    print("\nVerification:")
    print(f"  SDK importable:            True")
    print(f"  Key found in environment:  True")
    print(f"  Key never printed:         True (only length shown)")
    print(f"  Client constructed:        True")
    print(f"  Plain reply received:      {bool(answer)}")
    print(f"  Reply uses the context:    {grounded}")
    print(f"  Errors handled, not raised: see the FAILED paths above")


if __name__ == "__main__":
    main()
