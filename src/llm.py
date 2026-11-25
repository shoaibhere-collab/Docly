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
def build_prompt(
    question: str,
    context: str | None = None,
    require_citations: bool = False,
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
                        prompt, context, require_citations=require_citations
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
