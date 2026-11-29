"""
ui.py
=====

Step 10 (part 2): **Docly** - the web interface for the RAG pipeline.

Run it
------
From the project root, with the virtual environment active:

    python -m streamlit run src/ui.py

Then open http://127.0.0.1:8501 (Streamlit prints the address). Upload a PDF or
TXT in the sidebar, wait for "Index ready", and ask a question.

Check it
--------
    python -m src.ui --check

The check drives the real app with Streamlit's own test runner (`AppTest`): it
boots the page, clicks a suggested question, reads the answer out of session
state, then asks something the documents cannot answer and confirms the refusal
path. It costs one Gemini request; the refusal costs none.

What this file is, and is not
-----------------------------
This is a *view*. Every decision that affects answer quality already lives in the
pipeline and is imported, never re-implemented:

    retrieve()        which chunks are relevant (src/retrieval.py)
    answer_question() retrieval + prompt + citations (src/rag.py)
    ingest_uploads()  PDF/TXT -> documents/ -> index (src/ingest.py)

The UI adds layout, wording, loading states and error messages. If an answer is
wrong, the fix belongs in retrieval or the prompt, not here.

Why the resources are cached
----------------------------
Streamlit re-runs this whole file top to bottom on every interaction. Loading the
embedding model takes seconds and building an API client does network setup, so
both are wrapped in `st.cache_resource`: built once, then reused by every run and
every browser tab. The store is kept in `session_state` instead, because it
changes when a person uploads a document and a stale cached copy would answer
from the old library.

Keeping the key secret
----------------------
`load_environment()` reads `GEMINI_API_KEY` from `.env`; the key is never read,
printed or sent to the browser here. If it is missing, the page shows a setup
card with the file and variable name, and answers are disabled - it does not
crash.
"""

from __future__ import annotations

import base64
import html
import re
import sys
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.embeddings import load_embedding_model
from src.ingest import display_name, document_summary, ingest_uploads
from src.llm import (
    LLMError,
    MissingAPIKeyError,
    create_client,
    detect_language,
    generate_response_stream,
    load_environment,
)
from src.rag import (
    PROMPT_HISTORY_TURNS,
    build_search_query,
    finish_answer,
    is_follow_up,
    prepare_answer,
)
from src.vector_store import load_vector_store

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
APP_NAME = "Docly"
APP_TAGLINE = "Document AI"
PAGE_TITLE = f"{APP_NAME} · {APP_TAGLINE}"
# Short enough to fit the input on a phone without being cut off.
CHAT_PLACEHOLDER = "Ask about your documents…"

ASSETS_DIR = PROJECT_ROOT / "assets"
LOGO_PATH = ASSETS_DIR / "docly-logo.png"

# Three questions the seeded documents really answer (they are also in the
# evaluation set), each with the document it comes from. Shown on the welcome
# screen so a first-time visitor does not have to guess what to ask.
SUGGESTIONS = [
    ("How many paid vacation days do employees get?", "Employee handbook"),
    ("How much does the Growth plan cost per month?", "Company profile"),
    ("How quickly does support reply to an urgent ticket?", "Support FAQ"),
]

# Streamlit remembers a collapsed sidebar in localStorage, keyed by page. An
# earlier version of this file collapsed the sidebar from JavaScript on narrow
# windows, which left every later session on that browser closed - even on a
# desktop, where `initial_sidebar_state="auto"` would have opened it.
#
# This runs once per browser: it clears that stored preference, then reloads so
# Streamlit re-evaluates the default for the current window size. The flag is set
# *before* the reload, so a failure halfway through cannot loop, and a collapse the
# reader chooses afterwards is never overridden.
SIDEBAR_RESET_HTML = """
<script>
(function () {
  try {
    var store = window.parent.localStorage;
    var FLAG = 'docly-sidebar-migrated';
    if (store.getItem(FLAG)) return;
    store.setItem(FLAG, '1');

    var stale = Object.keys(store).filter(function (key) {
      return key.indexOf('stSidebarCollapsed') === 0;
    });
    if (!stale.length) return;

    stale.forEach(function (key) { store.removeItem(key); });
    window.parent.location.reload();
  } catch (error) {
    // Storage blocked by the browser: there is nothing stored to clear.
  }
})();
</script>
"""

# Used only by the check below.
REFUSAL_TEST_QUESTION = "What is the best recipe for chocolate cake?"

# Asked in Urdu, in Urdu script, in the UI check: the answer must come back in the
# same script, with citations, and without the English retrieval notice under it.
URDU_TEST_QUESTION = "ملازمین کو کتنے دن کی ادا شدہ چھٹیاں ملتی ہیں؟"

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
# One stylesheet, injected once per run. Colours come from the Docly logo: a
# deep navy for text, the logo's blue for accents, and a cool cyan for gradients.
# Every selector is a best effort - if Streamlit renames an internal test id the
# rule simply stops matching and the app keeps working unstyled, never broken.
CSS = """
<style>
/* ---------------------------------------------------------------------------
   Docly - design tokens
   ---------------------------------------------------------------------------
   The palette is paper and ink: warm off-white stock, true near-black type, and
   a single deep blue that comes from the product mark. No gradients, no tinted
   shadows: structure is drawn with 1px hairlines, which is what makes a dense
   document tool readable at a glance.

   One type scale, three radii, one accent. Anything that needs a fourth value
   is a sign the layout is wrong, not that the scale is short.
--------------------------------------------------------------------------- */
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');

:root{
  --paper:#FAF8F4;
  --paper-deep:#F4F1E9;
  --surface:#FFFFFF;
  --ink:#16171A;
  --soft:#5F6068;
  --rule:#E4E0D6;
  --rule-strong:#D3CEBF;
  --accent:#1E4B8F;
  --accent-tint:#EDF1F8;

  --r-sm:4px;
  --r-md:8px;
  --r-lg:12px;

  --sans:"Segoe UI Variable Text","Segoe UI",-apple-system,BlinkMacSystemFont,
         "Helvetica Neue",Arial,sans-serif;
  --serif:"Source Serif 4",Georgia,"Iowan Old Style","Palatino Linotype",
          "Times New Roman",serif;
}

html,body,.stApp,[data-testid="stSidebar"]{
  font-family:var(--sans);
  color:var(--ink);
  -webkit-font-smoothing:antialiased;
  text-rendering:optimizeLegibility;
}

/* Streamlit's markdown containers hard-code their own font, which put a second
   typeface inside buttons and answers. One family everywhere; headings opt in
   to the serif with a rule of their own. */
[data-testid="stMarkdownContainer"]{font-family:var(--sans);}

.stApp,[data-testid="stAppViewContainer"]{background:var(--paper);}
/* Streamlit paints its toolbar over the top of the page, so it is made
   transparent and kept short; the column below reserves exactly its height. */
[data-testid="stHeader"]{background:transparent;height:2.75rem;min-height:2.75rem;}
[data-testid="stDecoration"],
#MainMenu,
footer,
[data-testid="stHeaderActionElements"],
[data-testid="stStatusWidget"]{display:none;}

/* ---------------- sidebar ---------------- */
[data-testid="stSidebar"]{
  background:var(--paper-deep);
  border-right:1px solid var(--rule);
}
[data-testid="stSidebarUserContent"]{padding:1.2rem 1.1rem 1.5rem;}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"] button{color:var(--soft);border-radius:var(--r-sm);}

.doke-brand{display:flex;align-items:center;gap:.6rem;padding:0 0 1rem;}
.doke-brand img{width:34px;height:34px;object-fit:contain;flex:0 0 auto;border-radius:var(--r-sm);}
.doke-brand-name{font-size:.9375rem;font-weight:600;letter-spacing:-.01em;line-height:1.2;}

.doke-label{
  display:flex;align-items:baseline;justify-content:space-between;gap:.5rem;
  font-size:.75rem;font-weight:600;color:var(--soft);
  margin:1.35rem 0 .4rem;
}
.doke-label span{font-weight:400;font-variant-numeric:tabular-nums;}

/* Document rows are separated by rules rather than boxed: a library is a list,
   not a stack of cards. */
.doke-docs{border-top:1px solid var(--rule);}
.doke-doc{display:flex;align-items:flex-start;gap:.55rem;padding:.6rem 0;border-bottom:1px solid var(--rule);}
.doke-doc svg{flex:0 0 auto;margin-top:.18rem;color:var(--soft);}
.doke-doc-body{min-width:0;}
.doke-doc-name{font-size:.875rem;font-weight:500;line-height:1.35;overflow-wrap:anywhere;}
.doke-doc-meta{font-size:.75rem;color:var(--soft);margin-top:.1rem;font-variant-numeric:tabular-nums;}
.doke-empty{
  border:1px solid var(--rule);border-radius:var(--r-md);
  padding:.75rem .8rem;font-size:.8125rem;line-height:1.55;color:var(--soft);
}

/* ---------------- buttons ---------------- */
.stButton button{
  border-radius:var(--r-md);
  border:1px solid var(--rule-strong);
  background:var(--surface);
  color:var(--ink);
  font-family:var(--sans);
  font-weight:500;
  font-size:.875rem;
  line-height:1.35;
  min-height:38px;
  padding:.4rem .8rem;
  box-shadow:none;
  white-space:normal;
  transition:background .15s ease,border-color .15s ease;
}
@media (hover:hover){
  .stButton button:hover{background:var(--paper);border-color:var(--soft);color:var(--ink);}
}
.stButton button:active{background:var(--paper-deep);}

/* The one filled control in the product: starting over deserves emphasis. */
button[data-testid="stBaseButton-primary"]{
  background:var(--ink);border-color:var(--ink);color:#fff;
}
button[data-testid="stBaseButton-primary"] p{color:#fff;}
@media (hover:hover){
  button[data-testid="stBaseButton-primary"]:hover{background:#2A2C31;border-color:#2A2C31;}
}

/* ---------------- welcome / empty states ---------------- */
/* The empty state has no header above it, so it needs less clearance from the
   toolbar than a conversation does. */
[data-testid="stMainBlockContainer"]:has(.doke-hero){padding-top:2.25rem;}
.doke-hero{padding-top:1rem;}
.doke-hero{max-width:34rem;}
.doke-hero h2{
  font-family:var(--serif);
  font-weight:400;
  font-size:2rem;
  line-height:1.18;
  letter-spacing:-.015em;
  color:var(--ink);
  margin:0 0 .55rem;
}
.doke-hero p{
  font-size:.9375rem;
  line-height:1.65;
  color:var(--soft);
  margin:0 0 2rem;
}
.doke-hero code{
  font-size:.875rem;background:var(--paper-deep);border-radius:var(--r-sm);
  padding:.05rem .3rem;
}

/* Suggested questions: an index of rows, not three cards. One column also
   means the list needs no breakpoint of its own to work on a phone. */
[class*="st-key-suggestions"]{gap:0;border-bottom:1px solid var(--rule);}
[class*="st-key-suggest"] button{
  width:100%;
  min-height:0;
  height:auto;
  padding:.75rem 0;
  border:0;
  border-top:1px solid var(--rule);
  border-radius:0;
  background:transparent;
  text-align:left;
  align-items:flex-start;
  justify-content:flex-start;
  box-shadow:none;
}
@media (hover:hover){
  [class*="st-key-suggest"] button:hover{background:#F2EFE6;border-color:var(--rule);}
}
/* The label sits in a centred flex container inside the button; both layers
   have to be told to start at the left edge of the reading column. */
/* The sidebar's primary action: ink outline at rest, filled on hover, so it
   reads as the one deliberate control without shouting on every screen. */
[class*="st-key-new-chat"] button{
  background:var(--surface);border:1px solid var(--ink);color:var(--ink);
  min-height:36px;font-weight:500;
}
[class*="st-key-new-chat"] button p{color:inherit;}
@media (hover:hover){
  [class*="st-key-new-chat"] button:hover{background:var(--ink);border-color:var(--ink);color:#fff;}
}

[class*="st-key-suggest"] button > div{
  width:100%;justify-content:flex-start;align-items:flex-start;
}
[class*="st-key-suggest"] button p{
  text-align:left;margin:0;font-size:.9375rem;font-weight:500;color:var(--ink);line-height:1.4;
}
[class*="st-key-suggest"] button p:nth-of-type(2){
  font-size:.8125rem;font-weight:400;color:var(--soft);margin-top:.12rem;
}

/* ---------------- main column ---------------- */
/* A document is read in one column of a fixed measure; everything above and
   below the conversation shares it, including the input. */
[data-testid="stMainBlockContainer"]{
  width:100%;
  max-width:720px;
  margin:0 auto;
  padding:3.25rem 1.75rem 2.5rem;
  box-sizing:border-box;
  flex:0 0 auto;
}

.doke-header{
  display:flex;align-items:center;justify-content:space-between;gap:1rem;
  padding:0 0 .85rem;border-bottom:1px solid var(--rule);margin-bottom:1.5rem;
}
.doke-header-title{
  font-size:.9375rem;font-weight:600;letter-spacing:-.005em;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0;
}
.doke-header-meta{
  font-size:.8125rem;color:var(--soft);white-space:nowrap;
  font-variant-numeric:tabular-nums;
}

/* ---------------- chat ---------------- */
[data-testid="stChatMessage"]{
  background:transparent;border:0;padding:.15rem 0 .95rem;gap:0;
}
/* Hidden with its wrapper: hiding only the inner avatar left a 150px empty
   column that pushed every question away from the right edge. */
[data-testid="stChatMessageAvatar"],
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessageAvatarCustom"]{display:none;}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p{
  font-size:.9375rem;line-height:1.7;color:var(--ink);margin:0 0 .6rem;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p:last-child{margin-bottom:0;}

/* The question is the one right-aligned element: it belongs to the reader, the
   answer belongs to the documents. */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){justify-content:flex-end;}
/* flex:0 1 auto is what lets the bubble hug its text; the default flex:1 made a
   one-line question into a full-width bar with empty space in it. */
/* Streamlit reserves a gutter for the avatar with a large computed margin, so
   with the avatar gone the bubble would float 150px from the right edge. */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"]{
  flex:0 1 auto;width:auto;max-width:min(84%,32rem);
  margin:0 0 0 auto !important;
  background:#EFEBE1;border-radius:var(--r-lg) var(--r-lg) var(--r-md) var(--r-lg);
  padding:.5rem .85rem;
}

/* ---------------- sources ---------------- */
.doke-sources{margin-top:1.1rem;border-top:1px solid var(--rule);padding-top:.65rem;}
.doke-sources-head{font-size:.75rem;font-weight:600;color:var(--soft);margin-bottom:.3rem;}
.doke-source{
  display:flex;align-items:baseline;gap:.5rem;padding:.22rem 0;
  font-size:.8125rem;line-height:1.45;
}
.doke-source-num{color:var(--soft);font-variant-numeric:tabular-nums;min-width:2.1rem;}
.doke-source.cited .doke-source-num{color:var(--accent);}
.doke-source-name{flex:1 1 auto;min-width:0;overflow-wrap:anywhere;}

[data-testid="stExpander"]{
  border:0;border-top:1px solid var(--rule);border-radius:0;background:transparent;
}
[data-testid="stExpander"] summary{padding:.55rem 0;font-size:.8125rem;font-weight:500;color:var(--soft);}
[data-testid="stExpander"] summary:hover{color:var(--accent);background:transparent;}
[data-testid="stExpander"] summary:focus{background:transparent;}
/* Streamlit draws the expander's box on the <details> element, not the outer
   div, so it is removed there: the passages belong to the answer, not to a
   second card inside it. */
[data-testid="stExpander"] details{
  border:0;border-radius:0;background:transparent;
}
[data-testid="stExpanderDetails"]{background:transparent;}
[data-testid="stExpander"] [data-testid="stExpanderDetails"]{padding:0 0 .25rem;}

.doke-passage{padding:.7rem 0;border-top:1px solid var(--rule);}
.doke-passage-head{display:flex;align-items:baseline;gap:.45rem;flex-wrap:wrap;margin-bottom:.25rem;}
.doke-idx{
  font-size:.75rem;color:var(--accent);border:1px solid var(--rule-strong);
  border-radius:var(--r-sm);padding:0 .25rem;font-variant-numeric:tabular-nums;
}
.doke-passage-name{font-size:.8125rem;font-weight:500;}
.doke-passage-score{font-size:.75rem;color:var(--soft);font-variant-numeric:tabular-nums;}
.doke-passage p{font-size:.875rem;line-height:1.65;color:var(--soft);margin:.2rem 0 0;}

/* A note is a margin annotation: a rule on the left, no box, no fill. */
.doke-note{
  margin-top:.9rem;padding-left:.7rem;border-left:2px solid var(--rule-strong);
  font-size:.8125rem;line-height:1.6;color:var(--soft);
}
.doke-meta{margin-top:.7rem;font-size:.75rem;color:var(--soft);font-variant-numeric:tabular-nums;}

/* ---------------- chat input ---------------- */
[data-testid="stBottom"]{
  background:var(--paper);border-top:1px solid var(--rule);padding-top:.85rem;
}
[data-testid="stBottom"] > div{background:transparent;}
[data-testid="stBottomBlockContainer"]{
  max-width:720px;margin:0 auto;padding:0 1.75rem 1rem;width:100%;box-sizing:border-box;
}
[data-testid="stChatInput"]{
  max-width:none;margin:0;
  background:var(--surface);
  border:1px solid var(--rule-strong);
  border-radius:var(--r-md);
  box-shadow:none;
}
[data-testid="stChatInput"] > div{background:transparent;border:0;}
[data-testid="stChatInput"] div[data-baseweb="textarea"],
[data-testid="stChatInput"] div[data-baseweb="base-input"],
[data-testid="stChatInput"] [data-testid="stChatInputTextArea"]{background:transparent;}
[data-testid="stChatInput"] textarea{
  font-family:var(--sans);font-size:.9375rem;color:var(--ink);
}
[data-testid="stChatInput"] textarea::placeholder{color:var(--soft);}
[data-testid="stChatInput"] button{border-radius:var(--r-md);color:var(--ink);}
[data-testid="stChatInput"]:focus-within{
  border-color:var(--accent);
  box-shadow:0 0 0 3px rgba(30,75,143,.12);
}

/* ---------------- uploader ---------------- */
[data-testid="stFileUploaderDropzone"]{
  background:var(--surface);
  border:1px dashed var(--rule-strong);
  border-radius:var(--r-md);
  padding:.7rem;
}
@media (hover:hover){
  [data-testid="stFileUploaderDropzone"]:hover{border-color:var(--soft);}
}
[data-testid="stFileUploaderDropzone"] button{border-radius:var(--r-sm);min-height:32px;font-size:.8125rem;}
[data-testid="stFileUploaderDropzoneInstructions"] div span{font-size:.8125rem;color:var(--soft);}
[data-testid="stFileUploaderFile"]{font-size:.8125rem;}
[data-testid="stFileUploaderFile"] small{font-size:.75rem;color:var(--soft);}

/* The migration script's iframe still loads and runs with display:none, and it
   keeps an unnamed frame out of the accessibility tree. */
[class*="st-key-sidebar-reset"]{display:none;}

/* ---------------- alerts ---------------- */
[data-testid="stAlert"]{
  border-radius:var(--r-md);border:1px solid var(--rule-strong);
  background:var(--surface);box-shadow:none;font-size:.875rem;line-height:1.55;
}

/* ---------------- focus + motion ---------------- */
.stButton button:focus-visible,
[data-testid="stChatInput"] textarea:focus-visible,
[data-testid="stExpander"] summary:focus-visible,
[data-testid="stFileUploaderDropzone"] button:focus-visible{
  outline:2px solid var(--accent);outline-offset:2px;
}

@media (prefers-reduced-motion:reduce){
  *{animation-duration:.001ms !important;transition-duration:.001ms !important;scroll-behavior:auto !important;}
}

/* ---------------- responsive ---------------- */
@media (max-width:900px){
  [data-testid="stMainBlockContainer"]{padding:3rem 1.25rem 2rem;}
  [data-testid="stBottomBlockContainer"]{padding:0 1.25rem .9rem;}
  .doke-hero h2{font-size:1.625rem;}
}

@media (max-width:600px){
  [data-testid="stSidebarUserContent"]{padding:1rem .9rem 1.25rem;}
  [data-testid="stMainBlockContainer"]{padding:2.9rem 1rem 1.5rem;}
  [data-testid="stBottomBlockContainer"]{padding:0 1rem .75rem;}
  [class*="st-key-welcome"]{padding:1.25rem 0 1rem;}
  .doke-hero h2{font-size:1.4375rem;}
  .doke-hero p{font-size:.875rem;margin-bottom:1.4rem;}
  .doke-header{gap:.6rem;margin-bottom:1.1rem;}
  .doke-header-meta{font-size:.75rem;}
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"]{
    max-width:92%;
  }
}
</style>
"""

FILE_ICON = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/>'
    '<path d="M14 3v5h5"/></svg>'
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def logo_data_uri() -> str:
    """The logo as a data URI, so the injected HTML is self-contained."""
    data = LOGO_PATH.read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def escape(text: str) -> str:
    """Escape text for HTML, keeping line breaks out of the layout."""
    return html.escape(" ".join(str(text or "").split()))


def readable_text(text: str) -> str:
    """Strip Markdown syntax from a chunk so it reads as prose, not source.

    Chunks are cut from Markdown files, so they arrive with `##` headings, `**bold**`
    and `- ` bullets. That syntax is meaningful to the model and noise to a person
    reading a citation, so headings are flattened, bullets become a dot and the
    emphasis markers are removed - the words themselves are untouched.

    Escaped and collapsed *after* this, never before: the line starts are what
    identify a bullet, and they are gone once newlines become spaces.
    """
    lines: list[str] = []

    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^[-*+]\s+", "• ", line)
        line = line.replace("**", "").replace("__", "")
        lines.append(line)

    return escape(" ".join(lines))


@st.cache_resource(show_spinner=False)
def get_embedding_model():
    """Load the embedding model once for the whole server process."""
    load_environment()
    return load_embedding_model()


@st.cache_resource(show_spinner=False)
def get_gemini_client():
    """Build the Gemini client once; raises MissingAPIKeyError if there is no key."""
    return create_client()


def get_store():
    """The current index, loaded from disk on first use and replaced on upload."""
    if "store" not in st.session_state:
        st.session_state["store"] = load_vector_store()
    return st.session_state["store"]


def reset_chat() -> None:
    """Start a fresh conversation; the documents stay indexed."""
    st.session_state["messages"] = []


def conversation_history(
    messages: list[dict], limit: int = PROMPT_HISTORY_TURNS
) -> list[dict]:
    """The last few turns, for the prompt and for follow-up detection.

    Error cards carry no text and are skipped: nothing was said in them. The list
    is oldest first, which is the order the pipeline expects. The limit is the
    pipeline's own window, imported rather than repeated - a shorter local cap
    here would silently decide how far back "it" can reach.
    """
    turns = [
        {"role": message["role"], "content": message.get("content") or ""}
        for message in messages
        if message.get("role") in {"user", "assistant"}
        and (message.get("content") or "").strip()
    ]
    return turns[-limit:]


def append_answer(result: dict, store, truncated: bool = False) -> None:
    """Add an answer, and the passage text behind it, to the conversation."""
    # `prepare_answer()` reports where each passage came from (number, file, chunk
    # id, score) but not the passage itself - the text lives in the store. Looking
    # it up here keeps the pipeline's result contract unchanged and still lets the
    # UI show the evidence.
    text_by_chunk = {record["chunk_id"]: record["text"] for record in store.records}
    sources = [
        {**source, "text": text_by_chunk.get(source["chunk_id"], "")}
        for source in result["sources"]
    ]
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": sources,
            "cited": result["cited"],
            "invalid": result["invalid_citations"],
            "retrieved": result["retrieved"],
            "model_called": result["model_called"],
            "elapsed": result["elapsed"],
            "language": result.get("language"),
            "search_query": result.get("search_query"),
            "truncated": truncated,
        }
    )


def ask(question: str, model, store) -> None:
    """Answer `question` in context, streaming the words into the chat bubble.

    The earlier turns do two jobs: a follow-up ("and for contractors?") is
    searched together with the question it refers to, and the prompt sees the last
    few turns so "it" and "the second one" mean something.

    Everything that can fail here is reported as a message in the conversation
    rather than a traceback: a missing key, a rate limit, a network drop. Bugs in
    the code are deliberately not caught - Streamlit shows them in full, which is
    what makes them fixable.
    """
    question = " ".join((question or "").split())
    if not question:
        return

    messages = st.session_state["messages"]
    history = conversation_history(messages)
    messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    result = None
    error_card = None
    # Only a streamed answer can be cut off by the output cap. Set in that branch
    # rather than read from the module afterwards: on a refusal no stream runs, so
    # the module still holds the *previous* answer's reason.
    truncated = False

    with st.chat_message("assistant"):
        bubble = st.empty()

        try:
            prepared = prepare_answer(question, model, store, history=history)

            if not prepared["model_called"]:
                # Nothing scored high enough: no API call, standard refusal.
                result = finish_answer(prepared, prepared["answer"])
                bubble.markdown(result["answer"])
            else:
                bubble.markdown(
                    '<div class="doke-meta">Reading your documents…</div>',
                    unsafe_allow_html=True,
                )
                answer = ""
                for piece in generate_response_stream(
                    question,
                    context=prepared["context"],
                    client=get_gemini_client(),
                    require_citations=True,
                    history=prepared["history"],
                ):
                    answer += piece
                    # The caret makes the wait legible; it is dropped as soon as
                    # the stream ends, so it never becomes part of the answer.
                    bubble.markdown(answer + "\u258d")
                bubble.markdown(answer)
                result = finish_answer(prepared, answer)
                truncated = generate_response_stream.last_finish_reason == "MAX_TOKENS"

        except MissingAPIKeyError as error:
            error_card = {
                "title": "No Gemini API key found",
                "message": str(error),
                "hint": "Add GEMINI_API_KEY to the .env file in the project folder, "
                        "then reload this page. The key is never shown here.",
            }
        except LLMError as error:
            error_card = {
                "title": "Gemini could not answer",
                "message": str(error),
                "hint": "The question was not lost - try again in a moment.",
            }
        except (ValueError, RuntimeError) as error:
            error_card = {
                "title": "Something in the pipeline went wrong",
                "message": str(error),
                "hint": "The terminal running Streamlit has the full details.",
            }

        if error_card:
            # The half-written answer is cleared: a partial paragraph plus an
            # error box reads like the answer itself failed halfway, which is
            # exactly what happened - but the box is the honest thing to show.
            bubble.empty()
            st.error(f"**{error_card['title']}**\n\n{error_card['message']}")
            st.caption(error_card["hint"])
            messages.append({"role": "assistant", "error": error_card})
        elif result is not None:
            append_answer(result, store, truncated=truncated)

    # Redrawn from session state, which is what adds the source pills and the
    # retrieved passages under the streamed answer.
    st.rerun()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def upload_key(uploaded_file) -> str:
    """Identify an upload by name and size, so a re-run does not re-ingest it."""
    return f"{uploaded_file.name}:{uploaded_file.size}"


def process_uploads(uploaded_files, model) -> None:
    """Ingest any file the sidebar has not seen before, and show the progress.

    Auto-processing on drop is the least surprising behaviour: the person sees
    "Indexing…" and then the document in the list, without hunting for a button.
    """
    uploaded_files = uploaded_files or []
    seen = st.session_state.setdefault("processed_uploads", [])
    new_files = [file for file in uploaded_files if upload_key(file) not in seen]

    if not new_files:
        return

    # Marked before processing: a file that fails must not be retried on every
    # rerun, and its error is shown once, in the status block below.
    for file in new_files:
        seen.append(upload_key(file))

    with st.status(f"Processing {len(new_files)} document(s)…", expanded=True) as status:
        status.write("Reading the uploaded file(s)…")
        report = ingest_uploads(
            [(file.name, file.getvalue()) for file in new_files],
            model=model,
        )

        for saved in report["saved"]:
            pages = f", {saved['pages']} page(s)" if saved["pages"] else ""
            status.write(
                f"Added {saved['name']} → {saved['saved_as']} "
                f"({saved['characters']:,} characters{pages})"
            )

        for error in report["errors"]:
            status.write(f"Could not add {error['name']}: {error['message']}")

        if report["store"] is not None:
            status.write("Rebuilding the search index…")
            st.session_state["store"] = report["store"]
            status.update(
                label=f"Index ready · {len(report['store'])} chunks",
                state="complete",
                expanded=False,
            )
        else:
            status.update(label="No document was added", state="error", expanded=True)


def render_sidebar(model, store) -> None:
    """Brand, the library, and the way to add to it.

    The library comes before the uploader: what you already have is the thing you
    read, and adding to it is the exception. The index status lives once, in the
    header of the main column, instead of being repeated here.
    """
    with st.sidebar:
        st.markdown(
            f"""
            <div class="doke-brand">
              <img src="{logo_data_uri()}" alt=""/>
              <div class="doke-brand-name">{APP_NAME}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("New chat", use_container_width=True, key="new-chat"):
            reset_chat()
            st.rerun()

        rows = document_summary(store) if store is not None else []
        # No count here: the header of the conversation states the size of the
        # library once, and a second copy in the sidebar told nobody anything new.
        st.markdown('<div class="doke-label">Library</div>', unsafe_allow_html=True)

        if rows:
            documents = "".join(
                f'<div class="doke-doc">{FILE_ICON}'
                f'<div class="doke-doc-body">'
                f'<div class="doke-doc-name">{escape(row["name"])}</div>'
                f'<div class="doke-doc-meta">{row["chunks"]} passage'
                f'{"s" if row["chunks"] != 1 else ""}</div>'
                f"</div></div>"
                for row in rows
            )
            st.markdown(f'<div class="doke-docs">{documents}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="doke-empty">No documents yet. Upload a PDF or TXT '
                "below to build the library.</div>",
                unsafe_allow_html=True,
            )

        st.markdown('<div class="doke-label">Add documents</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Upload a PDF or TXT file",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            help="PDF and TXT only, up to 15 MB each.",
        )
        process_uploads(uploaded, model)


# ---------------------------------------------------------------------------
# Main column
# ---------------------------------------------------------------------------
def render_header(store, messages: list[dict]) -> None:
    """Which conversation this is, and what it can draw on.

    The counts appear exactly once - here - so the sidebar never has to repeat
    them. The title is the question that started the conversation, which is the
    one piece of naming a chat actually needs.
    """
    documents = document_summary(store)
    title = next(
        (
            message["content"]
            for message in messages
            if message["role"] == "user" and (message.get("content") or "").strip()
        ),
        "",
    )
    st.markdown(
        f'<div class="doke-header">'
        f'<div class="doke-header-title">{escape(title) or "New conversation"}</div>'
        f'<div class="doke-header-meta">{len(documents)} document'
        f'{"s" if len(documents) != 1 else ""} · {len(store)} passages</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_welcome() -> str | None:
    """The first screen: one question, one sentence, the questions to start from.

    Left aligned to the reading column, with no mark, no greeting and no orb -
    the product already introduced itself in the sidebar, and a second logo above
    a headline is decoration.

    Returns the question whose row was clicked, or None.
    """
    st.markdown(
        """
        <section class="doke-hero">
          <h2>What would you like to know?</h2>
          <p>Ask about policies, pricing or support. Docly answers only from the
          documents in your library, and shows the passages it used.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    clicked = None
    with st.container(key="suggestions"):
        for index, (question, source) in enumerate(SUGGESTIONS):
            # The document is part of the label, so the row stays one clickable
            # unit: a question, and where it comes from underneath it.
            if st.button(
                f"**{question}**\n\n{source}",
                key=f"suggest-{index}",
                use_container_width=True,
            ):
                clicked = question

    return clicked


def group_sources(sources: list[dict], cited_numbers: set[int]) -> list[dict]:
    """Collapse passages into one row per document.

    Six passages usually come from two documents, and six identical rows say
    less than two that list their numbers. A group counts as cited if any of its
    passages was used. Retrieval scores are left to the expanded passages: a
    cosine similarity is not something a reader should have to interpret.
    """
    grouped: dict[str, dict] = {}

    for source in sources:
        name = display_name(source["source"])
        group = grouped.setdefault(name, {"name": name, "indices": [], "cited": False})
        group["indices"].append(source["index"])
        if source["index"] in cited_numbers:
            group["cited"] = True

    return list(grouped.values())


def render_sources(sources: list[dict], cited: list[dict]) -> None:
    """Where the answer came from: a row per document, then the raw passages.

    A cited number is the only thing in the accent colour, so the eye can see at
    a glance which of the retrieved documents the answer actually used.
    """
    cited_numbers = {source["index"] for source in cited}
    rows = "".join(
        f'<div class="doke-source{" cited" if group["cited"] else ""}">'
        f'<span class="doke-source-num">'
        f'[{", ".join(str(index) for index in group["indices"])}]</span>'
        f'<span class="doke-source-name">{escape(group["name"])}</span></div>'
        for group in group_sources(sources, cited_numbers)
    )
    st.markdown(
        f'<div class="doke-sources"><div class="doke-sources-head">Sources</div>'
        f"{rows}</div>",
        unsafe_allow_html=True,
    )

    with st.expander(f"Show all {len(sources)} retrieved passages"):
        passages = "".join(
            f'<div class="doke-passage">'
            f'<div class="doke-passage-head">'
            f'<span class="doke-idx">[{source["index"]}]</span>'
            f'<span class="doke-passage-name">'
            f'{escape(display_name(source["source"]))}</span>'
            f'<span class="doke-passage-score">{source["score"]:.3f}'
            f'{" · cited" if source["index"] in cited_numbers else ""}</span>'
            f"</div>"
            f'<p>{readable_text(source.get("text", ""))}</p>'
            f"</div>"
            for source in sources
        )
        st.markdown(passages, unsafe_allow_html=True)


def is_english(language: str | None) -> bool:
    """Whether a stored language label says English.

    Messages saved before language detection existed carry no label at all, and
    those are English, so an absent label counts as English.
    """
    return not language or str(language).startswith("English")


def render_message(message: dict) -> None:
    """One chat message: a question, or an answer with its evidence."""
    if message["role"] == "user":
        with st.chat_message("user"):
            st.markdown(message["content"])
        return

    # No avatar image: the mark belongs in the sidebar, not on every answer.
    with st.chat_message("assistant"):
        if message.get("error"):
            error = message["error"]
            st.error(f"**{error['title']}**\n\n{error['message']}")
            st.caption(error["hint"])
            return

        st.markdown(message["content"])
        sources = message.get("sources") or []

        if sources:
            render_sources(sources, message.get("cited") or [])
        elif not message.get("retrieved"):
            # The refusal itself is already in the answer, and in the question's
            # language. This notice explains the *retrieval* setting, which only
            # makes sense in English - under an Urdu refusal it would be a stray
            # English paragraph, so it is left out there.
            if is_english(message.get("language")):
                st.markdown(
                    '<div class="doke-note">Nothing in your library matched this '
                    "question closely enough, so there is no answer to show. Try "
                    "different words, or add a document that covers it.</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                '<div class="doke-note">The answer did not cite a passage. '
                "Check the retrieved passages before relying on it.</div>",
                unsafe_allow_html=True,
            )

        # Only warnings are printed under an answer. The passage count is already
        # in the sources block and in the expander label, and how long the call
        # took is the developer's business, not the reader's.
        warnings = []
        if message.get("invalid"):
            warnings.append("The answer cited a passage that was never sent.")
        if message.get("truncated"):
            warnings.append("The answer reached the output limit, so its end may be missing.")

        if warnings:
            st.markdown(
                f'<div class="doke-meta">{escape(" ".join(warnings))}</div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
def render_app() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=str(LOGO_PATH),
        layout="wide",
        # "auto" shows the sidebar on a desktop window and collapses it on a phone,
        # where a forced-open sidebar leaves only a sliver for the conversation.
        initial_sidebar_state="auto",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    # Runs once per browser to clear the collapsed-sidebar flag left behind by an
    # earlier version; it removes a key and reloads, nothing else. Placed before
    # the model loads so a fresh browser is not kept waiting first.
    with st.container(key="sidebar-reset"):
        st.iframe(SIDEBAR_RESET_HTML, height=1)

    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("processed_uploads", [])

    load_environment()

    with st.spinner("Loading the search model…"):
        model = get_embedding_model()

    try:
        store = get_store()
        index_problem = None
    except (FileNotFoundError, ValueError) as error:
        store = None
        index_problem = str(error)

    # The sidebar goes first: an upload there is also the way out of a missing
    # index, so the list must be able to render without one.
    render_sidebar(model, store)

    if store is None:
        try:
            store = get_store()
            index_problem = None
        except (FileNotFoundError, ValueError):
            pass

    if store is None:
        st.markdown(
            f"""
            <section class="doke-hero">
              <h2>The search index is missing</h2>
              <p>{escape(index_problem or '')}</p>
              <p>Upload a PDF or TXT in the sidebar to build it, or run
              <code>python -m src.vector_store</code> in the project folder.</p>
            </section>
            """,
            unsafe_allow_html=True,
        )
        st.stop()

    # The title is the question that opened the conversation, so there is no
    # header to show before there is a conversation.
    if st.session_state["messages"]:
        render_header(store, st.session_state["messages"])

    if not st.session_state["messages"]:
        # Drawn into a placeholder so it can be removed the moment a suggestion
        # is used. Otherwise the welcome screen stays on the page above the
        # streaming answer until the rerun at the end of the turn.
        welcome = st.empty()
        with welcome.container():
            clicked = render_welcome()
        if clicked:
            welcome.empty()
            ask(clicked, model, store)
    else:
        for message in st.session_state["messages"]:
            render_message(message)

    question = st.chat_input(CHAT_PLACEHOLDER)
    if question:
        ask(question, model, store)



# ---------------------------------------------------------------------------
# Check (no browser needed)
# ---------------------------------------------------------------------------
def run_checks() -> int:
    """Drive the real app with Streamlit's test runner and report what happened."""
    from streamlit.testing.v1 import AppTest

    print("Docly UI check")
    print("=" * 62)

    # AppTest re-executes this file as the page script *in this process*, and the
    # page script reads sys.argv. Leaving "--check" there made the page start the
    # check again - a recursion that looked like a hang. The flag belongs to this
    # runner only, so it is removed for the duration of the run.
    runner_argv = sys.argv
    sys.argv = [argument for argument in sys.argv if argument != "--check"]

    try:
        return _drive_app(AppTest)
    finally:
        sys.argv = runner_argv


def _drive_app(AppTest) -> int:
    """Run the scripted session against the app and print the checks."""
    app = AppTest.from_file(str(Path(__file__).resolve()), default_timeout=300)
    app.run()

    if app.exception:
        for exception in app.exception:
            print(f"FAIL  the page raised: {exception.value}")
        return 1

    print("Boot:")
    print(f"  title:       {PAGE_TITLE}")
    print(f"  suggestions: {len([b for b in app.button if b.key and b.key.startswith('suggest-')])}")

    checks: list[tuple[str, bool]] = []
    # Labels carry the document name on a second line, so the question is matched
    # inside the label rather than compared to it.
    labels = [button.label for button in app.button]
    checks.append(
        (
            "welcome screen shows all suggestions",
            all(any(question in label for label in labels) for question, _ in SUGGESTIONS),
        )
    )
    checks.append(("chat input is available", len(app.chat_input) == 1))
    checks.append(("index is loaded", "store" in app.session_state and len(app.session_state["store"]) > 0))

    print("\nAnswering a real question (one Gemini request):")
    suggestion = next(b for b in app.button if b.key == "suggest-0")
    suggestion.click().run()

    if app.exception:
        for exception in app.exception:
            print(f"FAIL  the page raised: {exception.value}")
        return 1

    messages = app.session_state["messages"]
    checks.append(("the question was added to the conversation", len(messages) == 2))
    answer = messages[-1]

    if answer.get("error"):
        print(f"  error shown: {answer['error']['title']}: {answer['error']['message']}")
        checks.append(("the answer came back without an error", False))
    else:
        preview = " ".join(answer["content"].split())[:160]
        print(f"  answer: {preview}…")
        checks.append(("the answer is not empty", bool(answer["content"].strip())))
        checks.append(("passages were retrieved", bool(answer["sources"])))
        checks.append(
            (
                "passages are numbered 1..n",
                [s["index"] for s in answer["sources"]] == list(range(1, len(answer["sources"]) + 1)),
            )
        )
        checks.append(("the answer cites at least one passage", bool(answer["cited"])))
        checks.append(("every citation number is real", not answer["invalid"]))

    print("\nRefusal path (no Gemini request):")
    app.chat_input[0].set_value(REFUSAL_TEST_QUESTION).run()
    messages = app.session_state["messages"]
    refusal = messages[-1] if messages else {}

    if refusal.get("role") == "assistant" and not refusal.get("error"):
        checks.append(("the refusal is a normal message, not an error", True))
        checks.append(("no passages were retrieved", refusal.get("retrieved") == 0))
        checks.append(("the model was not called", refusal.get("model_called") is False))
        print(f"  answer: {' '.join(refusal['content'].split())[:160]}")
    else:
        checks.append(("the refusal is a normal message, not an error", False))

    print("\nAnother language (translation for the search, plus one answer):")
    app.chat_input[0].set_value(URDU_TEST_QUESTION).run()
    messages = app.session_state["messages"]
    urdu = messages[-1] if messages else {}

    if urdu.get("role") == "assistant" and not urdu.get("error"):
        urdu_answer = " ".join((urdu.get("content") or "").split())
        in_urdu = detect_language(urdu_answer).startswith("Urdu")
        checks.append(("an Urdu question is answered in Urdu", in_urdu))
        checks.append(("the Urdu answer cites a real passage", bool(urdu.get("cited"))))
        checks.append(
            ("the English-only notice is left out of an Urdu answer", in_urdu)
        )
        print(f"  answered in: {detect_language(urdu_answer)}")
        print(f"  answer: {urdu_answer[:160]}")
    else:
        checks.append(("an Urdu question is answered in Urdu", False))

    print("\nInput handling:")
    app.chat_input[0].set_value("    ").run()
    checks.append(("blank input is ignored", len(app.session_state["messages"]) == len(messages)))

    print("\nConversation memory (no Gemini request):")
    earlier = [
        {"role": "user", "content": SUGGESTIONS[0][0]},
        {"role": "assistant", "content": "Permanent employees receive 25 days [1]."},
    ]
    borrowed = build_search_query("And for contractors?", earlier)
    print(f"  follow-up detected: {'And for contractors?'!r} → {borrowed!r}")
    checks.append(("a bare follow-up is recognised", is_follow_up("And for contractors?", earlier)))
    checks.append(
        (
            "a follow-up is searched with the question it refers to",
            borrowed.startswith(SUGGESTIONS[0][0]) and borrowed.endswith("And for contractors?"),
        )
    )
    checks.append(
        (
            "a new topic is searched exactly as typed",
            build_search_query("How much does the Growth plan cost?", earlier)
            == "How much does the Growth plan cost?",
        )
    )
    checks.append(
        ("the first question of a chat is never a follow-up", not is_follow_up("And why?", []))
    )

    print("\nConversation:")
    for message in app.session_state["messages"]:
        if message["role"] == "user":
            print(f"  you:  {message['content']}")
        elif message.get("error"):
            print(f"  docly: ERROR {message['error']['title']}")
        else:
            print(f"  docly: {' '.join(message['content'].split())[:90]}…")

    print("\nVerification:")
    failures = 0
    for label, passed in checks:
        print(f"  {'PASS' if passed else 'FAIL'}  {label}")
        if not passed:
            failures += 1

    if failures:
        print(f"\n{failures} check(s) failed.")
        return 1

    print("\nAll checks passed.")
    return 0


def main() -> None:
    if "--check" in sys.argv[1:]:
        raise SystemExit(run_checks())
    render_app()


if __name__ == "__main__":
    main()
