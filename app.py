import os
from datetime import datetime

import streamlit as st

from document_processor import DocumentProcessor, SUPPORTED
from limits import DailyLimit, get_limit
from query_engine import BRIEF_TYPES, NOTES_BATCH_CHARS, QUICK_BRIEF_CHARS, REPORT_FOCUS, EngineError, QueryEngine
from vector_store import VectorStoreManager, load_embeddings

MAX_FILES = 10
MAX_CHARS = 1_500_000        # about 600 pages, more would be slow on a small server
MAX_SHARED_SECTIONS = 6      # longest whole-document brief that visitors can make with the owner's key

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="DocIntel Pro | Cited Document Intelligence", layout="wide", page_icon="📄")

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        width: 100%; border-radius: 10px; height: 3em;
        background-color: #4A90E2 !important; color: white !important; font-weight: bold; border: none;
    }
    .stDownloadButton>button { background-color: #28a745 !important; color: white !important; }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return load_embeddings()


def secret(name):
    try:
        return st.secrets.get(name, "") or os.environ.get(name, "")
    except Exception:          # no secrets file configured
        return os.environ.get(name, "")


@st.cache_resource
def daily_limit():
    return DailyLimit()


def take_turn(kind):
    """Counts a question or a brief. Returns a message if a limit is reached. Visitors with their own key have none."""
    if st.session_state.own_key:
        return None
    used = st.session_state.used.get(kind, 0)
    if used >= get_limit(kind + "_PER_VISIT"):
        reached = "You have reached the limit for this visit."
    elif not daily_limit().take(kind + "_PER_DAY"):
        reached = "The limit for today is reached."
    else:
        st.session_state.used[kind] = used + 1
        return None
    return reached + " To go on, add your own Groq API key in the Control Panel."


def connect(engine, key):
    """Gives the engine the key that is active now."""
    if st.session_state.engine_key != key:
        engine.initialize_llm(key, model=secret("GROQ_MODEL") or None, brief_model=secret("GROQ_BRIEF_MODEL") or None)
        st.session_state.engine_key = key


def explain(exc):
    if isinstance(exc, EngineError):
        return str(exc)
    print("Unexpected error: %s: %s" % (exc.__class__.__name__, exc))
    return "Something went wrong. Please try again."


def show_text(text):
    """Dollar signs would start a formula, and an image could send data to another website."""
    st.markdown(text.replace("$", "\\$").replace("![", "!\\["))


def quote_badge(check):
    if not check or not check.get("total"):
        return
    for quote, cited, real in check.get("misplaced", []):
        st.warning('Page check: "%s" is not at %s. It is at %s.' % (quote, cited, real))
    if check["missing"]:
        st.warning("Quote check: %d of %d quotes found in your documents. Not found: %s"
                   % (check["found"], check["total"], "; ".join('"%s"' % q for q in check["missing"])))
    else:
        n = check["total"]
        st.caption("✅ Quote check: %s found word for word in your documents."
                   % ("the quote was" if n == 1 else "all %d quotes were" % n))


def fact_badge(check):
    if not check or not check.get("total"):
        return
    if check["problems"]:
        st.warning("Number check: %d of %d facts have a value that is not in their own evidence quote. "
                   "Check these against the source: %s" % (
                       len(check["problems"]), check["total"],
                       "; ".join("%s (%s)" % (f, v) for f, v, _ in check["problems"])))
    else:
        st.caption("✅ Number check: every value in the facts table appears in its evidence quote.")


def check_lines(res):
    """Plain-text check results for the downloaded file."""
    q, f = res.get("quote_check") or {}, res.get("fact_check") or {}
    lines = []
    if q.get("total"):
        lines.append("- Quote check: %d of %d quotes found word for word in the documents." % (q["found"], q["total"]))
        lines += ['  - NOT FOUND: "%s"' % m for m in q["missing"]]
        lines += ['  - WRONG PLACE: "%s" is not at %s but at %s' % m for m in q["misplaced"]]
    if f.get("total"):
        lines.append("- Number check: %d of %d facts have values that appear in their evidence quote."
                     % (f["total"] - len(f["problems"]), f["total"]))
        lines += ["  - CHECK: %s (%s): %s" % p for p in f["problems"]]
    return "\n".join(lines) or "- No quotes or fact tables to check."


def show_sources(sources):
    if not sources:
        return
    with st.expander("📎 Sources (%d passages)" % len(sources)):
        for s in sources:
            st.markdown("**[%s %s]**" % (s["file"], s["loc"]))
            st.text(s["content"])


# --- 2. STATE ---
for key, default in {"messages": [], "query_engine": None, "brief": None, "doc_info": None,
                     "used": {}, "own_key": False, "engine_key": None}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# --- 3. SIDEBAR ---
with st.sidebar:
    st.title("📄 Control Panel")
    # The owner's key stays on the server. It must never be the value of an input box,
    # because the browser of every visitor would receive it.
    owner_key = secret("GROQ_API_KEY")
    if owner_key:
        with st.expander("Use your own Groq key (no limits)"):
            own_key = st.text_input("Groq API Key", type="password", help="Get one at console.groq.com/keys").strip()
    else:
        own_key = st.text_input("Groq API Key", type="password", help="Get one at console.groq.com/keys").strip()
        if not own_key:
            st.info("Add a Groq API key to start.")
    api_key = own_key or owner_key
    st.session_state.own_key = bool(own_key)
    st.divider()
    uploads = st.file_uploader("Upload documents", type=[e.lstrip(".") for e in SUPPORTED],
                               accept_multiple_files=True,
                               help="PDF, Word (.docx/.doc), TXT or Markdown. Several files at once.")
    st.caption("Parts of your documents are sent to Groq, so don't upload private files.")

    if uploads and api_key and st.button("⚡ Process & Analyze"):
        result = None
        if len(uploads) > MAX_FILES:
            st.error("Please upload at most %d files at once." % MAX_FILES)
        else:
            with st.spinner("Reading documents..."):
                result = DocumentProcessor().process_uploads([(up.name, up.getvalue()) for up in uploads])
        if result and not result.chunks:
            for name, err in result.failures.items():
                st.error("%s could not be read: %s" % (name, err))
            if result.no_text:
                st.error("No readable text found. Scanned PDFs need OCR before they can be analysed.")
            elif not result.failures:
                st.error("The files are empty.")
        elif result and sum(len(d.page_content) for d in result.units) > MAX_CHARS:
            st.error("These documents are too long together (about 600 pages is the limit). Upload fewer at once.")
        elif result:
            with st.spinner("Building search index..."):
                store = VectorStoreManager(embeddings=get_embeddings()).create_vector_store(result.chunks)
            st.session_state.query_engine = QueryEngine(store, units=result.units)
            st.session_state.engine_key = None
            st.session_state.messages, st.session_state.brief = [], None
            st.session_state.doc_info = {
                "files": sorted({d.metadata["source"] for d in result.units}),
                "units": len(result.units), "no_text": result.no_text, "failures": result.failures,
            }
            st.success("Analysis complete!")

    info = st.session_state.doc_info
    if info:
        st.divider()
        st.markdown("**Loaded:** " + ", ".join(info["files"]))
        for name, pages in info["no_text"].items():
            st.warning("%s: little or no text on %s (scanned or blank). Scanned pages need OCR." % (name, ", ".join(pages)))
        for name, err in info["failures"].items():
            st.error("%s could not be read: %s" % (name, err))

# --- 4. MAIN ---
st.title("📄 DocIntel Pro")
st.caption("Answers come only from your documents, with the file and page for every claim.")
tab_chat, tab_brief = st.tabs(["💬 Ask your documents", "📊 Executive brief"])

with tab_chat:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            show_text(m["content"])
            if m["role"] == "assistant":
                quote_badge(m.get("quote_check"))
                fact_badge(m.get("fact_check"))
                show_sources(m.get("sources"))

    if prompt := st.chat_input("Ask a question about your documents...", max_chars=1000):
        engine = st.session_state.query_engine
        if not engine:
            st.error("Upload and process a document first.")
        elif not api_key:
            st.error("Add a Groq API key in the Control Panel first.")
        elif limit := take_turn("QUESTIONS"):
            st.warning(limit)
        else:
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                show_text(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Searching your documents..."):
                    try:
                        connect(engine, api_key)
                        res = engine.query(prompt, history=history)
                    except Exception as exc:
                        st.error(explain(exc))
                        st.session_state.messages.pop()
                        res = None
                if res:
                    show_text(res["answer"])
                    quote_badge(res["quote_check"])
                    fact_badge(res["fact_check"])
                    show_sources(res["sources"])
                    st.session_state.messages.append({"role": "assistant", "content": res["answer"],
                                                      "sources": res["sources"], "quote_check": res["quote_check"],
                                                      "fact_check": res["fact_check"]})

    if st.session_state.messages:
        transcript = "# DocIntel Q&A - %s\n\n" % datetime.now().strftime("%Y-%m-%d")
        for m in st.session_state.messages:
            if m["role"] == "user":
                transcript += "## Q: %s\n\n" % m["content"]
            else:
                transcript += m["content"] + "\n\n**Checks:**\n" + check_lines(m) + "\n\n"
        st.download_button("📥 Download Q&A (Markdown)", transcript,
                           file_name="DocIntel_QA_%s.md" % datetime.now().strftime("%H%M%S"), mime="text/markdown")

with tab_brief:
    st.header("One-click brief")
    engine = st.session_state.query_engine
    c1, c2 = st.columns(2)
    doc_type = c1.selectbox("Document type", list(BRIEF_TYPES.keys()))
    focus = c2.selectbox("Focus", list(REPORT_FOCUS.keys()),
                         disabled=doc_type != "Report or business document")
    coverage = "full"
    if engine and engine.total_chars() > QUICK_BRIEF_CHARS:
        sections = -(-engine.total_chars() // NOTES_BATCH_CHARS)
        if sections > MAX_SHARED_SECTIONS and not st.session_state.own_key:
            coverage = "quick"
            st.info("This document is long, so the brief uses its key passages only. "
                    "Add your own Groq API key in the Control Panel to read the whole document.")
        else:
            choice = st.radio("Coverage", ["Whole document (about %d sections, slower)" % sections,
                                           "Key passages only (fast, may miss things)"])
            coverage = "full" if choice.startswith("Whole") else "quick"
    st.caption("Report: summary, key facts, risks, contradictions and gaps, actions, open questions. "
               "Research paper: summary, claims, method, results, stated limitations and further work.")

    if st.button("🔍 Generate brief"):
        if not engine:
            st.error("Process a document first!")
        elif not api_key:
            st.error("Add a Groq API key in the Control Panel first.")
        elif limit := take_turn("BRIEFS"):
            st.warning(limit)
        else:
            bar = st.progress(0.0, text="Starting...")

            def progress(done, total, text):
                bar.progress(min(done / max(total, 1), 1.0), text=text)

            try:
                connect(engine, api_key)
                result = engine.executive_brief(focus, doc_type=doc_type, coverage=coverage, progress=progress)
                result["focus"] = focus if doc_type == "Report or business document" else None
                st.session_state.brief = result
                bar.progress(1.0, text="Done")
            except Exception as exc:
                bar.empty()
                st.error(explain(exc))

    brief = st.session_state.brief
    if brief:
        st.caption("Read: %s · Model: %s" % (brief.get("coverage", "?"), brief.get("model", "?")))
        if brief.get("truncated"):
            st.warning("Part of this brief was cut off because the model ran out of output tokens. "
                       "Generate it again, or try 'Key passages' for a shorter input.")
        if not brief.get("covers_whole_document"):
            st.info("This brief is based on selected passages, not the whole document. "
                    "Choose 'Whole document' for full coverage.")
        show_text(brief["answer"])
        quote_badge(brief["quote_check"])
        fact_badge(brief.get("fact_check"))
        show_sources(brief["sources"])
        files = ", ".join((st.session_state.doc_info or {}).get("files", []))
        kind = brief.get("doc_type", "Report or business document")
        title = "Research paper brief" if kind == "Research paper" else "Executive brief (%s focus)" % brief.get("focus")
        report = ("# %s\n\n**Documents:** %s  \n**Date:** %s  \n**Read:** %s  \n**Model:** %s\n\n%s\n\n---\n"
                  "## Checks\n%s\n\n*Generated by DocIntel Pro. The checks confirm that quotes exist and that values "
                  "appear in their quotes; they cannot confirm that a value is labelled correctly. Verify important "
                  "figures in the source before acting on them.*\n") % (
            title, files, datetime.now().strftime("%Y-%m-%d"), brief.get("coverage", "?"), brief.get("model", "?"),
            brief["answer"], check_lines(brief))
        st.download_button("📥 Download brief (Markdown)", report,
                           file_name="DocIntel_Brief_%s.md" % datetime.now().strftime("%H%M%S"), mime="text/markdown")
