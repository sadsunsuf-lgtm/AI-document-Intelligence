import os
import tempfile
from datetime import datetime

import streamlit as st

from document_processor import DocumentProcessor, SUPPORTED
from query_engine import BRIEF_TYPES, NOTES_BATCH_CHARS, QUICK_BRIEF_CHARS, REPORT_FOCUS, QueryEngine
from vector_store import VectorStoreManager, load_embeddings

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="DocIntel Pro | Cited Document Intelligence", layout="wide", page_icon="📄")

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        width: 100%; border-radius: 10px; height: 3em;
        background-color: #4A90E2; color: white; font-weight: bold; border: none;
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


def quote_badge(check):
    if not check or not check.get("total"):
        return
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
            st.caption(s["content"])


# --- 2. STATE ---
for key, default in {"messages": [], "query_engine": None, "brief": None, "doc_info": None}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# --- 3. SIDEBAR ---
with st.sidebar:
    st.title("📄 Control Panel")
    api_key = st.text_input("Groq API Key", value=secret("GROQ_API_KEY"), type="password",
                            help="Set GROQ_API_KEY in Streamlit secrets so you don't have to paste it.")
    st.divider()
    uploads = st.file_uploader("Upload documents", type=[e.lstrip(".") for e in SUPPORTED],
                               accept_multiple_files=True,
                               help="PDF, Word (.docx/.doc), TXT or Markdown. Several files at once.")

    if uploads and api_key and st.button("⚡ Process & Analyze"):
        with st.spinner("Reading documents..."):
            tmp_dir = tempfile.mkdtemp()
            paths, names = [], []
            for up in uploads:
                path = os.path.join(tmp_dir, os.path.basename(up.name))
                with open(path, "wb") as fh:
                    fh.write(up.getvalue())
                paths.append(path)
                names.append(up.name)
            result = DocumentProcessor().process_documents(paths, display_names=names)
            for p in paths:
                os.remove(p)
        if not result.chunks:
            st.error("No readable text found. Scanned PDFs need OCR before they can be analysed.")
        else:
            with st.spinner("Building search index..."):
                store = VectorStoreManager(embeddings=get_embeddings()).create_vector_store(result.chunks)
                engine = QueryEngine(store, units=result.units)
                engine.initialize_llm(api_key, model=secret("GROQ_MODEL") or None,
                                      brief_model=secret("GROQ_BRIEF_MODEL") or None)
            st.session_state.query_engine = engine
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
            st.warning("%s: no text on %s (scanned or blank). Run OCR to include them." % (name, ", ".join(pages)))
        for name, err in info["failures"].items():
            st.error("%s could not be read: %s" % (name, err))

# --- 4. MAIN ---
st.title("📄 DocIntel Pro")
st.caption("Answers come only from your documents, with the file and page for every claim.")
tab_chat, tab_brief = st.tabs(["💬 Ask your documents", "📊 Executive brief"])

with tab_chat:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                quote_badge(m.get("quote_check"))
                fact_badge(m.get("fact_check"))
                show_sources(m.get("sources"))

    if prompt := st.chat_input("Ask a question about your documents..."):
        engine = st.session_state.query_engine
        if not engine:
            st.error("Upload and process a document first.")
        else:
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Searching your documents..."):
                    try:
                        res = engine.query(prompt, history=history)
                    except Exception as exc:
                        st.error("Query failed: %s" % exc)
                        res = None
                if res:
                    st.markdown(res["answer"])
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
        choice = st.radio("Coverage", ["Whole document (about %d sections, slower)" % sections,
                                       "Key passages only (fast, may miss things)"])
        coverage = "full" if choice.startswith("Whole") else "quick"
    st.caption("Report: summary, key facts, risks, contradictions and gaps, actions, open questions. "
               "Research paper: summary, claims, method, results, stated limitations and further work.")

    if st.button("🔍 Generate brief"):
        if not engine:
            st.error("Process a document first!")
        else:
            bar = st.progress(0.0, text="Starting...")

            def progress(done, total, text):
                bar.progress(min(done / max(total, 1), 1.0), text=text)

            try:
                result = engine.executive_brief(focus, doc_type=doc_type, coverage=coverage, progress=progress)
                result["focus"] = focus if doc_type == "Report or business document" else None
                st.session_state.brief = result
                bar.progress(1.0, text="Done")
            except Exception as exc:
                bar.empty()
                st.error("Brief failed: %s" % exc)

    brief = st.session_state.brief
    if brief:
        st.caption("Read: %s · Model: %s" % (brief.get("coverage", "?"), brief.get("model", "?")))
        if brief.get("truncated"):
            st.warning("Part of this brief was cut off because the model ran out of output tokens. "
                       "Generate it again, or try 'Key passages' for a shorter input.")
        if not brief.get("covers_whole_document"):
            st.info("This brief is based on selected passages, not the whole document. "
                    "Choose 'Whole document' for full coverage.")
        st.markdown(brief["answer"])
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
