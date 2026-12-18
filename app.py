import os
import tempfile
from datetime import datetime

import streamlit as st

from document_processor import DocumentProcessor, SUPPORTED
from query_engine import BRIEF_FOCUS, QueryEngine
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
                engine.initialize_llm(api_key, model=secret("GROQ_MODEL") or None)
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
                    show_sources(res["sources"])
                    st.session_state.messages.append({"role": "assistant", "content": res["answer"],
                                                      "sources": res["sources"], "quote_check": res["quote_check"]})

    if st.session_state.messages:
        transcript = "# DocIntel Q&A - %s\n\n" % datetime.now().strftime("%Y-%m-%d")
        for m in st.session_state.messages:
            transcript += ("## Q: %s\n\n" % m["content"]) if m["role"] == "user" else (m["content"] + "\n\n")
        st.download_button("📥 Download Q&A (Markdown)", transcript,
                           file_name="DocIntel_QA_%s.md" % datetime.now().strftime("%H%M%S"), mime="text/markdown")

with tab_brief:
    st.header("One-click executive brief")
    st.write("Summary, key facts and numbers, risks, gaps and contradictions, action items and open questions, "
             "each with its source.")
    focus = st.selectbox("Focus", list(BRIEF_FOCUS.keys()))
    if st.button("🔍 Generate brief"):
        engine = st.session_state.query_engine
        if not engine:
            st.error("Process a document first!")
        else:
            with st.spinner("Writing the brief..."):
                try:
                    st.session_state.brief = engine.executive_brief(focus)
                    st.session_state.brief["focus"] = focus
                except Exception as exc:
                    st.error("Brief failed: %s" % exc)

    brief = st.session_state.brief
    if brief:
        if not brief.get("covers_whole_document"):
            st.info("These documents are long, so the brief is based on the passages most relevant to each "
                    "section. Ask follow-up questions in the chat tab for anything else.")
        st.markdown(brief["answer"])
        quote_badge(brief["quote_check"])
        show_sources(brief["sources"])
        files = ", ".join((st.session_state.doc_info or {}).get("files", []))
        report = "# Executive brief (%s focus)\n\n**Documents:** %s  \n**Date:** %s\n\n%s\n\n---\n%s\n" % (
            brief.get("focus", "General"), files, datetime.now().strftime("%Y-%m-%d"), brief["answer"],
            "*Generated by DocIntel Pro. Quotes were checked against the source documents; "
            "verify important figures before acting on them.*")
        st.download_button("📥 Download brief (Markdown)", report,
                           file_name="DocIntel_Brief_%s.md" % datetime.now().strftime("%H%M%S"), mime="text/markdown")
