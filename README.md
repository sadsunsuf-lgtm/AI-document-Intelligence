# 📄 DocIntel Pro: Cited Document Intelligence

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**DocIntel Pro** is a Retrieval-Augmented Generation (RAG) app that answers questions about your documents **only from what the documents say**, with the file and page for every claim. When the answer isn't there, it says so.

---

## 🚀 Features

- **🔍 Page-level citations.** Every answer cites its source as `[report.pdf p. 3]`, `[contract.docx para 12]` or `[contract.docx table 1 row 2]`, and you can open the exact passages it used.
- **🛡️ Grounded answers.** The model is instructed to answer only from the retrieved passages, quote word for word, show both sides when documents disagree, and reply "The documents don't say ..." instead of guessing.
- **✅ Automatic quote check.** After each answer, every quoted passage is checked against your documents, and any quote that isn't found word for word is flagged.
- **📚 Several files at once.** PDF, Word (.docx, and .doc when LibreOffice is installed), TXT and Markdown.
- **⚠️ Scanned-page detection.** PDF pages with no text layer are listed, so you know which pages need OCR.
- **💬 Follow-up questions.** Recent conversation is used to understand follow-ups like "and the notice period?".
- **📊 One-click executive brief.** Summary, key facts and numbers, risks with severity, gaps and contradictions, action items (owner and deadline only when stated) and open questions. Choose a focus: General, Risk review, Technical audit, Action plan or Data extraction. Short documents are read in full; long ones use the most relevant passages for each section.
- **📥 Markdown export** of the brief and the Q&A transcript.
- **🧱 Prompt-injection guard.** Instructions hidden inside documents are treated as data, not commands.
- **🔌 REST API** (FastAPI) with the same features.

## 🛠️ Tech stack

- **Frontend:** Streamlit
- **Orchestration:** LangChain 1.x (`langchain-core`, `langchain-text-splitters`, `langchain-groq`)
- **LLM:** Groq **openai/gpt-oss-20b** by default (temperature 0.1); change it with `GROQ_MODEL`
- **Vector search:** FAISS
- **Embeddings:** HuggingFace `all-MiniLM-L6-v2` (sentence-transformers)
- **Parsing:** pypdf (per page), python-docx (per paragraph and table row)

## ▶️ Run it

```bash
pip install -r requirements.txt
```

Add your Groq API key to `.streamlit/secrets.toml` (this file is git-ignored, never commit it):

```toml
GROQ_API_KEY = "your-key-here"
```

On Streamlit Cloud, paste the same line into **App settings → Secrets** instead.

Groq retires models from time to time. If you see a "model not found" error, pick a current model at [console.groq.com/docs/models](https://console.groq.com/docs/models) and add it to the same secrets:

```toml
GROQ_MODEL = "openai/gpt-oss-20b"
```

```bash
streamlit run app.py
```

### REST API (optional)

```bash
GROQ_API_KEY=your-key-here uvicorn backend:app --port 8000
```

| Endpoint | What it does |
|---|---|
| `POST /process-documents` | Upload one or more files (`files` form field) |
| `POST /query` | `{"question": "...", "history": [...]}` → answer, sources, quote check |
| `POST /brief` | `{"focus": "General"}` → executive brief |
| `GET /health` | Status and loaded files |

Interactive docs at `http://localhost:8000/docs`.

## 📁 Project structure

| File | Role |
|---|---|
| `app.py` | Streamlit interface |
| `backend.py` | FastAPI REST API |
| `document_processor.py` | Loads files into chunks that keep their file name and page/paragraph |
| `vector_store.py` | FAISS index and embeddings |
| `query_engine.py` | Grounded prompts, retrieval, executive brief, quote check |

## ⚠️ Limits

- No OCR: scanned pages are detected and listed, not read.
- Briefs of long documents are built from the most relevant passages (about 14,000 characters, to stay within Groq free-tier limits), not every page.
- Answers are only as good as retrieval: if something isn't found, try rephrasing.
- This tool reports what documents say. It is not legal, financial or medical advice.

## 📄 License

MIT
