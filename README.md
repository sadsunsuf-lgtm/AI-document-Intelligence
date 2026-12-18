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
- **📊 One-click brief, two types.**
  - *Report or business document:* summary, key facts and numbers, risks with severity, contradictions and gaps, action items (only those stated) and open questions, with a focus option (General, Risk review, Technical audit, Action plan, Data extraction).
  - *Research paper:* summary, main claims, method, key results, limitations and further work as stated by the authors, and open questions.
- **📖 Whole-document reading.** Long documents are read section by section into cited notes, which are then combined, so the brief covers every page. A faster "key passages" option is available.
- **🔢 Number check.** Every value in a facts table must come with an exact quote (for tables, the whole row with its label). The app flags any value that doesn't appear in its own quote, and the quote check confirms the quote exists.
- **📥 Markdown export** of the brief and the Q&A transcript, including what was read, which model wrote it, and the results of the checks.
- **🧱 Prompt-injection guard.** Instructions hidden inside documents are treated as data, not commands.
- **🔌 REST API** (FastAPI) with the same features.

## 🛠️ Tech stack

- **Frontend:** Streamlit
- **Orchestration:** LangChain 1.x (`langchain-core`, `langchain-text-splitters`, `langchain-groq`)
- **LLM:** Groq **openai/gpt-oss-20b** for chat and **openai/gpt-oss-120b** for briefs (temperature 0.1); change them with `GROQ_MODEL` and `GROQ_BRIEF_MODEL`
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
GROQ_BRIEF_MODEL = "openai/gpt-oss-120b"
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
- On Groq's free plan (8K tokens per minute, 200K per day), a whole-document brief of a 30-page paper takes several minutes and uses a good share of the daily tokens. "Key passages" is fast but may miss things.
- The checks confirm that quotes exist and that each value appears in its quote. They cannot confirm that a value is labelled correctly, so the quote is shown for you to judge. PDF tables lose their layout when converted to text, so check table values against the PDF.
- Answers are only as good as retrieval: if something isn't found, try rephrasing.
- This tool reports what documents say. It is not legal, financial or medical advice.

## 📄 License

MIT
