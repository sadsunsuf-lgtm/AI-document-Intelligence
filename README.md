# 📄 DocIntel Pro: Cited Document Intelligence

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**DocIntel Pro** is a Retrieval-Augmented Generation (RAG) app that answers questions about your documents **only from what the documents say**, with the file and page for every claim. When the answer isn't there, it says so.

**[Try the live demo](https://ai-document-intelligence-8dw3qyf7bkxp6nrqdrmdfd.streamlit.app/)**, no key or login needed. It sleeps when nobody uses it, so the first visit can take a minute.

---

## 🚀 Features

- **🔍 Page-level citations.** Every answer cites its source as `[report.pdf p. 3]`, `[contract.docx para 12]` or `[contract.docx table 1 row 2]`, and you can open the exact passages it used.
- **🛡️ Grounded answers.** The model is instructed to answer only from the retrieved passages, quote word for word, show both sides when documents disagree, and reply "The documents don't say ..." instead of guessing.
- **✅ Automatic quote check.** After each answer, every quoted passage is checked against your documents, and any quote that isn't found word for word is flagged. If the quote exists but the cited page is wrong, the app shows the right page.
- **📚 Several files at once.** PDF, Word (.docx, and .doc when LibreOffice is installed), TXT and Markdown.
- **⚠️ Scanned-page detection.** PDF pages with little or no text are listed, so you know which pages need OCR.
- **💬 Follow-up questions.** Recent conversation is used to understand follow-ups like "and the notice period?".
- **📊 One-click brief, two types.**
  - *Report or business document:* summary, key facts and numbers, risks with severity, contradictions and gaps, action items (only those stated) and open questions, with a focus option (General, Risk review, Technical audit, Action plan, Data extraction).
  - *Research paper:* summary, main claims, method, key results, limitations and further work as stated by the authors, and open questions.
- **📖 Whole-document reading.** Long documents are read section by section into cited notes, which are then combined, so the brief covers every page. A faster "key passages" option is available.
- **🔢 Number check.** Every value in a facts table must come with an exact quote (for tables, the whole row with its label). The app flags any value that doesn't appear in its own quote, and the quote check confirms the quote exists.
- **📥 Markdown export** of the brief and the Q&A transcript, including what was read, which model wrote it, and the results of the checks.
- **🧱 Prompt-injection guard.** Instructions hidden inside documents are treated as data, not commands.
- **🔑 Safe public demo.** The owner's Groq key stays on the server. Visitors have limits, or use their own key without limits.
- **🔌 REST API** (FastAPI) with the same features, a password, and separate documents for each upload.

## 🛠️ Tech stack

- **Frontend:** Streamlit
- **Orchestration:** LangChain 1.x (`langchain-core`, `langchain-text-splitters`, `langchain-groq`)
- **LLM:** Groq **openai/gpt-oss-20b** for chat and **openai/gpt-oss-120b** for briefs (temperature 0.1); change them with `GROQ_MODEL` and `GROQ_BRIEF_MODEL`
- **Vector search:** FAISS
- **Embeddings:** HuggingFace `all-MiniLM-L6-v2` (sentence-transformers)
- **Parsing:** pypdf (per page), python-docx (per paragraph and table row)

## ▶️ Run it

You need Python 3.11 or newer and a [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/sadsunsuf-lgtm/AI-document-Intelligence.git
cd AI-document-Intelligence
python -m venv .venv
.venv\Scripts\activate        # Mac or Linux: source .venv/bin/activate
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

### Limits for visitors

These protect your Groq account when the app is public. They count only when a visitor uses your key, and start again when the app restarts. Change them in the same secrets, for example `QUESTIONS_PER_DAY = "100"`.

| Setting | Default |
|---|---|
| `QUESTIONS_PER_VISIT` | 15 |
| `QUESTIONS_PER_DAY` (all visitors together) | 50 |
| `BRIEFS_PER_VISIT` | 1 |
| `BRIEFS_PER_DAY` (all visitors together) | 3 |

With your key, long documents (more than about 35 pages) get a brief from their key passages only.

### REST API (optional)

Set `GROQ_API_KEY` and `API_PASSWORD` (at least 8 characters) in the environment, then start it:

```bash
uvicorn backend:app --port 8000
```

Send the password with every request as `Authorization: Bearer <API_PASSWORD>`.

| Endpoint | What it does |
|---|---|
| `POST /process-documents` | Upload one or more files (`files` form field, 20 MB together) → `session_id` |
| `POST /query` | `{"session_id": "...", "question": "...", "history": [...]}` → answer, sources, checks |
| `POST /brief` | `{"session_id": "...", "focus": "General"}` → executive brief |
| `GET /health` | Status, needs no password |

The API keeps the last 20 uploads in memory and forgets them when it restarts.

Interactive docs at `http://localhost:8000/docs`.

## 🧪 Test

```bash
pip install pytest
pytest
```

The tests use stand-ins for Groq and the search model, so they need no key.

## 📁 Project structure

| File | Role |
|---|---|
| `app.py` | Streamlit interface |
| `backend.py` | FastAPI REST API |
| `document_processor.py` | Loads files into chunks that keep their file name and page/paragraph |
| `vector_store.py` | FAISS index and embeddings |
| `query_engine.py` | Grounded prompts, retrieval, executive brief, quote and page check |
| `limits.py` | Limits for visitors |
| `test_docintel.py` | Tests |

## ⚠️ Limits

- Up to 10 files at once, 20 MB each and about 600 pages together.
- Parts of your documents are sent to Groq, so don't upload private files to the public demo.
- No OCR: scanned pages are detected and listed, not read.
- On Groq's free plan (8K tokens per minute, 200K per day), a whole-document brief of a 30-page paper takes several minutes and uses a good share of the daily tokens. "Key passages" is fast but may miss things.
- The checks confirm that quotes exist and that each value appears in its quote. They cannot confirm that a value is labelled correctly, so the quote is shown for you to judge. PDF tables lose their layout when converted to text, so check table values against the PDF.
- Answers are only as good as retrieval: if something isn't found, try rephrasing.
- This tool reports what documents say. It is not legal, financial or medical advice.

## 📄 License

[MIT](LICENSE)
