# 🤖 DocIntel Pro: Enterprise Document Intelligence Platform

[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**DocIntel Pro** is a professional-grade Retrieval-Augmented Generation (RAG) platform designed for high-speed document analysis. Built for 2026 standards, it transforms static PDFs into interactive intelligence assets using Llama 3.1 and high-performance vector search.

---

## 🚀 Key Features

- **💬 Conversational Memory**: Engage in multi-turn dialogues with your documents; the AI remembers previous questions for deep-dive analysis.
- **📊 6-Point Executive Insights**: One-click generation of summaries, risk assessments, technical audits, and action plans.
- **📥 Professional Report Export**: Instantly download synthesized intelligence reports as formatted text files for business use.
- **⚡ Ultra-Low Latency**: Powered by Groq's Llama-3.1-8B-Instant for near-instant tokens-per-second.
- **🔍 Source Attribution**: Transparent citations showing exactly which page and paragraph informed the AI's answer.

## 🛠️ Modern Tech Stack (2026 Edition)

- **Frontend**: Streamlit (with Custom CSS SaaS-theming)
- **Orchestration**: LangChain 1.x (utilizing `langchain-text-splitters` & `langchain-classic`)
- **LLM**: Groq Cloud API (**Llama-3.1-8B-Instant**)
- **Vector Engine**: FAISS (Facebook AI Similarity Search)
- **Embeddings**: HuggingFace `all-MiniLM-L6-v2` (Sentence Transformers)

---

## 🔧 Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone [https://github.com/your-username/AI-document-Intelligence.git](https://github.com/your-username/AI-document-Intelligence.git)
   cd AI-document-Intelligence