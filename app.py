import streamlit as st
import os
import tempfile
import base64
from datetime import datetime
from document_processor import DocumentProcessor
from query_engine import QueryEngine
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# --- 1. PROFESSIONAL UI CONFIG ---
st.set_page_config(page_title="DocIntel Pro | Enterprise RAG", layout="wide", page_icon="🤖")

# Custom CSS for a modern "SaaS" look
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #4A90E2;
        color: white;
        font-weight: bold;
        border: none;
    }
    .stDownloadButton>button {
        background-color: #28a745 !important;
        color: white !important;
    }
    .status-box {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. STATE MANAGEMENT (MEMORY) ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "query_engine" not in st.session_state:
    st.session_state.query_engine = None
if "insights_history" not in st.session_state:
    st.session_state.insights_history = {}

# --- 3. SIDEBAR & KEY AUTO-FILL ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2103/2103633.png", width=80)
    st.title("Control Panel")
    
    # Auto-fill from Secrets, but editable
    default_key = st.secrets.get("GROQ_API_KEY", "")
    api_key = st.text_input("Enter Groq API Key", value=default_key, type="password")
    
    st.divider()
    uploaded_file = st.file_uploader("Upload Document (PDF)", type="pdf")
    
    if uploaded_file and api_key:
        if st.button("⚡ Process & Analyze"):
            with st.spinner("Analyzing document structure..."):
                processor = DocumentProcessor()
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                
                chunks = processor.process_documents([tmp_path])
                embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                st.session_state.vector_store = FAISS.from_documents(chunks, embeddings)
                
                st.session_state.query_engine = QueryEngine(st.session_state.vector_store)
                st.session_state.query_engine.initialize_llm(api_key)
                
                os.remove(tmp_path)
                st.success("Analysis Complete!")

# --- 4. MAIN INTERFACE ---
st.title("🤖 DocIntel Intelligence Platform")
tab_chat, tab_insights = st.tabs(["💬 Conversational AI", "📊 Automated Insights"])

# --- TAB 1: CONVERSATIONAL CHAT ---
with tab_chat:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about the document..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        if st.session_state.query_engine:
            with st.chat_message("assistant"):
                with st.spinner("Reviewing document..."):
                    res = st.session_state.query_engine.query(prompt, groq_api_key=api_key)
                    st.markdown(res['answer'])
                    st.session_state.messages.append({"role": "assistant", "content": res['answer']})
        else:
            st.error("Please upload and process a document first.")

# --- TAB 2: EXPERT INSIGHTS & REPORT GENERATION ---
with tab_insights:
    st.header("One-Click Executive Analysis")
    
    col1, col2, col3 = st.columns(3)
    presets = {
        "Executive Summary": "Summarize the core purpose and findings.",
        "Key Findings": "List the top 5 most critical facts discovered.",
        "Technical Audit": "Extract all technical specs and methodologies.",
        "Risk Analysis": "Identify potential risks or information gaps.",
        "Action Plan": "Generate a list of next steps based on content.",
        "Data Extraction": "List all dates, numbers, and specific metrics."
    }

    for i, (label, prompt_text) in enumerate(presets.items()):
        target_col = [col1, col2, col3][i % 3]
        if target_col.button(f"🔍 {label}"):
            if st.session_state.query_engine:
                with st.spinner(f"Generating {label}..."):
                    res = st.session_state.query_engine.query(prompt_text, groq_api_key=api_key)
                    st.session_state.insights_history[label] = res['answer']
            else:
                st.error("Process a document first!")

    # Display generated insights
    for label, content in st.session_state.insights_history.items():
        with st.expander(f"📄 {label}", expanded=True):
            st.write(content)

    # REPORT DOWNLOAD (THE "MONEY" FEATURE)
    if st.session_state.insights_history:
        st.divider()
        report_text = f"ANALYSIS REPORT - {datetime.now().strftime('%Y-%m-%d')}\n\n"
        for label, content in st.session_state.insights_history.items():
            report_text += f"--- {label} ---\n{content}\n\n"
        
        st.download_button(
            label="📥 Download Full Intelligence Report (TXT)",
            data=report_text,
            file_name=f"DocIntel_Report_{datetime.now().strftime('%H%M%S')}.txt",
            mime="text/plain"
        )