import streamlit as st
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Page configuration
st.set_page_config(
    page_title="AI Document Intelligence",
    page_icon="🤖", 
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 3rem; color: #1f77b4; text-align: center; margin-bottom: 1rem; font-weight: bold; }
    .feature-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 1.5rem; border-radius: 15px; margin: 1rem 0; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1); }
    .analysis-card { background: #f8f9fa; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #1f77b4; margin: 1rem 0; }
</style>
""", unsafe_allow_html=True)

# Optimization: Cache the embedding model so it doesn't reload every time
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

class DocumentIntelligence:
    def __init__(self):
        self.vector_store = None
        self.qa_chain = None
    
    def process_pdf(self, file_path):
        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            return text_splitter.split_documents(documents)
        except Exception as e:
            st.error(f"PDF processing error: {e}")
            return []
    
    def create_vector_store(self, documents):
        try:
            embeddings = load_embeddings()
            self.vector_store = FAISS.from_documents(documents, embeddings)
            return True
        except Exception as e:
            st.error(f"Vector store error: {e}")
            return False
    
    def setup_qa_chain(self, groq_api_key):
        try:
            llm = ChatGroq(
                groq_api_key=groq_api_key,
                model_name="llama-3.1-8b-instant", 
                temperature=0.1,
                max_tokens=2048
            )
            prompt_template = """You are an AI document assistant. Use the context to answer thoroughly.
            Context: {context}
            Question: {question}
            Answer:"""
            PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
            
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff", 
                retriever=self.vector_store.as_retriever(search_kwargs={"k": 3}),
                chain_type_kwargs={"prompt": PROMPT},
                return_source_documents=True
            )
            return True
        except Exception as e:
            st.error(f"AI setup error: {e}")
            return False

# --- Initialize Session States ---
if 'ai_system' not in st.session_state: st.session_state.ai_system = DocumentIntelligence()
if 'processed' not in st.session_state: st.session_state.processed = False
if 'chat_history' not in st.session_state: st.session_state.chat_history = []
if 'analysis_results' not in st.session_state: st.session_state.analysis_results = {}

# --- Sidebar & API Key Logic ---
with st.sidebar:
    st.header("🔑 Configuration")
    # Priority: 1. User Input, 2. Streamlit Secrets
    default_key = st.secrets.get("GROQ_API_KEY", "")
    groq_api_key = st.text_input("Groq API Key", value=default_key, type="password")
    
    st.markdown("---")
    if st.session_state.processed:
        st.success("✅ Documents: Processed")
        st.metric("Chunks", st.session_state.analysis_results.get('chunk_count', 0))
    else:
        st.info("📝 Status: Waiting for Upload")

# --- UI Components ---
st.markdown('<h1 class="main-header">🤖 AI Document Intelligence</h1>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["📁 Upload", "💬 Chat", "🔍 Insights"])

with tab1:
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")
    if uploaded_file and groq_api_key and not st.session_state.processed:
        if st.button("🚀 Start AI Analysis"):
            with st.spinner("Processing..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
                    tmp.write(uploaded_file.getvalue())
                    path = tmp.name
                
                docs = st.session_state.ai_system.process_pdf(path)
                if docs and st.session_state.ai_system.create_vector_store(docs):
                    if st.session_state.ai_system.setup_qa_chain(groq_api_key):
                        st.session_state.processed = True
                        st.session_state.analysis_results['chunk_count'] = len(docs)
                        st.rerun()
                os.unlink(path)

with tab2:
    if st.session_state.processed:
        for msg in st.session_state.chat_history:
            st.chat_message(msg["role"]).write(msg["content"])
        
        if prompt := st.chat_input("Ask about your document"):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            st.chat_message("user").write(prompt)
            
            with st.chat_message("assistant"):
                res = st.session_state.ai_system.qa_chain({"query": prompt})
                st.write(res["result"])
                st.session_state.chat_history.append({"role": "assistant", "content": res["result"]})
    else:
        st.warning("Please upload a document first.")

with tab3:
    if st.session_state.processed:
        option = st.selectbox("Quick Analysis", ["Summary", "Key Findings", "Technical Details"])
        if st.button("Analyze"):
            res = st.session_state.ai_system.qa_chain({"query": option})
            st.markdown(f'<div class="analysis-card"><h4>{option}</h4>{res["result"]}</div>', unsafe_allow_html=True)