from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tempfile
import os
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module='pydantic')

from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter # Added 's'
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings # Updated path
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA # Updated path
from langchain_core.prompts import PromptTemplate # Updated path

# Document Processor Class
class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
    
    def process_documents(self, file_paths):
        all_docs = []
        for file_path in file_paths:
            try:
                docs = self._load_document(file_path)
                chunks = self.text_splitter.split_documents(docs)
                all_docs.extend(chunks)
                print(f"✅ Processed {file_path}: {len(chunks)} chunks")
            except Exception as e:
                print(f"❌ Error processing {file_path}: {str(e)}")
                continue
        return all_docs
    
    def _load_document(self, file_path):
        file_ext = os.path.splitext(file_path)[1].lower()
        try:
            if file_ext == '.pdf':
                loader = PyPDFLoader(file_path)
            elif file_ext == '.txt':
                loader = TextLoader(file_path, encoding='utf-8')
            elif file_ext in ['.docx', '.doc']:
                loader = UnstructuredWordDocumentLoader(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_ext}")
            return loader.load()
        except Exception as e:
            raise Exception(f"Failed to load {file_path}: {str(e)}")

# Vector Store Class
class VectorStoreManager:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vector_store = None
    
    def create_vector_store(self, documents):
        if not documents:
            raise ValueError("No documents provided")
        try:
            self.vector_store = FAISS.from_documents(documents=documents, embedding=self.embeddings)
            print(f"✅ Vector store created with {len(documents)} documents")
            return self.vector_store
        except Exception as e:
            raise Exception(f"Vector store creation failed: {str(e)}")

# Query Engine Class
class QueryEngine:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.llm = None
        self.qa_chain = None
    
    def query(self, question: str, groq_api_key: str = None):
        try:
            if not self.llm and groq_api_key:
                self.llm = ChatGroq(
                    model_name="mixtral-8x7b-32768",
                    groq_api_key=groq_api_key,
                    temperature=0.1,
                    max_tokens=2048
                )
                
                prompt_template = """Use this context to answer: {context}
Question: {question}
Answer:"""
                
                PROMPT = PromptTemplate(
                    template=prompt_template, 
                    input_variables=["context", "question"]
                )
                
                self.qa_chain = RetrievalQA.from_chain_type(
                    llm=self.llm,
                    chain_type="stuff",
                    retriever=self.vector_store.as_retriever(search_kwargs={"k": 3}),
                    chain_type_kwargs={"prompt": PROMPT},
                    return_source_documents=True
                )
            elif not self.llm:
                raise Exception("Groq API key required")
            
            result = self.qa_chain({"query": question})
            
            # Format sources
            sources = []
            for doc in result.get("source_documents", []):
                sources.append({
                    "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                    "metadata": doc.metadata
                })
            
            return {
                "answer": result["result"],
                "sources": sources,
                "source_count": len(sources)
            }
            
        except Exception as e:
            raise Exception(f"Query failed: {str(e)}")

# FastAPI App
app = FastAPI(title="AI Document Intelligence API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
processor = DocumentProcessor()
vector_manager = VectorStoreManager()
query_engine = None

class QueryRequest(BaseModel):
    question: str

class ProcessResponse(BaseModel):
    document_id: str
    chunk_count: int
    status: str

@app.get("/")
async def root():
    return {"message": "AI Document Intelligence API", "status": "active"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "document-intelligence"}

@app.post("/process-document")
async def process_document(file: UploadFile = File(...)):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=file.filename) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name

        documents = processor.process_documents([tmp_path])
        
        if not documents:
            raise HTTPException(status_code=400, detail="No content extracted")
        
        vector_store = vector_manager.create_vector_store(documents)
        global query_engine
        query_engine = QueryEngine(vector_store)
        
        os.unlink(tmp_path)
        
        return ProcessResponse(
            document_id="doc_001",
            chunk_count=len(documents),
            status="processed"
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query_documents(request: QueryRequest):
    try:
        if not query_engine:
            raise HTTPException(status_code=400, detail="Process documents first")
        
        # For now, we'll use a dummy API key - user will provide real one in frontend
        response = query_engine.query(request.question, "dummy_key")
        return {
            "question": request.question,
            "answer": response["answer"],
            "sources": response.get("sources", [])
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting AI Document Intelligence API...")
    uvicorn.run(app, host="0.0.0.0", port=8000)