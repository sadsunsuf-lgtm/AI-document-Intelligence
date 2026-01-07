from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
import os

class QueryEngine:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.llm = None
        self.qa_chain = None
    
    def initialize_llm(self, groq_api_key: str):
        """Initialize Groq LLM with API key using model from README"""
        try:
            self.llm = ChatGroq(
                model_name="llama-3.1-8b-instant", 
                groq_api_key=groq_api_key,
                temperature=0.1,
                max_tokens=2048
            )
            self._setup_qa_chain()
            return True
        except Exception as e:
            raise Exception(f"LLM initialization failed: {str(e)}")
    
    def _setup_qa_chain(self):
        """Setup retrieval QA chain with professional prompt"""
        prompt_template = """You are an expert document analysis assistant. Use the following context to answer the question thoroughly and accurately.

Context Information:
{context}

Question: {question}

Please provide a comprehensive answer that:
1. Directly addresses the question
2. Cites specific information from the context
3. Provides key insights and analysis
4. Mentions limitations if information is incomplete

Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template, 
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            ),
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )
    
    def query(self, question: str, groq_api_key: str = None):
        """Execute query with proper error handling"""
        try:
            # Initialize LLM if not done
            if not self.llm and groq_api_key:
                self.initialize_llm(groq_api_key)
            elif not self.llm:
                raise Exception("Groq API key required for querying")
            
            # Execute query
            # In LangChain 2026, invoke is the standard method
            result = self.qa_chain.invoke({"query": question})
            
            # Format response with sources
            response = {
                "answer": result["result"],
                "sources": self._format_sources(result.get("source_documents", [])),
                "source_count": len(result.get("source_documents", []))
            }
            
            return response
            
        except Exception as e:
            raise Exception(f"Query execution failed: {str(e)}")
    
    def _format_sources(self, source_documents):
        """Format source documents for display"""
        sources = []
        for doc in source_documents:
            source_info = {
                "content": doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content,
                "metadata": doc.metadata
            }
            sources.append(source_info)
        return sources