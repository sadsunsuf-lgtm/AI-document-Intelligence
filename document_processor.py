import os
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredWordDocumentLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
    
    def process_documents(self, file_paths):
        """Process multiple documents and return chunks"""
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
        """Load document based on file type"""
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
    
    def get_supported_formats(self):
        return ['.pdf', '.txt', '.docx', '.doc']