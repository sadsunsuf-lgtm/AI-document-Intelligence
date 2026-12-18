from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

DEFAULT_EMBEDDINGS = "sentence-transformers/all-MiniLM-L6-v2"


def load_embeddings(model_name=DEFAULT_EMBEDDINGS):
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


class VectorStoreManager:
    def __init__(self, model_name=DEFAULT_EMBEDDINGS, embeddings=None):
        self.embeddings = embeddings or load_embeddings(model_name)
        self.vector_store = None

    def create_vector_store(self, documents):
        """Create a FAISS index from chunks (each keeps its source/loc metadata)."""
        if not documents:
            raise ValueError("No readable text found in the uploaded documents")
        self.vector_store = FAISS.from_documents(documents=documents, embedding=self.embeddings)
        return self.vector_store

    def get_retriever(self, k=6):
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        return self.vector_store.as_retriever(search_kwargs={"k": k})

    def save_vector_store(self, path):
        if self.vector_store:
            self.vector_store.save_local(path)

    def load_vector_store(self, path):
        # Only load indexes you created yourself: FAISS indexes are pickled.
        self.vector_store = FAISS.load_local(path, self.embeddings, allow_dangerous_deserialization=True)
        return self.vector_store
