"""Optional REST API for DocIntel: upload documents, ask questions, get a brief.

Run:  GROQ_API_KEY=... uvicorn backend:app --port 8000
"""
import os
import tempfile
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from document_processor import DocumentProcessor
from query_engine import QueryEngine
from vector_store import VectorStoreManager

app = FastAPI(title="DocIntel Pro API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

processor = DocumentProcessor()
_vectors = None
state = {"engine": None, "files": []}


def vectors():
    global _vectors
    if _vectors is None:
        _vectors = VectorStoreManager()
    return _vectors


class QueryRequest(BaseModel):
    question: str
    history: Optional[list] = None


class BriefRequest(BaseModel):
    focus: str = "General"
    doc_type: str = "Report or business document"
    coverage: str = "full"


@app.get("/health")
async def health():
    return {"status": "healthy", "documents": state["files"]}


@app.post("/process-documents")
async def process_documents(files: List[UploadFile] = File(...)):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(500, "Set the GROQ_API_KEY environment variable on the server")
    tmp_dir = tempfile.mkdtemp()
    paths, names = [], []
    for f in files:
        path = os.path.join(tmp_dir, os.path.basename(f.filename or "upload"))
        with open(path, "wb") as fh:
            fh.write(await f.read())
        paths.append(path)
        names.append(f.filename)
    result = processor.process_documents(paths, display_names=names)
    for p in paths:
        os.remove(p)
    if not result.chunks:
        raise HTTPException(400, {"error": "No readable text", "failures": result.failures, "no_text": result.no_text})
    store = vectors().create_vector_store(result.chunks)
    engine = QueryEngine(store, units=result.units)
    engine.initialize_llm(api_key, model=os.environ.get("GROQ_MODEL"), brief_model=os.environ.get("GROQ_BRIEF_MODEL"))
    state["engine"], state["files"] = engine, sorted({d.metadata["source"] for d in result.units})
    return {"files": state["files"], "chunks": len(result.chunks),
            "no_text": result.no_text, "failures": result.failures}


@app.post("/query")
async def query(req: QueryRequest):
    if not state["engine"]:
        raise HTTPException(400, "Process documents first")
    try:
        return state["engine"].query(req.question, history=req.history)
    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.post("/brief")
async def brief(req: BriefRequest):
    if not state["engine"]:
        raise HTTPException(400, "Process documents first")
    try:
        return state["engine"].executive_brief(req.focus, doc_type=req.doc_type, coverage=req.coverage)
    except Exception as exc:
        raise HTTPException(500, str(exc))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
