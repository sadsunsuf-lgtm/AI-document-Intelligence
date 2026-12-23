"""Optional REST API for DocIntel: upload documents, ask questions, get a brief.

Run:  uvicorn backend:app --port 8000   (needs GROQ_API_KEY and API_PASSWORD in the environment)

Each upload gets its own session_id. Without it, nobody can ask about those documents.
"""
import hmac
import os
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import List, Literal

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from document_processor import DocumentProcessor
from query_engine import BRIEF_TYPES, REPORT_FOCUS, EngineError, QueryEngine
from vector_store import VectorStoreManager, load_embeddings

MAX_SESSIONS = 20            # the oldest upload is forgotten when there are more
MAX_UPLOAD_MB = 20


def setting(name, shortest=1):
    value = os.environ.get(name, "")
    if len(value) < shortest:
        raise RuntimeError("Set %s in the environment (at least %d characters)" % (name, shortest))
    return value


@asynccontextmanager
async def lifespan(_):
    setting("GROQ_API_KEY")
    setting("API_PASSWORD", 8)
    yield


app = FastAPI(title="DocIntel Pro API", version="3.0.0", lifespan=lifespan)
bearer = HTTPBearer(auto_error=False)
sessions = OrderedDict()
lock = threading.Lock()


@lru_cache
def embeddings():
    return load_embeddings()


def check_password(login: HTTPAuthorizationCredentials | None = Depends(bearer)):
    if not login or not hmac.compare_digest(login.credentials.encode(), setting("API_PASSWORD", 8).encode()):
        raise HTTPException(401, "The password is not correct")


protected = [Depends(check_password)]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class QueryRequest(BaseModel):
    session_id: str
    question: str = Field(min_length=1, max_length=1000)
    history: List[Message] = []


class BriefRequest(BaseModel):
    session_id: str
    focus: Literal[tuple(REPORT_FOCUS)] = "General"
    doc_type: Literal[tuple(BRIEF_TYPES)] = "Report or business document"
    coverage: Literal["full", "quick"] = "full"


def get_engine(session_id):
    with lock:
        engine = sessions.get(session_id)
        if not engine:
            raise HTTPException(404, "Unknown session_id. Upload the documents again")
        sessions.move_to_end(session_id)
        return engine


def run(task):
    try:
        return task()
    except EngineError as exc:
        raise HTTPException(502, str(exc))


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/process-documents", dependencies=protected)
def process_documents(files: List[UploadFile] = File(...)):
    uploads, size = [], 0
    for f in files:
        data = f.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
        size += len(data)
        if size > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, "The files are too large. The limit is %d MB together" % MAX_UPLOAD_MB)
        uploads.append((f.filename or "upload", data))
    result = DocumentProcessor().process_uploads(uploads)
    if not result.chunks:
        raise HTTPException(400, {"error": "No readable text", "failures": result.failures, "no_text": result.no_text})
    engine = QueryEngine(VectorStoreManager(embeddings=embeddings()).create_vector_store(result.chunks), units=result.units)
    engine.initialize_llm(setting("GROQ_API_KEY"))
    session_id = uuid.uuid4().hex
    with lock:
        sessions[session_id] = engine
        while len(sessions) > MAX_SESSIONS:
            sessions.popitem(last=False)
    return {"session_id": session_id, "files": sorted({d.metadata["source"] for d in result.units}),
            "chunks": len(result.chunks), "no_text": result.no_text, "failures": result.failures}


@app.post("/query", dependencies=protected)
def query(req: QueryRequest):
    engine = get_engine(req.session_id)
    return run(lambda: engine.query(req.question, history=[m.model_dump() for m in req.history]))


@app.post("/brief", dependencies=protected)
def brief(req: BriefRequest):
    engine = get_engine(req.session_id)
    return run(lambda: engine.executive_brief(req.focus, doc_type=req.doc_type, coverage=req.coverage))
