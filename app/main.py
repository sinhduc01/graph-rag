from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from app.config import settings
from app.schemas import QueryIn, QueryOut, IngestTextIn
from app.milvus_store import connect as milvus_connect, ensure_collection
from app.graph_store import GraphStore
from app.ingest import ingest_doc
from app.retriever import hybrid_retrieve
from app.llm import generate_answer
import logging

log = logging.getLogger(__name__)

app = FastAPI(title="GraphRAG base on Milvus(vector store), Neo4j (graph store) and Gemini (embedding and chat)")

milvus_connect(settings.MILVUS_URI, settings.MILVUS_TOKEN, settings.MILVUS_DB)
COL = ensure_collection(settings.MILVUS_COLLECTION, settings.EMBED_DIM, settings.MILVUS_DB)
GRAPH = GraphStore(settings.NEO4J_URI, settings.NEO4J_USER, settings.NEO4J_PASS, settings.NEO4J_DATABASE)

@app.get("/health")
def health():
    return {"ok": True}

from fastapi import UploadFile, File, Form

@app.post("/ingest/file")
def ingest_file(file: UploadFile = File(...), doc_id: str = Form(...), title: str = Form(None)):
    try:
        content = file.file.read().decode("utf-8", errors="ignore")
        log.info("[/ingest/file] doc_id=%s filename=%s size=%d", doc_id, file.filename, len(content))
        ingest_doc(COL, GRAPH, doc_id, title or file.filename, content, {"filename": file.filename})
        return {"ok": True, "doc_id": doc_id}
    except Exception as e:
        log.exception("[/ingest/file] FAILED: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest/text")
def ingest_text(payload: IngestTextIn):
    try:
        ingest_doc(COL, GRAPH, payload.doc_id, payload.title, payload.text, payload.metadata)
        return {"ok": True, "doc_id": payload.doc_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryOut)
def query(payload: QueryIn):
    try:
        context, cites = hybrid_retrieve(COL, GRAPH, payload.query)
        answer = generate_answer(payload.query, context)
        return QueryOut(answer=answer, citations=cites)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))