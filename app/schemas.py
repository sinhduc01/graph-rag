from pydantic import BaseModel, Field
from typing import List, Dict, Any

class IngestTextIn(BaseModel):
    doc_id: str = Field(..., description="Stable id of the document")
    title: str
    text: str
    metadata: Dict[str, Any] = {}

class QueryIn(BaseModel):
    query: str

class QueryOut(BaseModel):
    answer: str
    citations: List[Dict[str, Any]]