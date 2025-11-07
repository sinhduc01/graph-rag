from app.config import settings
from google import genai
import json
import re
import logging
from typing import Tuple

log = logging.getLogger(__name__)

_client = None

def _client_once():
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client

ANSWER_PROMPT = """You are a precise assistant. Answer the QUESTION using only the CONTEXT.
Quote or paraphrase relevant snippets. If unsure, say you don't know.
"""

METADATA_PROMPT = """Analyze this text content and generate a document ID and title.
Generate a descriptive kebab-case ID using only lowercase letters, numbers, and hyphens.
The title should be clear and concise (3-7 words) capturing the main topic.

Content to analyze:
{content}

Return ONLY a valid JSON object in this exact format:
{{"doc_id": "example-doc-name", "title": "Example Document Title"}}

Note: Must be valid JSON with double quotes."""


def generate_document_metadata(content: str) -> Tuple[str, str]:
    """Generate document ID and title from content using LLM."""
    client = _client_once()
    
    content_preview = content[:1000] + ("..." if len(content) > 1000 else "")
    prompt = METADATA_PROMPT.format(content=content_preview)
    
    try:
        resp = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=prompt
        )
        text = (resp.text or "").strip()
        
        text = re.sub(r"```json\s*|\s*```", "", text)
        
        data = json.loads(text)
        doc_id = str(data.get("doc_id", "")).strip()
        title = str(data.get("title", "")).strip()
        
        if not doc_id or not re.match(r"^[a-z0-9-]+$", doc_id):
            raise ValueError("Invalid doc_id format")
        
        if not title:
            raise ValueError("Empty title")
        
        return doc_id, title
        
    except Exception as e:
        log.error("Metadata generation failed: %s. Response: %s", str(e), text if 'text' in locals() else 'NO_RESPONSE')
        
        from datetime import datetime
        doc_id = f"doc-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        title = "Untitled Document"
        return doc_id, title

def generate_answer(question: str, context: str) -> str:
    client = _client_once()
    prompt = f"{ANSWER_PROMPT}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}"
    resp = client.models.generate_content(model=settings.GEMINI_MODEL, contents=prompt)
    return (resp.text or "").strip()