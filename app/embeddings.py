from typing import List
from app.config import settings
from google import genai

_client = None

def _client_once():
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client


def embed_texts(texts: List[str]) -> List[List[float]]:
    client = _client_once()
    resp = client.models.embed_content(
        model=settings.GEMINI_EMBED_MODEL,
        contents=texts,
    )
    return [e.values for e in resp.embeddings]


def embed_query(text: str) -> List[float]:
    client = _client_once()
    resp = client.models.embed_content(
        model=settings.GEMINI_EMBED_MODEL,
        contents=[text],
    )
    return resp.embeddings[0].values