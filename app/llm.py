from app.config import settings
from google import genai

_client = None

def _client_once():
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client

ANSWER_PROMPT = """You are a precise assistant. Answer the QUESTION using only the CONTEXT.
Quote or paraphrase relevant snippets. Add inline citations like [Doc:Title]. If unsure, say you don't know.
"""


def generate_answer(question: str, context: str) -> str:
    client = _client_once()
    prompt = f"{ANSWER_PROMPT}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}"
    resp = client.models.generate_content(model=settings.GEMINI_MODEL, contents=prompt)
    return (resp.text or "").strip()