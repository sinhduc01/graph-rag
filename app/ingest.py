from typing import Dict, Any, List, Tuple
from app.utils import simple_split
from app.embeddings import embed_texts
from app.milvus_store import upsert
from app.graph_store import GraphStore
from app.config import settings
from google import genai
import json, logging, re

log = logging.getLogger(__name__)

_client = None

MD_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

def _client_once():
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client


ENTITY_SYS = """Extract up to 10 salient entities from the text. Return JSON array of objects
with keys: name (string), type (string: PERSON/ORG/PRODUCT/TECH/PLACE/OTHER). No prose.
"""


def _strip_md_fence(s: str) -> str:
    s = s.strip()
    s = MD_FENCE.sub("", s)
    return s.strip()

def _json_array_recover(s: str) -> list:
    """Cố gắng khôi phục JSON array nếu bị cắt đuôi."""
    if not s:
        return []
    start = s.find("[")
    end = s.rfind("]")
    if start != -1 and end != -1 and end > start:
        frag = s[start:end+1]
        try:
            return json.loads(frag)
        except Exception:
            pass
    if start != -1 and (end == -1 or end < start):
        frag = s[start:].rstrip(", \n\r\t")
        cut = frag.rfind("}")
        if cut != -1:
            frag = frag[:cut+1]
        frag = frag + "]"
        try:
            return json.loads(frag)
        except Exception:
            return []
    return []

def extract_entities_llm(text: str) -> list[tuple[str, str]]:
    client = _client_once()
    prompt = (
        "Extract entities from the text below.\n"
        "Return ONLY a valid JSON array like:\n"
        '[{"name":"Example","type":"ORG"},{"name":"Another","type":"PERSON"}]\n'
        "NO explanation. JSON only.\n\n"
        f"Text:\n{text}\n"
    )

    raw = ""
    try:
        log.info("[ingest] entity-extract prompt_len=%d", len(prompt))
        resp = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=prompt,
        )
        raw = (resp.text or "").strip()
        raw = _strip_md_fence(raw)
        data = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("[ingest] JSON parse failed; try recover. sample=%s", raw[:200])
        data = _json_array_recover(raw)
    except Exception as e:
        log.exception("[ingest] entity-extract FAILED: %s", e)
        data = []

    out: list[tuple[str, str]] = []
    for item in data if isinstance(data, list) else []:
        if isinstance(item, dict):
            name = (item.get("name") or "").strip()
            et   = (item.get("type") or "OTHER").strip()
            if name:
                out.append((name, et))
    return out


def ingest_doc(col, graph: GraphStore, doc_id: str, title: str, text: str, meta: Dict[str, Any]):
    chunks = simple_split(text)
    embs = embed_texts(chunks)
    ids = [f"{doc_id}:{i}" for i in range(len(chunks))]
    metas = [dict(meta | {"chunk": i, "title": title}) for i in range(len(chunks))]
    upsert(col, ids, chunks, metas, embs)

    # Build graph
    graph.upsert_doc(doc_id, title)
    seen = set()
    for c in chunks:
        for name, etype in extract_entities_llm(c):
            if name in seen:
                continue
            seen.add(name)
            graph.upsert_entity(name, etype)
            graph.link_doc_entity(doc_id, name)