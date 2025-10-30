from collections import defaultdict
from typing import List, Tuple
from app.milvus_store import search as milvus_search
from app.embeddings import embed_query
from app.graph_store import GraphStore
from app.config import settings
from google import genai
import json, logging, re


log = logging.getLogger(__name__)

MD_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

_client = None

def _client_once():
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client


ENTITY_PROMPT = "List 3-7 key entities (names/terms) from the text, JSON array of strings only."


def _strip_md_fence(s: str) -> str:
    s = s.strip()
    s = MD_FENCE.sub("", s)
    return s.strip()

def _json_list_recover(s: str) -> list:
    if not s:
        return []
    start, end = s.find("["), s.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(s[start:end+1])
        except Exception:
            return []
    if start != -1 and (end == -1 or end < start):
        frag = s[start:].rstrip(", \n\r\t") + "]"
        try:
            return json.loads(frag)
        except Exception:
            return []
    return []

def _extract_entities(text: str) -> list[str]:
    client = _client_once()
    p = f"{ENTITY_PROMPT}\n\nText:\n{text}\n"
    raw = "[]"
    try:
        log.info("[retriever] extract_entities len=%d", len(text))
        r = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=p,
        )
        raw = (r.text or "[]").strip()
        raw = _strip_md_fence(raw)
        ents = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("[retriever] JSON parse fail; try recover. raw=%s", raw[:200])
        ents = _json_list_recover(raw)
    except Exception as e:
        log.exception("[retriever] entity extraction FAILED: %s", e)
        ents = []

    out = [s.strip() for s in ents if isinstance(s, str) and s.strip()]
    log.info("[retriever] entities=%s", out[:8])
    return out


def hybrid_retrieve(col, graph: GraphStore, question: str, topk: int | None = None) -> Tuple[str, list]:
    if topk is None:
        topk = settings.TOPK
    q_emb = embed_query(question)
    vec_hits = milvus_search(col, q_emb, topk=topk)

    chunks = []
    for h in vec_hits:
        ent = h.entity
        chunks.append({
            "id": ent.get("id"),
            "text": ent.get("text"),
            "meta": ent.get("meta"),
            "score_vec": 1.0 - h.distance,
        })

    seed = set(_extract_entities(question))
    for c in chunks[:3]:
        seed.update(_extract_entities(c["text"]))
    seed = [s for s in seed if s]

    expanded = graph.expand_from_entities(seed, hops=settings.GRAPH_HOPS, limit=80)

    graph_boost = defaultdict(float)
    for item in expanded:
        labels = set(item.get("labels", []))
        props = item.get("props", {})
        if "Doc" in labels and props.get("id"):
            graph_boost[props["id"]] += 1.0

    from collections import defaultdict as dd
    docs = dd(lambda: {"chunks": [], "score": 0.0, "title": None})
    for c in chunks:
        doc_id = c["id"].split(":")[0]
        docs[doc_id]["chunks"].append(c)
        docs[doc_id]["score"] += c["score_vec"]
        docs[doc_id]["title"] = c["meta"].get("title") if c.get("meta") else None
        docs[doc_id]["score"] += graph_boost.get(doc_id, 0.0)

    ranked = sorted(docs.items(), key=lambda x: x[1]["score"], reverse=True)

    context_parts = []
    citations = []
    for doc_id, bundle in ranked[:3]:
        bundle["chunks"].sort(key=lambda c: c["score_vec"], reverse=True)
        take = bundle["chunks"][:2]
        ctx = "\n\n".join([t["text"] for t in take])
        title = bundle["title"] or doc_id
        context_parts.append(f"[{title}]\n{ctx}")
        citations.append({
            "doc_id": doc_id,
            "title": title,
            "chunks": [t["id"] for t in take]
        })

    context = "\n\n---\n\n".join(context_parts)
    return context, citations