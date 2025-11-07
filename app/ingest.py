import json, logging, re
from typing import Dict, Any, List, Tuple

from app.config import settings
from app.logger import get_logger
from google import genai

log = get_logger(__name__)
MD_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

def _strip_md(s: str) -> str:
    return MD_FENCE.sub("", (s or "").strip()).strip()

def _json_recover_array_obj(s: str) -> dict:
    try:
        return json.loads(s)
    except Exception:
        pass
    cut = s.rfind("}")
    if cut != -1:
        frag = s[:cut+1]
        try:
            return json.loads(frag)
        except Exception:
            return {}
    return {}

SCHEMA_INSTRUCTIONS = f"""
You are extracting a knowledge graph from the provided text.

Allowed node labels: {settings.NODE_LABELS}.
Allowed relationship types: {settings.REL_TYPES}.

Return ONLY valid JSON with the following shape:

{{
  "nodes": [
    {{
      "id": "human-readable unique id (e.g., exact surface form or canonical name)",
      "label": "<one of allowed node labels>",
      "properties": {{ "alias": "...", "year": 1492 }}  // optional
    }}
  ],
  "relationships": [
    {{
      "source_node_id": "<id of source node>",
      "source_node_label": "<one of allowed node labels>",
      "target_node_id": "<id of target node>",
      "target_node_label": "<one of allowed node labels>",
      "type": "<one of allowed relationship types>",
      "properties": {{ "since": "1997" }}               // optional
    }}
  ]
}}

Rules:
- Use only labels/types from the allowed sets.
- Prefer concise, stable node ids (canonical name or term).
- If uncertain, drop the item rather than hallucinate.
- JSON only. No prose, no markdown fences.
""".strip()

_client = None
def _client_once():
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client

def extract_graph_llm(text: str) -> dict:
    client = _client_once()
    prompt = f"{SCHEMA_INSTRUCTIONS}\n\nText:\n{text}\n"
    raw = ""
    try:
        resp = client.models.generate_content(model=settings.GEMINI_MODEL, contents=prompt)
        raw = _strip_md(resp.text or "")
        data = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("[ingest] graph JSON parse failed; try recover. sample=%s", raw[:200])
        data = _json_recover_array_obj(raw)
    except Exception as e:
        log.exception("[ingest] graph extraction FAILED: %s", e)
        data = {}
    nodes = data.get("nodes", []) if isinstance(data, dict) else []
    rels  = data.get("relationships", []) if isinstance(data, dict) else []
    def _ok_label(x): return x in settings.NODE_LABELS
    def _ok_type(x):  return x in settings.REL_TYPES
    nodes = [n for n in nodes if isinstance(n, dict) and n.get("id") and _ok_label(n.get("label",""))]
    rels  = [r for r in rels  if isinstance(r, dict)
             and r.get("source_node_id") and r.get("target_node_id")
             and _ok_label(r.get("source_node_label","")) and _ok_label(r.get("target_node_label",""))
             and _ok_type(r.get("type",""))]
    return {"nodes": nodes, "relationships": rels}

from app.utils import simple_split
from app.embeddings import embed_texts
from app.milvus_store import upsert
from app.graph_store import GraphStore

def ingest_doc(col, graph: GraphStore, doc_id: str, title: str, text: str, meta: Dict[str, Any]):
    log.info("[ingest] doc_id=%s title=%s len=%d", doc_id, title, len(text))
    chunks = simple_split(text)
    embs = embed_texts(chunks)
    ids = [f"{doc_id}:{i}" for i in range(len(chunks))]
    metas = [dict(meta | {"chunk": i, "title": title}) for i in range(len(chunks))]
    upsert(col, ids, chunks, metas, embs)

    graph.upsert_doc(doc_id, title)

    graph_json = extract_graph_llm(text)
    nodes = graph_json.get("nodes", [])
    rels  = graph_json.get("relationships", [])

    for n in nodes:
        graph.upsert_labeled_node(n["id"], n["label"], n.get("properties") or {})

    for r in rels:
        graph.link_nodes_typed(
            src_id=r["source_node_id"], src_label=r["source_node_label"],
            rel_type=r["type"],
            tgt_id=r["target_node_id"], tgt_label=r["target_node_label"],
            props=r.get("properties") or {}
        )

    for n in nodes:
        graph.link_doc_entity(doc_id, n["id"])
