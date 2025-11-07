from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
from typing import List, Dict, Any


def connect(uri: str, token: str | None = None, db: str = "default"):
    try:
        connections.disconnect("default")
    except:
        pass
    connections.connect("default", uri=uri, token=token, db_name=db)


def ensure_collection(name: str, dim: int, db: str) -> Collection:
    if utility.has_collection(name):
        col = Collection(name)
        col.load()
        return col

    fields = [
        FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, auto_id=False, max_length=128),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="meta", dtype=DataType.JSON),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
    ]
    schema = CollectionSchema(fields, description="GraphRAG chunks")
    col = Collection(name, schema, using="default")
    col.create_index(
        field_name="embedding",
        index_params={"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 8, "efConstruction": 120}},
    )
    col.load()
    return col


def upsert(col: Collection, ids: List[str], texts: List[str], metas: List[Dict[str, Any]], embs: List[List[float]]):
    assert len(ids) == len(texts) == len(metas) == len(embs)
    col.insert([ids, texts, metas, embs])


def search(col: Collection, query_emb: List[float], topk: int = 8):
    res = col.search(
        data=[query_emb],
        anns_field="embedding",
        param={"ef": 128},
        limit=topk,
        output_fields=["id", "text", "meta"],
    )
    return res[0]