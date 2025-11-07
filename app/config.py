from pydantic_settings import BaseSettings
from typing import List

class Settings(BaseSettings):
    MILVUS_URI: str
    MILVUS_TOKEN: str
    MILVUS_COLLECTION: str
    MILVUS_DB: str
    EMBED_DIM: int

    NEO4J_URI: str
    NEO4J_USER: str
    NEO4J_PASS: str
    NEO4J_DATABASE: str

    GEMINI_API_KEY: str
    GEMINI_MODEL: str
    GEMINI_EMBED_MODEL: str

    TOPK: int
    GRAPH_HOPS: int
    
    NODE_LABELS: List[str] = [
        "PERSON", "ORG", "PRODUCT", "TECH", "PLACE", "EVENT", "WORK"
    ]
    REL_TYPES: List[str] = [
        "FOUNDED", "WORKS_AT", "LOCATED_IN", "MENTIONS", "AUTHORED", "PART_OF", "RELATED"
    ]
    BASE_ENTITY_LABEL: str = "__Entity__"

    class Config:
        env_file = ".env"
        extra = "allow"

settings = Settings()