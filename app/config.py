from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    MILVUS_URI: str
    MILVUS_TOKEN: str
    MILVUS_COLLECTION: str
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

    class Config:
        env_file = ".env"
        extra = "allow"

settings = Settings()