# GraphRAG Milvus + Neo4j + Gemini

### Introduction
Retrieval-Augmented Generation (RAG) has revolutionized how we build AI systems that can answer questions based on private documents. But traditional RAG has limitations, it relies purely on vector similarity, which can miss important contextual relationships between entities. Enter GraphRAG, a powerful evolution that combines vector search with knowledge graphs to understand not just semantic similarity, but also the relationships between concepts.

In this guide, we will see on how to build a production-ready GraphRAG system using LangChain, focusing on in-memory vector storage for optimal performance and simplicity. We’ll explore the architecture and various implementation details.

### What is GraphRAG?
GraphRAG extends traditional RAG by incorporating a knowledge graph alongside vector embeddings. Instead of just finding semantically similar chunks, it can traverse relationships between entities to provide more comprehensive and contextually accurate answers.

### Key Advantages of GraphRAG:
Relationship Awareness: Understands connections between entities
Contextual Retrieval: Finds relevant information through graph traversal
Better Accuracy: Combines semantic similarity with structured relationships
Explainable Results: Graph relationships provide reasoning transparency
System Architecture
Our GraphRAG system combines vector search with knowledge graphs through a layered architecture:


## Run
1. Start Milvus and Neo4j locally (Docker or remote).
2. `python -m venv .venv && source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. Copy `.env.example` → `.env` and fill keys/URIs.
5. `uvicorn app.main:app --reload --port 8000`

## Ingest
```bash
curl -X POST http://localhost:8000/ingest/text \
  -H 'Content-Type: application/json' \
  -d '{
        "doc_id": "doc-001",
        "title": "Milvus Intro",
        "text": "Milvus is an open-source vector database...",
        "metadata": {"source":"notes.md"}
      }'
```

## Query
```bash
curl -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"What is Milvus and how does it index vectors?"}'
```

You will get JSON with `answer` and `citations`.

## Notes
- Embeddings: `text-embedding-004` (dim=768).
- Graph: `Doc`/`Entity` nodes with `MENTIONS` and optional `RELATED` edges.
- Retrieval: vector top-k + graph expansion (1–2 hops) → merge → LLM answer.