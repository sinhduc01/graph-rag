from neo4j import GraphDatabase
from typing import List
from app.logger import get_logger
from app.config import settings

log = get_logger(__name__)

class GraphStore:
    def __init__(self, uri: str, user: str, pwd: str, database: str):
        self.database = database
        self.driver = GraphDatabase.driver(uri, auth=(user, pwd))
        log.info("[neo4j] connected uri=%s", uri)

    def _run(self, q: str, p: dict | None = None):
        with self.driver.session(database=self.database) as s:
            return s.run(q, p or {})

    def _ensure_indexes(self):
        q = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Doc) REQUIRE d.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
        ]
        for stmt in q:
            self._run(stmt)
        log.info("[neo4j] ensured constraints")

    def upsert_doc(self, doc_id: str, title: str):
        self._run(
            "MERGE (d:Doc {id:$id}) "
            "ON CREATE SET d.title=$title "
            "ON MATCH SET d.title=coalesce(d.title,$title)",
            {"id": doc_id, "title": title},
        )

    def upsert_entity(self, name: str, etype: str | None):
        self._run(
            "MERGE (e:Entity {name:$name}) ON CREATE SET e.type=$t",
            {"name": name, "t": etype},
        )

    def link_doc_entity(self, doc_id: str, name: str):
        self._run(
            "MATCH (d:Doc {id:$id}),(e:Entity {name:$n}) "
            "MERGE (d)-[:MENTIONS]->(e)",
            {"id": doc_id, "n": name},
        )

    def link_entity_entity(self, a: str, b: str, w: float = 1.0):
        self._run(
            "MATCH (a:Entity {name:$a}),(b:Entity {name:$b}) "
            "MERGE (a)-[r:RELATED]->(b) ON CREATE SET r.weight=$w",
            {"a": a, "b": b, "w": w},
        )

    def expand_from_entities(self, names: List[str], hops: int = 1, limit: int = 50):
        q = f"""
        MATCH (e:Entity) WHERE e.name IN $names
        CALL apoc.path.expandConfig(
            e, {{ relationshipFilter:'MENTIONS>|RELATED>', minLevel:1, maxLevel:{hops} }}
        ) YIELD path
        WITH nodes(path) AS ns
        UNWIND ns AS n
        RETURN DISTINCT labels(n) AS labels, n AS node
        LIMIT $limit
        """

        with self.driver.session(database=self.database) as s:
            res = s.run(q, {"names": names, "limit": limit})
            vals = res.values()
        return [{"labels": labels, "props": dict(node)} for labels, node in vals]
    
    def upsert_labeled_node(self, node_id: str, label: str, props: dict | None = None):
        props = props or {}
        q = f"""
        MERGE (n:{settings.BASE_ENTITY_LABEL}:{label} {{id:$id}})
        SET n += $props
        """
        self._run(q, {"id": node_id, "props": props})

    def link_nodes_typed(self, src_id: str, src_label: str, rel_type: str, tgt_id: str, tgt_label: str, props: dict | None = None):
        props = props or {}
        if rel_type not in settings.REL_TYPES:
            rel_type = "RELATED"
        q = f"""
        MATCH (s:{settings.BASE_ENTITY_LABEL}:{src_label} {{id:$sid}})
        MATCH (t:{settings.BASE_ENTITY_LABEL}:{tgt_label} {{id:$tid}})
        MERGE (s)-[r:{rel_type}]->(t)
        SET r += $props
        """
        self._run(q, {"sid": src_id, "tid": tgt_id, "props": props})