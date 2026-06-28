"""
schema.py — Neo4j schema setup: constraints, Point indexes, and Vector indexes.

Run this module directly to create the schema:
    python schema.py
"""

from config import get_graph, EMBEDDING_DIMENSIONS


# ── Cypher statements for schema creation ─────────────────────────────────────

SCHEMA_STATEMENTS = [
    # Uniqueness constraints
    "CREATE CONSTRAINT runner_name_unique IF NOT EXISTS FOR (r:Runner) REQUIRE r.name IS UNIQUE",
    "CREATE CONSTRAINT route_name_unique IF NOT EXISTS FOR (r:Route) REQUIRE r.name IS UNIQUE",

    # Point index for geospatial queries (fast radius search)
    "CREATE POINT INDEX route_location_idx IF NOT EXISTS FOR (r:Route) ON (r.location)",

    # Vector index for semantic similarity on workout summaries
    f"""CREATE VECTOR INDEX workout_summary_idx IF NOT EXISTS
        FOR (w:Workout) ON (w.summary_embedding)
        OPTIONS {{indexConfig: {{
            `vector.dimensions`: {EMBEDDING_DIMENSIONS},
            `vector.similarity_function`: 'cosine'
        }}}}""",
]


def ensure_schema(graph=None):
    """Idempotently creates all indexes and constraints in Neo4j."""
    if graph is None:
        graph = get_graph()

    print("📐 Setting up Neo4j schema...")
    for stmt in SCHEMA_STATEMENTS:
        try:
            graph.query(stmt)
            # Extract a short label from the statement for logging
            label = stmt.split("IF NOT EXISTS")[0].strip().split()[-1]
            print(f"   ✅ {label}")
        except Exception as e:
            # If the index/constraint already exists, Neo4j will raise an error — that's fine
            if "already exists" in str(e).lower() or "equivalent" in str(e).lower():
                print(f"   ⏭️  Already exists, skipping")
            else:
                print(f"   ⚠️  {e}")

    # Refresh the schema cache so LangChain knows about the new indexes
    graph.refresh_schema()
    print("✅ Schema setup complete.\n")
    return graph


if __name__ == "__main__":
    ensure_schema()
