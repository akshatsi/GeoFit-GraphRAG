"""
config.py — Centralized configuration for the Geospatial Fitness GraphRAG app.

Initializes:
- Groq LLM (Llama 3.3 70B)
- HuggingFace embeddings (all-MiniLM-L6-v2, 384 dims, runs locally)
- Neo4j graph connection
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_neo4j import Neo4jGraph

load_dotenv()

# ── Groq LLM ──────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = "llama-3.3-70b-versatile"

def get_llm(temperature: float = 0.0):
    """Returns a ChatGroq LLM instance."""
    return ChatGroq(
        model=LLM_MODEL,
        api_key=GROQ_API_KEY,
        temperature=temperature,
    )

# ── Embeddings (local, no API key needed) ─────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSIONS = 384

def get_embeddings():
    """Returns a HuggingFace sentence-transformers embedding model (runs locally)."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

# ── Neo4j ─────────────────────────────────────────────────────────────────────
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE")

def get_graph():
    """Returns a LangChain Neo4jGraph connection.
    
    Note: 'enhanced_schema=False' avoids the initial schema refresh that can
    fail on AuraDB Free because of the database routing table lookup.
    The schema is refreshed explicitly after seeding via graph.refresh_schema().
    """
    return Neo4jGraph(
        url=NEO4J_URI,
        username=NEO4J_USERNAME,
        password=NEO4J_PASSWORD,
        database=NEO4J_DATABASE,
        enhanced_schema=False,
    )
