# 🌍 GeoFit GraphRAG

A **Geospatial Fitness GraphRAG** application that combines **Neo4j geospatial queries**, **vector semantic search**, and **graph traversal** into a single unified pipeline — powered by open-source LLMs.

Ask questions like:
> *"Find me runners who have done high-intensity HYROX training within 5km of Central Park"*

And get precise, structured answers by fusing three search paradigms in a single Neo4j Cypher query.

## Architecture

The app executes a **5-step pipeline** for every query:

1. **🧠 Intent Parsing** — Llama 3.3 70B (via Groq) extracts location, radius, and activity from natural language
2. **📍 Geocoding** — `geopy` converts place names to coordinates (no API key needed)
3. **🔢 Embedding** — `sentence-transformers` locally embeds the activity description (384-dim)
4. **⚡ Multi-Step Cypher** — Geospatial filter → Graph hop → Vector similarity → Graph hop → Aggregation
5. **💬 Answer Synthesis** — LLM generates a natural language response from structured graph results

## Tech Stack

| Component | Tool | Cost |
|:---|:---|:---|
| **LLM** | Groq API → Llama 3.3 70B | Free tier |
| **Embeddings** | sentence-transformers (all-MiniLM-L6-v2) | Free, runs locally |
| **Database** | Neo4j AuraDB (graph + vector + geospatial) | Free tier |
| **Geocoding** | geopy / Nominatim | Free, no API key |
| **UI** | Streamlit | Free |

## Graph Data Model

```
(Runner) -[:RECORDED]-> (Workout) -[:RUNS_ON]-> (Route)
```

- **Runner**: name, age, fitness_level
- **Workout**: type, intensity, duration, summary, summary_embedding (384-dim vector)
- **Route**: name, location (Neo4j Point), distance_km, terrain, city

### Neo4j Indexes

- **Point Index** on `Route.location` — enables fast geospatial radius queries
- **Vector Index** on `Workout.summary_embedding` — enables semantic similarity search

## Getting Started

### Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com) (free)
- A [Neo4j AuraDB](https://console.neo4j.io) instance (free tier)

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/yourusername/geofit-graphrag.git
   cd geofit-graphrag
   ```

2. **Create a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**

   Copy the example and fill in your keys:
   ```bash
   cp .env
   ```

   Edit `.env`:
   ```env
   GROQ_API_KEY=gsk_your_key_here
   NEO4J_URI=neo4j+s://xxxxx.databases.neo4j.io
   NEO4J_USERNAME=neo4j
   NEO4J_PASSWORD=your-password
   ```

### Usage

1. **Seed the database** (first time only)

   ```bash
   python seed_data.py
   ```
   This creates 30 routes, 50 runners, and 200 workouts with embeddings. Takes ~1 minute.

2. **Run the app**

   ```bash
   streamlit run main.py
   ```

3. **Ask questions** — try the example queries or write your own!

## Project Structure

```
├── main.py            # Streamlit UI
├── config.py          # Centralized configuration (LLM, embeddings, Neo4j)
├── schema.py          # Neo4j indexes and constraints setup
├── seed_data.py       # Synthetic fitness data generator + loader
├── query_engine.py    # The 5-step geospatial GraphRAG pipeline
├── requirements.txt   # Python dependencies
├── .env.example       # Environment variable template
└── README.md          # This file
```

## Example Queries

- `"Find me runners who have done high-intensity HYROX training within 5km of Central Park"`
- `"Who has done trail runs within 10km of Golden Gate Bridge?"`
- `"Show me marathon runners near Hyde Park in London"`
- `"Find ultra-endurance workouts near Richmond Park"`
- `"Who does interval training near the Embarcadero?"`
