"""
query_engine.py — The 5-step Geospatial GraphRAG query pipeline.

Pipeline:
1. LLM Intent Parsing (Groq / Llama 3.3 70B)
2. Geocoding (geopy / Nominatim)
3. Embedding (sentence-transformers, local)
4. Multi-step Cypher (geospatial + vector + graph traversal)
5. LLM Answer Synthesis (Groq / Llama 3.3 70B)
"""

import json
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut
from config import get_llm, get_embeddings


# ── Step 1: Parse User Intent ─────────────────────────────────────────────────

INTENT_PROMPT = """You are a query parser for a fitness application. Extract structured parameters from the user's natural language query.

Return a JSON object with these fields:
- "location": The place name mentioned (e.g., "Central Park", "Golden Gate Bridge"). Use null if no location is mentioned.
- "radius_km": The search radius in kilometers. Default to 5 if not specified. Parse phrases like "within 10km" or "near" (default 5km for "near").
- "activity_description": The semantic description of the workout/activity being searched for. This should capture the workout type and any intensity or style qualifiers.
- "has_location_filter": true if the query mentions a geographic location, false otherwise.

Examples:
- "Find runners who did HYROX training near Central Park" → {{"location": "Central Park, New York", "radius_km": 5, "activity_description": "HYROX training", "has_location_filter": true}}
- "Who has done trail runs within 10km of Golden Gate Bridge?" → {{"location": "Golden Gate Bridge, San Francisco", "radius_km": 10, "activity_description": "trail runs", "has_location_filter": true}}
- "Show me high-intensity interval workouts" → {{"location": null, "radius_km": 5, "activity_description": "high-intensity interval workouts", "has_location_filter": false}}

User Query: {query}

Return ONLY the JSON object, no other text."""


def parse_user_intent(query: str) -> dict:
    """Use Llama 3.3 70B (via Groq) to extract structured intent from natural language."""
    llm = get_llm(temperature=0.0)
    response = llm.invoke(INTENT_PROMPT.format(query=query))
    
    # Parse the JSON response
    content = response.content.strip()
    # Handle potential markdown code blocks in the response
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()
    
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        # Fallback: return a basic structure
        return {
            "location": None,
            "radius_km": 5,
            "activity_description": query,
            "has_location_filter": False,
        }


# ── Step 2: Geocoding ─────────────────────────────────────────────────────────

# Well-known fitness locations as fallback cache
KNOWN_LOCATIONS = {
    "central park": (40.7829, -73.9654),
    "central park, new york": (40.7829, -73.9654),
    "golden gate bridge": (37.8199, -122.4783),
    "golden gate bridge, san francisco": (37.8199, -122.4783),
    "hyde park": (51.5073, -0.1657),
    "hyde park, london": (51.5073, -0.1657),
    "london bridge": (51.5079, -0.0877),
    "brooklyn bridge": (40.7061, -73.9969),
    "times square": (40.7580, -73.9855),
    "embarcadero": (37.7955, -122.3937),
    "embarcadero, san francisco": (37.7955, -122.3937),
    "regents park": (51.5313, -0.1570),
    "regent's park": (51.5313, -0.1570),
    "regents park, london": (51.5313, -0.1570),
    "richmond park": (51.4430, -0.2749),
    "prospect park": (40.6602, -73.9690),
    "prospect park, brooklyn": (40.6602, -73.9690),
    "twin peaks": (37.7544, -122.4477),
    "twin peaks, san francisco": (37.7544, -122.4477),
}


def geocode_location(location_name: str) -> tuple:
    """
    Convert a place name to (latitude, longitude) coordinates.
    First checks the local cache, then falls back to Nominatim (free, no API key).
    Returns (lat, lon) or None if geocoding fails.
    """
    if location_name is None:
        return None

    # Check cache first (case-insensitive)
    cache_key = location_name.lower().strip()
    if cache_key in KNOWN_LOCATIONS:
        return KNOWN_LOCATIONS[cache_key]

    # Fall back to Nominatim
    try:
        geolocator = Nominatim(user_agent="geospatial-fitness-graphrag")
        location = geolocator.geocode(location_name, timeout=10)
        if location:
            return (location.latitude, location.longitude)
    except GeocoderTimedOut:
        pass

    return None


# ── Step 3: Embed the Semantic Query ──────────────────────────────────────────

def embed_query(text: str) -> list:
    """Embed the activity description locally using sentence-transformers."""
    embeddings = get_embeddings()
    return embeddings.embed_query(text)


# ── Step 4: Build and Execute the Multi-Step Cypher ───────────────────────────

GEOSPATIAL_VECTOR_QUERY = """
// STEP 1: Geospatial Filter (The Anchor)
// Find all Route nodes within the specified radius of the target coordinates.
MATCH (r:Route)
WHERE point.distance(r.location, point({latitude: $lat, longitude: $lon})) < $radius_m

// STEP 2: First Hop (Graph Traversal)
// From those nearby routes, find the workouts that occurred on them.
MATCH (w:Workout)-[:RUNS_ON]->(r)

// STEP 3: Vector Semantic Filter
// Calculate cosine similarity between user query embedding and workout summaries.
WITH r, w, vector.similarity.cosine(w.summary_embedding, $query_embedding) AS semanticScore
WHERE semanticScore > $similarity_threshold

// STEP 4: Second Hop (Graph Traversal)
// From the filtered workouts, find the runners who recorded them.
MATCH (u:Runner)-[:RECORDED]->(w)

// STEP 5: Aggregation
// Return structured context, ordered by relevance.
RETURN 
    u.name AS RunnerName,
    u.age AS RunnerAge,
    u.fitness_level AS FitnessLevel,
    w.type AS WorkoutType,
    w.intensity AS Intensity,
    w.duration_min AS DurationMin,
    w.summary AS WorkoutSummary,
    w.date AS WorkoutDate,
    r.name AS RouteName,
    r.city AS RouteCity,
    r.terrain AS Terrain,
    r.distance_km AS RouteDistanceKm,
    round(point.distance(r.location, point({latitude: $lat, longitude: $lon})) / 1000.0, 2) AS DistanceFromTargetKm,
    round(semanticScore, 4) AS SemanticScore
ORDER BY semanticScore DESC
LIMIT 20
"""

SEMANTIC_ONLY_QUERY = """
// No geospatial filter — search all workouts by semantic similarity.
MATCH (w:Workout)
WITH w, vector.similarity.cosine(w.summary_embedding, $query_embedding) AS semanticScore
WHERE semanticScore > $similarity_threshold

MATCH (u:Runner)-[:RECORDED]->(w)
MATCH (w)-[:RUNS_ON]->(r:Route)

RETURN 
    u.name AS RunnerName,
    u.age AS RunnerAge,
    u.fitness_level AS FitnessLevel,
    w.type AS WorkoutType,
    w.intensity AS Intensity,
    w.duration_min AS DurationMin,
    w.summary AS WorkoutSummary,
    w.date AS WorkoutDate,
    r.name AS RouteName,
    r.city AS RouteCity,
    r.terrain AS Terrain,
    r.distance_km AS RouteDistanceKm,
    round(semanticScore, 4) AS SemanticScore
ORDER BY semanticScore DESC
LIMIT 20
"""


def build_and_execute_query(
    graph,
    lat: float = None,
    lon: float = None,
    radius_km: float = 5.0,
    query_embedding: list = None,
    similarity_threshold: float = 0.3,
    has_location_filter: bool = True,
) -> tuple:
    """
    Build and execute the appropriate Cypher query.
    Returns (results, cypher_query_used) tuple.
    """
    if has_location_filter and lat is not None and lon is not None:
        cypher = GEOSPATIAL_VECTOR_QUERY
        params = {
            "lat": lat,
            "lon": lon,
            "radius_m": radius_km * 1000,
            "query_embedding": query_embedding,
            "similarity_threshold": similarity_threshold,
        }
    else:
        cypher = SEMANTIC_ONLY_QUERY
        params = {
            "query_embedding": query_embedding,
            "similarity_threshold": similarity_threshold,
        }

    results = graph.query(cypher, params=params)
    return results, cypher


# ── Step 5: Synthesize Natural Language Answer ────────────────────────────────

ANSWER_PROMPT = """You are a helpful fitness assistant for a geospatial running app. Based on the user's question and the structured data retrieved from the graph database, provide a clear, informative, and friendly answer.

**User Question:** {question}

**Retrieved Data:**
{context}

Instructions:
- Summarize the key findings in natural language.
- Mention specific runner names, workout types, routes, and distances when relevant.
- If the results include semantic scores, you can mention how relevant the matches are.
- If no results were found, suggest the user try a different location, radius, or activity type.
- Keep the answer concise but informative (2-4 paragraphs max).
- Use a friendly, encouraging fitness-oriented tone."""


def synthesize_answer(question: str, results: list) -> str:
    """Pass structured results to Llama 3.3 70B (via Groq) for natural language synthesis."""
    if not results:
        context = "No matching results were found in the database."
    else:
        # Format results as a readable table
        context_lines = []
        for i, row in enumerate(results, 1):
            parts = [f"Result {i}:"]
            for key, value in row.items():
                parts.append(f"  {key}: {value}")
            context_lines.append("\n".join(parts))
        context = "\n\n".join(context_lines)

    llm = get_llm(temperature=0.3)
    response = llm.invoke(ANSWER_PROMPT.format(question=question, context=context))
    return response.content


# ── Full Pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(query: str, graph) -> dict:
    """
    Execute the full 5-step geospatial GraphRAG pipeline.
    
    Returns a dict with:
    - intent: parsed user intent
    - coordinates: geocoded (lat, lon) or None
    - results: raw graph results
    - cypher: the Cypher query used
    - answer: natural language answer
    - steps: list of step descriptions for UI display
    """
    steps = []

    # Step 1: Parse intent
    steps.append({"step": 1, "name": "Intent Parsing", "status": "running"})
    intent = parse_user_intent(query)
    steps[-1]["status"] = "done"
    steps[-1]["detail"] = json.dumps(intent, indent=2)

    # Step 2: Geocode
    coordinates = None
    if intent.get("has_location_filter") and intent.get("location"):
        steps.append({"step": 2, "name": "Geocoding", "status": "running"})
        coordinates = geocode_location(intent["location"])
        steps[-1]["status"] = "done"
        if coordinates:
            steps[-1]["detail"] = f"({coordinates[0]:.4f}, {coordinates[1]:.4f})"
        else:
            steps[-1]["detail"] = "Could not geocode location"
            intent["has_location_filter"] = False
    else:
        steps.append({"step": 2, "name": "Geocoding", "status": "skipped", "detail": "No location filter"})

    # Step 3: Embed
    steps.append({"step": 3, "name": "Embedding", "status": "running"})
    query_embedding = embed_query(intent.get("activity_description", query))
    steps[-1]["status"] = "done"
    steps[-1]["detail"] = f"{len(query_embedding)}-dim vector"

    # Step 4: Execute Cypher
    steps.append({"step": 4, "name": "Cypher Execution", "status": "running"})
    lat = coordinates[0] if coordinates else None
    lon = coordinates[1] if coordinates else None
    results, cypher = build_and_execute_query(
        graph=graph,
        lat=lat,
        lon=lon,
        radius_km=intent.get("radius_km", 5),
        query_embedding=query_embedding,
        has_location_filter=intent.get("has_location_filter", False),
    )
    steps[-1]["status"] = "done"
    steps[-1]["detail"] = f"{len(results)} results found"

    # Step 5: Synthesize answer
    steps.append({"step": 5, "name": "Answer Synthesis", "status": "running"})
    answer = synthesize_answer(query, results)
    steps[-1]["status"] = "done"

    return {
        "intent": intent,
        "coordinates": coordinates,
        "results": results,
        "cypher": cypher,
        "answer": answer,
        "steps": steps,
    }
