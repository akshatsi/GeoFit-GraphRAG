"""
seed_data.py — Generates and loads realistic synthetic fitness data into Neo4j.

Creates:
- 30 Routes across NYC, San Francisco, and London with real coordinates
- 50 Runners with varying fitness profiles
- 200 Workouts (HYROX, marathon, 5K, interval, trail run, etc.)

Embeddings are generated LOCALLY using sentence-transformers — no API calls needed.

Usage:
    python seed_data.py
"""

import random
from config import get_graph, get_embeddings
from schema import ensure_schema


# ── Route Data (real coordinates) ─────────────────────────────────────────────

ROUTES = [
    # NYC
    {"name": "Central Park Loop", "lat": 40.7829, "lon": -73.9654, "distance_km": 10.0, "terrain": "paved", "city": "NYC"},
    {"name": "Brooklyn Bridge Path", "lat": 40.7061, "lon": -73.9969, "distance_km": 3.2, "terrain": "paved", "city": "NYC"},
    {"name": "Hudson River Greenway", "lat": 40.7580, "lon": -74.0024, "distance_km": 8.5, "terrain": "paved", "city": "NYC"},
    {"name": "Prospect Park Trail", "lat": 40.6602, "lon": -73.9690, "distance_km": 5.6, "terrain": "mixed", "city": "NYC"},
    {"name": "Riverside Park South", "lat": 40.7956, "lon": -73.9738, "distance_km": 4.0, "terrain": "paved", "city": "NYC"},
    {"name": "Randalls Island Circuit", "lat": 40.7934, "lon": -73.9210, "distance_km": 6.8, "terrain": "mixed", "city": "NYC"},
    {"name": "East River Esplanade", "lat": 40.7489, "lon": -73.9680, "distance_km": 5.0, "terrain": "paved", "city": "NYC"},
    {"name": "Van Cortlandt Park XC", "lat": 40.8970, "lon": -73.8864, "distance_km": 7.2, "terrain": "trail", "city": "NYC"},
    {"name": "Governors Island Loop", "lat": 40.6892, "lon": -74.0167, "distance_km": 3.5, "terrain": "paved", "city": "NYC"},
    {"name": "Astoria Park Waterfront", "lat": 40.7782, "lon": -73.9230, "distance_km": 2.8, "terrain": "paved", "city": "NYC"},
    # San Francisco
    {"name": "Golden Gate Bridge Trail", "lat": 37.8199, "lon": -122.4783, "distance_km": 5.4, "terrain": "mixed", "city": "SF"},
    {"name": "Embarcadero Waterfront", "lat": 37.7955, "lon": -122.3937, "distance_km": 6.0, "terrain": "paved", "city": "SF"},
    {"name": "Golden Gate Park Panhandle", "lat": 37.7694, "lon": -122.4529, "distance_km": 8.0, "terrain": "mixed", "city": "SF"},
    {"name": "Lands End Trail", "lat": 37.7876, "lon": -122.5057, "distance_km": 5.5, "terrain": "trail", "city": "SF"},
    {"name": "Twin Peaks Summit Loop", "lat": 37.7544, "lon": -122.4477, "distance_km": 3.0, "terrain": "hilly", "city": "SF"},
    {"name": "Crissy Field Beach Run", "lat": 37.8039, "lon": -122.4631, "distance_km": 4.2, "terrain": "sand", "city": "SF"},
    {"name": "Lake Merced Path", "lat": 37.7283, "lon": -122.4933, "distance_km": 7.5, "terrain": "paved", "city": "SF"},
    {"name": "Presidio Trails", "lat": 37.7989, "lon": -122.4662, "distance_km": 6.5, "terrain": "trail", "city": "SF"},
    {"name": "Baker Beach Coastal", "lat": 37.7936, "lon": -122.4836, "distance_km": 2.5, "terrain": "sand", "city": "SF"},
    {"name": "Mission Creek Loop", "lat": 37.7707, "lon": -122.3930, "distance_km": 4.0, "terrain": "paved", "city": "SF"},
    # London
    {"name": "Hyde Park Serpentine", "lat": 51.5073, "lon": -0.1657, "distance_km": 5.0, "terrain": "paved", "city": "London"},
    {"name": "Thames Path South Bank", "lat": 51.5055, "lon": -0.1063, "distance_km": 7.0, "terrain": "paved", "city": "London"},
    {"name": "Regents Park Outer Circle", "lat": 51.5313, "lon": -0.1570, "distance_km": 4.5, "terrain": "paved", "city": "London"},
    {"name": "Richmond Park Deer Trail", "lat": 51.4430, "lon": -0.2749, "distance_km": 12.0, "terrain": "trail", "city": "London"},
    {"name": "Hampstead Heath Hills", "lat": 51.5617, "lon": -0.1636, "distance_km": 6.0, "terrain": "hilly", "city": "London"},
    {"name": "Victoria Park Canal", "lat": 51.5365, "lon": -0.0395, "distance_km": 4.8, "terrain": "paved", "city": "London"},
    {"name": "Battersea Park River Loop", "lat": 51.4791, "lon": -0.1564, "distance_km": 3.5, "terrain": "paved", "city": "London"},
    {"name": "Greenwich Park Observatory", "lat": 51.4769, "lon": -0.0005, "distance_km": 5.2, "terrain": "hilly", "city": "London"},
    {"name": "Wimbledon Common XC", "lat": 51.4368, "lon": -0.2267, "distance_km": 8.0, "terrain": "trail", "city": "London"},
    {"name": "Canary Wharf Docklands", "lat": 51.5054, "lon": -0.0235, "distance_km": 5.5, "terrain": "paved", "city": "London"},
]


# ── Runner Data ───────────────────────────────────────────────────────────────

FIRST_NAMES = [
    "Alex", "Jordan", "Sam", "Taylor", "Morgan", "Casey", "Riley", "Quinn",
    "Avery", "Drew", "Jamie", "Reese", "Skyler", "Cameron", "Dakota",
    "Emerson", "Finley", "Harper", "Kai", "Logan", "Micah", "Noel",
    "Parker", "Rowan", "Sage", "Blake", "Charlie", "Devon", "Ellis",
    "Frankie", "Gray", "Hayden", "Indigo", "Jules", "Kendall", "Lane",
    "Marley", "Nico", "Oakley", "Peyton", "Remy", "Shannon", "Tatum",
    "Val", "Winter", "Yael", "Zion", "Aria", "Brooks", "Cruz",
]

FITNESS_LEVELS = ["beginner", "intermediate", "advanced", "elite"]

def generate_runners(n=50):
    """Generate n synthetic runners."""
    runners = []
    for i in range(n):
        runners.append({
            "name": FIRST_NAMES[i % len(FIRST_NAMES)] + f" {chr(65 + i // len(FIRST_NAMES))}.",
            "age": random.randint(20, 55),
            "fitness_level": random.choice(FITNESS_LEVELS),
        })
    return runners


# ── Workout Data ──────────────────────────────────────────────────────────────

WORKOUT_TEMPLATES = [
    # HYROX-style
    {"type": "HYROX", "summaries": [
        "High-intensity HYROX simulation: 8x1km running intervals with sled pushes, burpee broad jumps, and wall balls between each segment. Total time 78 minutes. Heart rate peaked at 185bpm.",
        "Full HYROX race prep workout with ski erg, sled pull, burpee broad jumps, rowing, farmers carry, sandbag lunges, and wall balls. Ran 8km total at race pace.",
        "HYROX-style hybrid training session: alternated between 1km runs and functional fitness stations. Focused on transitions and maintaining pace under fatigue.",
        "Intense HYROX drill focusing on sled push technique and running economy. Completed 6 rounds of 800m run + 50m sled push. Average pace 4:30/km.",
        "HYROX competition training: full simulation with all 8 workout stations. Pushed hard on the rowing and ski erg. Finished mock race in 1:22:00.",
    ]},
    # Marathon / Long Distance
    {"type": "Marathon Training", "summaries": [
        "Long slow distance run of 32km at conversational pace. Practiced fueling strategy with gels every 45 minutes. Negative split the second half.",
        "Marathon pace tempo run: 16km at 4:45/km target pace. Felt strong throughout, legs responded well. Good confidence builder for race day.",
        "Easy recovery run of 10km following yesterday's long run. Kept heart rate below 140bpm. Focused on form and cadence.",
        "Marathon-specific hill workout: 20km with 400m elevation gain. Practiced power hiking uphills and controlled descents.",
        "Pre-marathon taper run: relaxed 8km shakeout with 4x100m strides. Feeling fresh and ready for race day.",
    ]},
    # 5K / Speed
    {"type": "5K Speed", "summaries": [
        "Track workout: 6x800m repeats at 5K race pace with 90 seconds rest. Hit all splits within 2 seconds of target. Legs felt sharp.",
        "5K time trial on flat course. Pushed hard from the start, ran 19:45. New personal best by 12 seconds.",
        "Speed development session: 10x400m at slightly faster than 5K pace with equal rest. Focused on relaxed turnover and arm drive.",
        "Fartlek run: 30 minutes of alternating 2 minutes hard / 1 minute easy. Total distance 7.5km. Great for building 5K fitness.",
        "Pre-race 5K shakeout: easy 3km with 3x200m pickups. Feeling light and ready for tomorrow's parkrun.",
    ]},
    # Trail Running
    {"type": "Trail Run", "summaries": [
        "Technical trail run through forest paths with significant elevation change. 15km with 600m ascent. Used poles for the steeper sections.",
        "Mountain trail run above the treeline. Beautiful views but challenging footing on loose rock. 12km at moderate effort.",
        "Trail running skills session: focused on downhill technique, foot placement, and maintaining rhythm over roots and rocks. 10km total.",
        "Night trail run with headlamp: 8km on familiar trails. Practiced navigating in low visibility conditions for upcoming ultra.",
        "Long trail adventure run: 25km on mixed terrain, creek crossings, and mud. Carried full hydration vest with 2L water.",
    ]},
    # Interval / HIIT
    {"type": "Interval Training", "summaries": [
        "High-intensity interval session: 8x3 minute efforts at VO2max with 2 minute jog recovery. Total session 40 minutes. Heart rate hit 190bpm.",
        "Pyramid intervals: 1-2-3-4-3-2-1 minutes at threshold pace with equal rest. Challenging but maintained form throughout.",
        "Tabata-style running intervals: 8x20 seconds all-out sprint with 10 seconds rest, repeated 4 times with 2 minute breaks. Brutal.",
        "Cruise intervals: 4x8 minutes at lactate threshold with 2 minute recovery jogs. Steady effort, building endurance at speed.",
        "Mixed intensity intervals on treadmill: incorporated incline sprints, flat speed work, and recovery jogs. 45 minutes total.",
    ]},
    # Recovery / Easy
    {"type": "Recovery Run", "summaries": [
        "Easy recovery jog around the park. 6km at very relaxed effort, heart rate stayed below 130bpm. Good active recovery day.",
        "Conversational pace run with a training partner. Covered 8km without checking the watch. Enjoyed the social aspect of running.",
        "Post-race recovery shuffle: 5km at whatever pace felt comfortable. Legs are sore from yesterday's race but movement helped.",
        "Light recovery run followed by 20 minutes of stretching and foam rolling. 4km total, focused entirely on form and relaxation.",
        "Zone 2 aerobic base run: 10km at easy effort, keeping heart rate between 130-145bpm. Building aerobic capacity.",
    ]},
    # Strength / Cross-training
    {"type": "Cross Training", "summaries": [
        "Gym-based strength session for runners: squats, deadlifts, lunges, and core work. Followed by 3km easy treadmill cool-down.",
        "Swimming cross-training: 2km pool session focusing on upper body endurance. Great non-impact complement to running.",
        "Cycling cross-training ride: 40km at moderate effort. Keeping legs moving without the impact of running. Good for recovery weeks.",
        "Yoga for runners session: 60 minutes of hip openers, hamstring stretches, and balance work. Flexibility is improving steadily.",
        "Functional strength circuit: box jumps, kettlebell swings, TRX rows, and plank variations. 3 rounds with running intervals between.",
    ]},
    # Ultra / Endurance
    {"type": "Ultra Training", "summaries": [
        "Back-to-back long run day 1: 35km on rolling trails. Practiced race nutrition with real food. Feeling strong at ultra-marathon distance.",
        "Ultra-specific training: 50km on mixed terrain with 1500m elevation gain. Walked the steep uphills, ran everything else. 6 hour effort.",
        "Night ultra simulation: ran from sunset to midnight covering 30km on familiar trails. Practiced gear management and headlamp running.",
        "Heat acclimatization run for upcoming desert ultra: 20km in midday sun wearing full race gear. Practiced hydration strategy.",
        "Ultra endurance test: 8 hours of continuous movement mixing running and hiking. Covered 55km. Testing mental fortitude.",
    ]},
]


def generate_workouts(runners, routes, n=200):
    """Generate n synthetic workouts, distributing across runners and routes."""
    workouts = []
    for i in range(n):
        template = random.choice(WORKOUT_TEMPLATES)
        summary = random.choice(template["summaries"])
        runner = random.choice(runners)
        route = random.choice(routes)
        intensity = random.choice(["low", "moderate", "high", "very high"])
        duration = random.randint(20, 240)

        workouts.append({
            "id": f"workout_{i:03d}",
            "type": template["type"],
            "intensity": intensity,
            "duration_min": duration,
            "summary": summary,
            "runner_name": runner["name"],
            "route_name": route["name"],
            "date": f"2025-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
        })
    return workouts


# ── Load into Neo4j ───────────────────────────────────────────────────────────

def seed_database():
    """Generate all data, compute embeddings, and load into Neo4j."""
    print("🏋️ Geospatial Fitness GraphRAG — Seed Data Loader")
    print("=" * 55)

    # 1. Connect & set up schema
    graph = ensure_schema()

    # 2. Clear existing data
    print("🗑️  Clearing existing data...")
    graph.query("MATCH (n) DETACH DELETE n")
    print("   ✅ Database cleared.\n")

    # 3. Generate data
    print("🎲 Generating synthetic data...")
    runners = generate_runners(50)
    routes = ROUTES
    workouts = generate_workouts(runners, routes, 200)
    print(f"   📍 {len(routes)} routes")
    print(f"   🏃 {len(runners)} runners")
    print(f"   💪 {len(workouts)} workouts\n")

    # 4. Compute embeddings locally
    print("🧠 Computing workout embeddings locally (sentence-transformers)...")
    embeddings_model = get_embeddings()
    summaries = [w["summary"] for w in workouts]
    vectors = embeddings_model.embed_documents(summaries)
    for w, vec in zip(workouts, vectors):
        w["summary_embedding"] = vec
    print(f"   ✅ Embedded {len(vectors)} workout summaries ({len(vectors[0])} dims).\n")

    # 5. Load routes
    print("📍 Loading routes...")
    for route in routes:
        graph.query(
            """
            MERGE (r:Route {name: $name})
            SET r.location = point({latitude: $lat, longitude: $lon}),
                r.distance_km = $distance_km,
                r.terrain = $terrain,
                r.city = $city
            """,
            params=route,
        )
    print(f"   ✅ {len(routes)} routes loaded.\n")

    # 6. Load runners
    print("🏃 Loading runners...")
    for runner in runners:
        graph.query(
            """
            MERGE (r:Runner {name: $name})
            SET r.age = $age,
                r.fitness_level = $fitness_level
            """,
            params=runner,
        )
    print(f"   ✅ {len(runners)} runners loaded.\n")

    # 7. Load workouts with relationships
    print("💪 Loading workouts + relationships...")
    for w in workouts:
        graph.query(
            """
            MATCH (runner:Runner {name: $runner_name})
            MATCH (route:Route {name: $route_name})
            CREATE (w:Workout {
                id: $id,
                type: $type,
                intensity: $intensity,
                duration_min: $duration_min,
                summary: $summary,
                summary_embedding: $summary_embedding,
                date: $date
            })
            CREATE (runner)-[:RECORDED]->(w)
            CREATE (w)-[:RUNS_ON]->(route)
            """,
            params=w,
        )
    print(f"   ✅ {len(workouts)} workouts loaded with relationships.\n")

    # 8. Verify
    result = graph.query("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS count")
    print("📊 Database summary:")
    for row in result:
        print(f"   {row['label']}: {row['count']} nodes")

    rel_result = graph.query("MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count")
    for row in rel_result:
        print(f"   {row['type']}: {row['count']} relationships")

    print("\n✅ Seed data loaded successfully!")


if __name__ == "__main__":
    seed_database()
