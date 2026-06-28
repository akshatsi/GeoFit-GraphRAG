"""
main.py — Streamlit UI for the Geospatial Fitness GraphRAG application.

Run with:
    streamlit run main.py
"""

import streamlit as st
from config import get_graph, get_llm, get_embeddings, GROQ_API_KEY, NEO4J_URI
from query_engine import run_pipeline
from seed_data import seed_database


# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    layout="wide",
    page_title="GeoFit GraphRAG",
    page_icon="🌍",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }
    
    /* Step indicators */
    .step-box {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 12px 16px;
        margin: 6px 0;
        border-left: 4px solid #0f3460;
        color: #e0e0e0;
        font-size: 0.9rem;
    }
    .step-box.done {
        border-left-color: #00d2ff;
    }
    .step-box.skipped {
        border-left-color: #666;
        opacity: 0.6;
    }
    
    /* Result cards */
    .result-card {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
        border-radius: 16px;
        padding: 20px;
        margin: 12px 0;
        border: 1px solid rgba(0, 210, 255, 0.15);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    .result-card:hover {
        border-color: rgba(0, 210, 255, 0.4);
        box-shadow: 0 6px 30px rgba(0, 210, 255, 0.1);
    }
    
    /* Score badge */
    .score-badge {
        background: linear-gradient(135deg, #00d2ff, #3a7bd5);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    
    /* Metric boxes */
    .metric-row {
        display: flex;
        gap: 8px;
        margin-top: 8px;
        flex-wrap: wrap;
    }
    .metric-tag {
        background: rgba(255, 255, 255, 0.08);
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 0.8rem;
        color: #b0b0b0;
    }
    
    /* Header styling */
    .app-title {
        background: linear-gradient(135deg, #00d2ff, #3a7bd5, #a855f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0;
    }
    .app-subtitle {
        color: #888;
        font-size: 1.1rem;
        margin-top: 0;
    }
    
    /* Example query chips */
    .example-chip {
        background: rgba(0, 210, 255, 0.1);
        border: 1px solid rgba(0, 210, 255, 0.2);
        color: #00d2ff;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.85rem;
        cursor: pointer;
        display: inline-block;
        margin: 4px;
    }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🌍 GeoFit GraphRAG")
    st.markdown("*Geospatial + Semantic + Graph*")
    st.divider()

    # Connection status
    st.markdown("### ⚡ Connection Status")

    # Groq
    if GROQ_API_KEY:
        st.success("✅ Groq API (Llama 3.3 70B)", icon="🤖")
    else:
        st.error("❌ Groq API key not set", icon="🤖")
        st.caption("Add `GROQ_API_KEY` to your `.env` file")

    # Neo4j
    if NEO4J_URI:
        try:
            if "graph" not in st.session_state:
                st.session_state["graph"] = get_graph()
            st.success("✅ Neo4j AuraDB connected", icon="🗄️")
        except Exception as e:
            st.error(f"❌ Neo4j: {e}", icon="🗄️")
    else:
        st.error("❌ Neo4j URI not set", icon="🗄️")
        st.caption("Add `NEO4J_URI` to your `.env` file")

    st.divider()

    # Seed data button
    st.markdown("### 🌱 Seed Data")
    st.caption("Load synthetic fitness data into Neo4j (30 routes, 50 runners, 200 workouts)")
    if st.button("🚀 Seed Database", use_container_width=True, type="primary"):
        with st.spinner("Seeding database... This may take a minute."):
            try:
                seed_database()
                st.success("Database seeded successfully!")
                # Refresh the graph connection to pick up new schema
                st.session_state["graph"] = get_graph()
            except Exception as e:
                st.error(f"Seeding failed: {e}")

    st.divider()

    # App info
    with st.expander("ℹ️ How It Works"):
        st.markdown("""
        **5-Step Pipeline:**
        1. 🧠 **Intent Parsing** — LLM extracts location, radius, and activity
        2. 📍 **Geocoding** — Converts place names to coordinates
        3. 🔢 **Embedding** — Embeds activity description locally
        4. ⚡ **Cypher** — Geospatial + Vector + Graph query
        5. 💬 **Answer** — LLM synthesizes natural language response
        
        **Stack:** Groq (Llama 3.3) · sentence-transformers · Neo4j · Streamlit
        """)


# ── Main Content ──────────────────────────────────────────────────────────────

st.markdown('<p class="app-title">GeoFit GraphRAG</p>', unsafe_allow_html=True)
st.markdown('<p class="app-subtitle">Find runners, workouts, and routes using natural language — powered by geospatial, semantic, and graph search.</p>', unsafe_allow_html=True)

st.markdown("")

# Example queries
st.markdown("**💡 Try an example:**")
example_queries = [
    "Find me runners who have done high-intensity HYROX training within 5km of Central Park",
    "Who has done trail runs within 10km of Golden Gate Bridge?",
    "Show me marathon runners near Hyde Park in London",
    "Find ultra-endurance workouts near Richmond Park",
    "Who does interval training near the Embarcadero?",
]

# Create columns for example query buttons
cols = st.columns(2)
for i, eq in enumerate(example_queries):
    with cols[i % 2]:
        if st.button(f"🔍 {eq}", key=f"example_{i}", use_container_width=True):
            st.session_state["query_input"] = eq

st.markdown("")
st.divider()

# Query input
query = st.text_input(
    "🔎 Ask a question about runners, workouts, or routes:",
    value=st.session_state.get("query_input", ""),
    placeholder="e.g., Find runners who did HYROX near Central Park...",
    key="main_query",
)

# Run query
if st.button("⚡ Search", type="primary", use_container_width=True) and query:
    if "graph" not in st.session_state:
        st.error("❌ Please connect to Neo4j first. Check your `.env` file and restart the app.")
    elif not GROQ_API_KEY:
        st.error("❌ Please set your `GROQ_API_KEY` in the `.env` file.")
    else:
        # Execute the pipeline with progress tracking
        progress_container = st.container()
        
        with st.spinner("Running the 5-step GraphRAG pipeline..."):
            try:
                result = run_pipeline(query, st.session_state["graph"])
            except Exception as e:
                st.error(f"Pipeline error: {e}")
                st.stop()

        # ── Display Results ───────────────────────────────────────────────

        # Pipeline steps
        with st.expander("🔬 Pipeline Steps", expanded=False):
            for step in result["steps"]:
                icon = "✅" if step["status"] == "done" else "⏭️" if step["status"] == "skipped" else "🔄"
                status_class = step["status"]
                detail = step.get("detail", "")
                st.markdown(
                    f'<div class="step-box {status_class}">'
                    f'{icon} <strong>Step {step["step"]}:</strong> {step["name"]} '
                    f'<span style="color: #888;">— {detail}</span></div>',
                    unsafe_allow_html=True,
                )

        # Parsed Intent
        with st.expander("🧠 Parsed Intent", expanded=False):
            col1, col2, col3 = st.columns(3)
            intent = result["intent"]
            with col1:
                st.metric("📍 Location", intent.get("location", "None"))
            with col2:
                st.metric("📏 Radius", f"{intent.get('radius_km', 5)} km")
            with col3:
                st.metric("🎯 Activity", intent.get("activity_description", "—"))
            
            if result["coordinates"]:
                st.caption(f"Geocoded to: `({result['coordinates'][0]:.4f}, {result['coordinates'][1]:.4f})`")

        # Generated Cypher
        with st.expander("📝 Generated Cypher Query", expanded=False):
            st.code(result["cypher"], language="cypher")

        st.divider()

        # Answer
        st.markdown("### 💬 Answer")
        st.markdown(result["answer"])

        st.divider()

        # Result cards
        if result["results"]:
            st.markdown(f"### 📊 Detailed Results ({len(result['results'])} matches)")
            
            for i, row in enumerate(result["results"]):
                with st.container():
                    st.markdown(
                        f'<div class="result-card">'
                        f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                        f'<h4 style="margin:0; color:#fff;">🏃 {row.get("RunnerName", "Unknown")}</h4>'
                        f'<span class="score-badge">Score: {row.get("SemanticScore", 0):.2f}</span>'
                        f'</div>'
                        f'<div class="metric-row">'
                        f'<span class="metric-tag">🏋️ {row.get("WorkoutType", "—")}</span>'
                        f'<span class="metric-tag">🔥 {row.get("Intensity", "—")} intensity</span>'
                        f'<span class="metric-tag">⏱️ {row.get("DurationMin", "—")} min</span>'
                        f'<span class="metric-tag">💪 {row.get("FitnessLevel", "—")}</span>'
                        f'<span class="metric-tag">📍 {row.get("RouteName", "—")} ({row.get("RouteCity", "")})</span>'
                        + (f'<span class="metric-tag">📏 {row.get("DistanceFromTargetKm", "—")} km away</span>' if "DistanceFromTargetKm" in row else '')
                        + f'</div>'
                        f'<p style="color:#aaa; margin-top:10px; font-size:0.9rem;">{row.get("WorkoutSummary", "")}</p>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.info("No matching results found. Try adjusting the location, radius, or activity description.")

# Clear query input after use
if "query_input" in st.session_state and st.session_state.get("main_query") == st.session_state.get("query_input"):
    del st.session_state["query_input"]
