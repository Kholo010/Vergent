"""Vergent: home page and system status."""

import psycopg
import streamlit as st

from components import footer, page_setup
from vergent.config import get_settings
from vergent.db import repositories as repo

page_setup("Home", "🧭")

st.title("Vergent")
st.markdown(
    "**AI decision support for therapists working with neurodivergent learners.** "
    "Vergent retrieves and connects a learner's records with hybrid search (semantic + "
    "keyword + structured filters, fused with Reciprocal Rank Fusion) and writes answers "
    "that cite their sources."
)

cols = st.columns(3)
pages = [
    (
        "pages/1_Learner_Matching.py",
        "Learner matching",
        "🧩",
        "Find learners with similar developmental profiles, medications and home "
        "environments, and see what worked for them.",
    ),
    (
        "pages/2_Session_Planner.py",
        "Session planner",
        "🗓️",
        "Draft a personalised, cited plan for a learner's next session.",
    ),
    (
        "pages/3_Progress_Analysis.py",
        "Progress analysis",
        "📈",
        "Track development over time and compare scores before and during each intervention.",
    ),
]
for col, (path, label, icon, description) in zip(cols, pages, strict=True):
    with col.container(border=True):
        st.page_link(path, label=f"**{label}**", icon=icon)
        st.caption(description)

st.subheader("System status")
settings = get_settings()
try:
    counts = repo.table_counts()
    metrics = st.columns(4)
    metrics[0].metric("Learners", counts["learners"])
    metrics[1].metric("Records", counts["records"])
    metrics[2].metric("Searchable chunks", counts["chunks"])
    metrics[3].metric("Progress measures", counts["progress_measures"])
    if counts["chunks"] == 0:
        st.warning("No chunks yet. Run `uv run python scripts/build_index.py`.")
except psycopg.OperationalError:
    st.error("Can't reach PostgreSQL. Start it with `docker compose up -d --wait`.")


def key_status(name: str, configured: bool, without: str) -> None:
    if configured:
        st.markdown(f":green-badge[✓ configured] **{name}**")
    else:
        st.markdown(f":orange-badge[⚠ not configured] **{name}**: {without}")


key_status(
    "OpenAI",
    bool(settings.openai_api_key and settings.openai_api_key.get_secret_value()),
    "no semantic search and no AI text; rankings and statistics still work.",
)
key_status(
    "Pinecone",
    bool(settings.pinecone_api_key and settings.pinecone_api_key.get_secret_value()),
    "search falls back to keyword-only.",
)

footer()
