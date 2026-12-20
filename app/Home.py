"""Vergent workspace and navigation."""

import psycopg
import streamlit as st

from components import footer, page_setup
from vergent.config import get_settings
from vergent.db import repositories as repo


def key_status(name: str, configured: bool, without: str) -> None:
    if configured:
        st.markdown(f":green-badge[✓ configured] **{name}**")
    else:
        st.markdown(f":orange-badge[⚠ not configured] **{name}**: {without}")


def home() -> None:
    st.html("""
        <section class="welcome">
            <span>Personalised support, powered by AI</span>
            <h1>Welcome to Vergent.</h1>
            <p>Understand every learner better.</p>
        </section>
    """)

    try:
        counts = repo.table_counts()
    except psycopg.OperationalError:
        counts = None
        st.error("Can't reach PostgreSQL. Start it with `docker compose up -d --wait`.")
    else:
        with st.container(key="overview"):
            learners, records, measures = st.columns(3)
            learners.metric("Learners", counts["learners"])
            records.metric("Records", counts["records"])
            measures.metric("Progress measures", counts["progress_measures"])
        if counts["chunks"] == 0:
            st.warning("No chunks yet. Run `uv run python scripts/build_index.py`.")

    st.subheader("How can we support you today?")
    with st.container(key="workflows"):
        for col, page in zip(st.columns(3), workflows, strict=True):
            with col.container(key=page.url_path):
                st.page_link(page, width="stretch")

    settings = get_settings()
    with st.expander("System status"):
        if counts is not None:
            st.metric("Searchable chunks", counts["chunks"])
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


start = st.Page(home, title="Home", icon=":material/home:", default=True)
workflows = [
    st.Page(
        "pages/1_Learner_Matching.py",
        title="Learner matching",
        icon=":material/group:",
        help="Find learners with similar profiles and see what worked for them.",
    ),
    st.Page(
        "pages/2_Session_Planner.py",
        title="Session planner",
        icon=":material/assignment:",
        help="Draft a personalised plan with citations for the next session.",
    ),
    st.Page(
        "pages/3_Progress_Analysis.py",
        title="Progress analysis",
        icon=":material/monitoring:",
        help="Track development and compare scores before and during interventions.",
    ),
]
pages = [start, *workflows]
current = st.navigation(pages, position="hidden")
page_setup(current.title, current.icon or "🧭")
with st.sidebar:
    with st.container(key="brand", horizontal=True, vertical_alignment="center"):
        st.markdown(":material/account_tree:")
        st.title("Vergent")
    for page in pages:
        with st.container(key="active" if current == page else f"nav_{page.url_path or 'home'}"):
            st.page_link(page, width="stretch")
    st.caption("AI-assisted workspace")
current.run()
