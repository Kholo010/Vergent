"""Vergent workspace and navigation."""

import re

import psycopg
import streamlit as st

from components import brain_icon, footer, page_setup, suggestions, workspace_banner
from vergent.config import get_settings
from vergent.db import repositories as repo


def key_status(name: str, configured: bool, without: str) -> None:
    if configured:
        st.markdown(f":green-badge[✓ configured] **{name}**")
    else:
        st.markdown(f":orange-badge[⚠ not configured] **{name}**: {without}")


def set_question(prompt: str) -> None:
    st.session_state.home_question = prompt
    st.session_state.last_suggestion = prompt


def update_suggestion() -> None:
    previous = st.session_state.get("last_suggestion")
    if previous and st.session_state.get("home_question") == previous:
        set_question(re.sub(r"\bL-\d{3}\b", st.session_state.home_learner, previous))


def composer(learners: list[str]) -> None:
    target = st.session_state.get("chat_target", "L-014")
    with st.container(key="assistant-heading", horizontal=True, vertical_alignment="center"):
        st.markdown(":material/auto_awesome:")
        st.html("<h2>How can I assist you today?</h2><p>Ask in your own words.</p>")
        learner = st.selectbox(
            "Learner",
            learners,
            index=learners.index(target) if target in learners else 0,
            format_func=lambda lid: f"Learner · {lid}",
            label_visibility="collapsed",
            width=165,
            key="home_learner",
            on_change=update_suggestion,
        )
    with st.form("composer"):
        question = st.text_area(
            "Your question",
            placeholder="Ask about a learner, their progress or plan a therapy session…",
            height=95,
            label_visibility="collapsed",
            key="home_question",
            max_chars=2000,
        )
        with st.container(
            horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
        ):
            st.markdown(":material/auto_awesome: &nbsp; Automatic tool selection")
            submitted = st.form_submit_button(
                "Ask AI",
                type="primary",
                icon=":material/arrow_upward:",
                icon_position="right",
                width=142,
            )
    if submitted:
        if question and question.strip():
            st.session_state.pending_chat = (learner, question.strip())
            st.switch_page(chat)
        else:
            st.warning("Enter a question or choose a suggestion below.")
    suggestions(learner, set_question)


def home() -> None:
    workspace_banner(
        "Welcome to Vergent.",
        "Your therapeutic AI assistant",
        "Ask questions, discover learner insights and create personalised therapy plans "
        "— all in one place.",
    )
    try:
        counts = repo.table_counts()
        learners = repo.list_learner_ids()
    except psycopg.OperationalError:
        counts = None
        st.error("Can't reach PostgreSQL. Start it with `docker compose up -d --wait`.")
    else:
        if counts["chunks"] == 0:
            st.warning("No chunks yet. Run `uv run python scripts/build_index.py`.")
        if learners:
            composer(learners)
        else:
            st.warning("No learners found. Run `scripts/seed.py` to load the synthetic data.")

    footer()
    settings = get_settings()
    with st.expander("System status"):
        if counts is not None:
            with st.container(key="overview"):
                for col, (label, key) in zip(
                    st.columns(4),
                    [
                        ("Learners", "learners"),
                        ("Records", "records"),
                        ("Progress measures", "progress_measures"),
                        ("Searchable chunks", "chunks"),
                    ],
                    strict=True,
                ):
                    col.metric(label, counts[key])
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
        icon=":material/calendar_today:",
        help="Draft a personalised plan with citations for the next session.",
    ),
    st.Page(
        "pages/3_Progress_Analysis.py",
        title="Progress analysis",
        icon=":material/trending_up:",
        help="Track development and compare scores before and during interventions.",
    ),
]
chat = st.Page("pages/4_Chat.py", title="Ask Vergent", icon=":material/forum:")
pages = [start, chat, *workflows]
current = st.navigation(pages, position="hidden")
page_setup(current.title, current.icon or "🧭")
with st.sidebar.container(key="navigation"):
    with st.container(key="brand", horizontal=True, vertical_alignment="center"):
        st.html(brain_icon("#155F65"), width=50)
        with st.container(gap=None):
            st.title("Vergent")
            st.markdown("Therapeutic intelligence")
    st.html('<div class="nav-heading">Workspace</div>')
    for page in pages:
        with st.container(key="active" if current == page else f"nav_{page.url_path or 'home'}"):
            st.page_link(page, width="stretch")
    with st.container(key="workspace-note", horizontal=True, vertical_alignment="center"):
        st.markdown(":material/info:")
        st.markdown("**AI-assisted workspace**  \nSynthetic data · MVP")
current.run()
