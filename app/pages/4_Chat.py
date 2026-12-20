"""A learner-scoped conversation with the Vergent agent."""

import psycopg
import streamlit as st

from components import (
    footer,
    learner_select,
    render_source,
    section_heading,
    suggestions,
    workspace_banner,
)
from vergent.agent import AgentResponse, ask

workspace_banner(
    "Ask Vergent",
    "Your therapeutic AI assistant",
    "Explore progress, find similar learners and plan a session in one conversation.",
)
section_heading("forum", "Your conversation", "Choose a learner to focus the conversation.")

pending = st.session_state.pop("pending_chat", None)
if pending:
    st.session_state.chat_learner = pending[0]

with st.container(key="chat-controls"):
    selector, reset = st.columns([3, 1], vertical_alignment="bottom")
    try:
        with selector:
            learner = learner_select("chat_learner")
    except psycopg.OperationalError:
        st.error("Can't reach PostgreSQL. Start it with `docker compose up -d --wait`.")
        st.stop()
    if not learner:
        st.stop()
    if (
        reset.button("Clear chat", icon=":material/restart_alt:", width="stretch")
        or st.session_state.get("chat_target") != learner
    ):
        st.session_state.chat_target = learner
        st.session_state.chat_turns = []
        st.session_state.chat_question = ""


def render(question: str, response: AgentResponse) -> None:
    with st.chat_message("user", avatar=":material/person:"):
        st.text(question)
    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        st.text(response.answer)
        if response.tools_executed:
            st.caption("Tools used · " + " · ".join(response.tools_executed))
        for limitation in response.limitations:
            st.warning(limitation)
        if response.citations:
            with st.expander(f"Verified sources ({len(response.citations)})"):
                for source in response.citations:
                    render_source(source)
                    if source.chunk_id:
                        st.caption(source.chunk_id)


def fill_prompt(prompt: str) -> None:
    st.session_state.chat_question = prompt


turns = st.session_state.chat_turns
messages = st.container()
with messages:
    for question, response in turns:
        render(question, response)

# Keep the starter input next to the learner picker and pin it during a conversation.
input_area = st if turns or pending else st.container(key="chat-starter")
question = input_area.chat_input(f"Ask about {learner}…", max_chars=2000, key="chat_question")
if pending:
    question = pending[1]
if question:
    history = [(q, r.answer) for q, r in turns if not r.insufficient_evidence]
    try:
        with st.spinner("Checking learner records…"):
            response = ask(question, learner, history=history)
    except psycopg.OperationalError:
        st.error("Could not load learner records. Check the database connection.")
    else:
        turns.append((question, response))
        with messages:
            render(question, response)
elif not turns:
    suggestions(learner, fill_prompt)

footer()
