"""Session planner: a cited plan for a learner's next session."""

from datetime import date
from functools import partial

import streamlit as st

from components import (
    footer,
    learner_select,
    render_items,
    run_service,
    section_heading,
    show_warnings,
    sources_expander,
    workspace_banner,
)
from vergent.services.planning import (
    FOCUS_QUESTION,
    SessionPlanResult,
    has_session_focus,
    plan_session,
)

workspace_banner(
    "Session planner",
    "Personalised therapy",
    "Turn a session goal into activities and accommodations grounded in the learner’s records.",
)
section_heading(
    "calendar_today",
    "Session details",
    "Choose a learner, set a date and enter a goal or therapy type.",
)

with st.form("planner"):
    profile, schedule = st.columns(2, gap="medium")
    with profile:
        learner_id = learner_select("planner_learner")
    as_of = schedule.date_input("Plan as of", value=date.today(), max_value=date.today())
    goal = st.text_area(
        "Session goal or therapy type",
        placeholder="e.g. practise turn-taking, speech therapy or occupational therapy",
    )
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        st.markdown(":material/auto_awesome: &nbsp; Includes supporting sources")
        submitted = st.form_submit_button(
            "Draft session plan", type="primary", icon=":material/edit_calendar:"
        )

if submitted and learner_id:
    if not has_session_focus(goal):
        st.session_state.pop("planner_result", None)
        st.error(FOCUS_QUESTION)
    else:
        run_service(
            "planner_result",
            "Retrieving records and drafting the plan…",
            partial(plan_session, learner_id, goal, as_of=as_of),
        )

result: SessionPlanResult | None = st.session_state.get("planner_result")
if result:
    st.subheader(f"Session plan for {result.learner_id}")
    st.markdown(f"**Session focus:** {result.goal}")
    show_warnings(result.warnings)
    plan = result.plan
    if plan is None:
        st.info("No AI plan was generated. See the warnings above.")
    else:
        if plan.insufficient_evidence:
            st.warning(
                "The AI reported that the records do not give enough evidence for a "
                "confident plan. Treat it as a starting point only.",
                icon="⚠️",
            )
        for heading, items in [
            ("Goals", plan.goals),
            ("Activities", plan.activities),
            ("Accommodations", plan.accommodations),
            ("Rationale", [plan.rationale]),
        ]:
            with st.container(key=f"result-plan-{heading}"):
                st.markdown(f"#### {heading}")
                render_items(items, result.sources)
    sources_expander(result.sources)

footer()
