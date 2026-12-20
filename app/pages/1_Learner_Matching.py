"""Learner matching: similar learners, why they match, and what worked for them."""

from functools import partial

import streamlit as st

from components import (
    footer,
    learner_select,
    render_items,
    render_source,
    run_service,
    section_heading,
    show_effects,
    show_warnings,
    sources_expander,
    workspace_banner,
)
from vergent.services.matching import MatchingResult, Overlap, find_similar_learners

workspace_banner(
    "Learner matching",
    "Learner insights",
    "Compare learner profiles and explore how similar learners responded to interventions.",
)
section_heading(
    "group", "Find similar learners", "Choose a learner and how many matches to review."
)

with st.form("matching"):
    profile, quantity = st.columns(2, gap="medium")
    with profile:
        learner_id = learner_select("matching_learner")
    limit = quantity.slider("Number of matches", 3, 8, 5)
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        explain = st.toggle("AI explanation", value=True, help="Uses one OpenAI call per match.")
        submitted = st.form_submit_button(
            "Find similar learners", type="primary", icon=":material/group:"
        )

if submitted and learner_id:
    run_service(
        "matching_result",
        "Searching records and comparing profiles…",
        partial(find_similar_learners, learner_id, limit=limit, explain=explain),
    )


def overlap_lines(o: Overlap) -> list[str]:
    def listed(items: list) -> str:
        return ", ".join(str(i) for i in items) or "none"

    def check(same: bool) -> str:
        return "✓ same" if same else "✗ different"

    return [
        f"**Shared diagnoses:** {listed(o.shared_diagnoses)}",
        f"**Shared current medication:** {listed(o.shared_medications)}",
        f"**Household type:** {check(o.same_household_type)}",
        f"**Routine stability:** {check(o.same_routine_stability)}",
        f"**Shared intervention areas:** {listed(o.shared_intervention_domains)}",
    ]


result: MatchingResult | None = st.session_state.get("matching_result")
if result:
    st.subheader(f"Learners similar to {result.learner_id}")
    show_warnings(result.warnings)
    if target := result.sources.get("P1"):
        with st.expander(f"Profile of {result.learner_id}"):
            st.text(target.text)

    explanations = {x.learner_id: x for x in result.narrative.matches} if result.narrative else {}
    for rank, match in enumerate(result.matches, start=1):
        with st.container(key=f"result-match-{rank}"):
            st.markdown(f"### {rank}. {match.learner_id} :small[match score {match.score:.4f}]")
            st.markdown("**What they share** (computed)")
            st.markdown("  \n".join(overlap_lines(match.overlap)))
            st.markdown("**Their interventions** (before vs during, descriptive)")
            if match.effects:
                show_effects(match.effects)
            else:
                st.caption("No interventions recorded.")
            if explanation := explanations.get(match.learner_id):
                st.markdown("**Why similar** (AI, cited)")
                render_items(explanation.why_similar, result.sources)
                st.markdown("**What worked** (AI, cited)")
                render_items(explanation.what_worked, result.sources)
            evidence = [
                s
                for s in result.sources.values()
                if s.kind == "evidence" and s.learner_id == match.learner_id
            ]
            if evidence:
                with st.expander(f"Best-matching records ({len(evidence)})"):
                    for source in evidence:
                        render_source(source)
    sources_expander(result.sources)

footer()
