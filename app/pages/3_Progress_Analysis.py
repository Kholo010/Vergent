"""Progress analysis: trends, intervention effectiveness and a cited narrative."""

from datetime import date
from functools import partial

import pandas as pd
import streamlit as st

from components import (
    footer,
    learner_select,
    progress_chart,
    render_items,
    run_service,
    section_heading,
    show_effects,
    show_warnings,
    sources_expander,
    workspace_banner,
)
from vergent.data.catalog import Domain
from vergent.services.progress import ProgressResult, analyse_progress

workspace_banner(
    "Progress analysis",
    "Development over time",
    "Track changes in measured scores and compare progress before and during interventions.",
)
section_heading(
    "trending_up", "Review progress", "Choose the learner, domain and period to explore."
)

with st.form("progress"):
    learner_id = learner_select("progress_learner")
    cols = st.columns(2)
    domain = cols[0].selectbox(
        "Domain", [None, *Domain], format_func=lambda d: "All domains" if d is None else str(d)
    )
    period = cols[1].date_input(
        "Period", value=(date(2026, 1, 1), date.today()), max_value=date.today()
    )
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        explain = st.toggle("AI narrative", value=True)
        submitted = st.form_submit_button(
            "Analyse progress", type="primary", icon=":material/trending_up:"
        )

if submitted and learner_id:
    # The widget returns one date while a range is being picked, or a (start, end) tuple.
    picked = [d for d in (period if isinstance(period, tuple) else (period,)) if d is not None]
    run_service(
        "progress_result",
        "Computing statistics and retrieving records…",
        partial(
            analyse_progress,
            learner_id,
            domain=domain,
            date_from=picked[0] if picked else None,
            date_to=picked[-1] if picked else None,
            explain=explain,
        ),
    )

result: ProgressResult | None = st.session_state.get("progress_result")
if result:
    st.subheader(f"Progress of {result.learner_id}")
    show_warnings(result.warnings)
    if result.measures:
        with st.container(key="result-chart"):
            st.altair_chart(progress_chart(result.measures, result.effects), width="stretch")

        with st.container(key="result-trends"):
            st.markdown("#### Trends")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Measure": t.measure,
                            "Domain": t.domain,
                            "First": t.first_score,
                            "Latest": t.last_score,
                            "Change": t.change,
                            "Trend (points/month)": t.slope_per_month,
                            "Measurements": t.n,
                            "From": t.first_date,
                            "To": t.last_date,
                        }
                        for t in result.trends
                    ]
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "First": st.column_config.NumberColumn(format="%.1f"),
                    "Latest": st.column_config.NumberColumn(format="%.1f"),
                    "Change": st.column_config.NumberColumn(format="%+.1f"),
                    "Trend (points/month)": st.column_config.NumberColumn(format="%+.1f"),
                },
            )
        with st.container(key="result-effects"):
            st.markdown("#### Interventions: before vs during")
            if result.effects:
                show_effects(result.effects)
                st.caption(
                    "Verdicts use a ±5 point threshold and need at least 1 measurement before and "
                    "2 during. Descriptive only: other factors may explain a change."
                )
            else:
                st.caption("No interventions in this domain.")
        with st.expander("All measurements (table view of the chart)"):
            st.dataframe(pd.DataFrame([m.model_dump() for m in result.measures]), hide_index=True)

    if result.narrative:
        n = result.narrative
        if n.insufficient_evidence:
            st.warning("The AI reported limited evidence for this period.", icon="⚠️")
        with st.container(key="result-narrative"):
            for heading, items in [
                ("Overview", n.overview),
                ("Intervention findings", n.intervention_findings),
                ("For discussion", n.discussion_points),
            ]:
                st.markdown(f"#### {heading} (AI, cited)")
                render_items(items, result.sources)
    sources_expander(result.sources)

footer()
