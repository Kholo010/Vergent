"""Shared Streamlit rendering. Pages hold inputs and layout only; logic lives in `vergent`."""

import re
from base64 import b64encode
from collections.abc import Callable, Sequence
from html import escape
from itertools import batched
from pathlib import Path
from typing import Any, cast

import altair as alt
import pandas as pd
import psycopg
import streamlit as st

from vergent.data.catalog import Domain
from vergent.db import repositories as repo
from vergent.db.repositories import LearnerNotFoundError
from vergent.generation.context import Source
from vergent.generation.schemas import CitedItem
from vergent.models import ProgressMeasure
from vergent.retrieval.hybrid import RetrievalError
from vergent.services.progress import InterventionEffect

DISCLAIMER = (
    "Decision support only. Vergent does not diagnose or prescribe, and AI-generated text "
    "can be wrong: check the cited sources before acting. All learners are synthetic."
)

# Chart colours: categorical slots 1-5 of the validated reference palette, assigned to
# domains in a fixed order so a domain keeps its colour whatever is filtered.
DOMAIN_COLORS: dict[str, str] = {
    Domain.COMMUNICATION: "#257de0",
    Domain.SOCIAL: "#f47230",
    Domain.MOTOR: "#00b894",
    Domain.REGULATION: "#f2a600",
    Domain.ACADEMIC: "#ee7fac",
}
INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

VERDICT_LABELS = {
    "improved": "▲ improved",
    "no clear change": "■ no clear change",
    "declined": "▼ declined",
    "insufficient data": "? insufficient data",
}


def page_setup(title: str, icon: str) -> None:
    st.set_page_config(page_title=f"{title} · Vergent", page_icon=icon, layout="wide")
    st.html(Path(__file__).with_name("style.css"))


BRAIN = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"
     fill="none" stroke="currentColor" stroke-width="3.2"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M32 14C32 4 18 3 17 14Q6 14 9 26C0 32 5 45 13 45
             C12 54 22 55 23 53C25 61 32 58 32 51Z
             M32 14C32 4 46 3 47 14Q58 14 55 26C64 32 59 45 51 45
             C52 54 42 55 41 53C39 61 32 58 32 51Z"/>
    <path d="M17 14Q16 21 21 22M9 26Q16 25 17 32M13 45Q13 38 21 39
             M23 53Q20 47 26 45M32 34Q23 34 25 27M47 14Q48 21 43 22
             M55 26Q48 25 47 32M51 45Q51 38 43 39M41 53Q44 47 38 45M32 34Q41 34 39 27"/>
</svg>
"""


def brain_icon(colour: str) -> str:
    svg = BRAIN.replace("currentColor", colour)
    encoded = b64encode(svg.encode()).decode()
    return f'<img alt="" width="100%" src="data:image/svg+xml;base64,{encoded}">'


def workspace_banner(title: str, eyebrow: str, description: str) -> None:
    st.html(f"""
        <div class="workspace-title">Your workspace<span aria-label="Therapist">T</span></div>
        <section class="welcome">
            <span>{escape(eyebrow)}</span>
            <h1>{escape(title)}</h1>
            <p>{escape(description)}</p>
            <div class="hero-brain">{brain_icon("#FFFFFF")}</div>
        </section>
    """)


def section_heading(icon: str, title: str, hint: str) -> None:
    with st.container(
        key=f"section-{icon}", horizontal=True, wrap=False, vertical_alignment="center"
    ):
        st.markdown(f":material/{icon}:")
        st.html(f"<h2>{escape(title)}</h2><p>{escape(hint)}</p>")


def suggestions(learner: str, on_select: Callable[[str], None]) -> None:
    cards = [
        (
            "matching",
            "group",
            "Learner matching",
            f"Find learners similar to {learner}.",
            "Explore matches",
        ),
        (
            "planning",
            "calendar_today",
            "Session planning",
            f"Plan a 30-minute therapy session for {learner}.",
            "Plan a session",
        ),
        (
            "progress",
            "trending_up",
            "Progress analysis",
            f"Summarise {learner}’s progress.",
            "Analyse progress",
        ),
        (
            "combined",
            "auto_awesome",
            "Combined insights",
            "Analyse progress and plan the next session.",
            "Explore insights",
        ),
    ]
    with st.container(key="suggestions"):
        st.html("<h2>Try asking</h2>")
        for row in batched(cards, 2):
            for col, card in zip(st.columns(2, gap="medium"), row, strict=True):
                key, icon, title, prompt, action = card
                col.button(
                    f"**{title}**  \n{prompt}  \n**{action} →**",
                    icon=f":material/{icon}:",
                    key=key,
                    wrap=True,
                    width="stretch",
                    on_click=on_select,
                    args=(prompt,),
                )


def footer() -> None:
    with st.container(key="review"):
        st.markdown(f":material/info: &nbsp; {DISCLAIMER}")


# --- Learner selection -----------------------------------------------------------------------


@st.cache_data(ttl=300, show_spinner=False)
def learner_labels() -> dict[str, str]:
    """``{learner_id: "L-007 · ASD, ADHD, dyslexia"}`` for selectors."""
    profiles = repo.get_profiles(repo.list_learner_ids())
    return {lid: f"{lid} · {', '.join(p.learner.diagnoses)}" for lid, p in sorted(profiles.items())}


def learner_select(key: str, label: str = "Learner") -> str | None:
    labels = learner_labels()
    if not labels:
        st.warning("No learners found. Run `scripts/seed.py` to load the synthetic data.")
        return None
    return st.selectbox(label, list(labels), format_func=labels.__getitem__, key=key)


# --- Running services ------------------------------------------------------------------------


def run_service(state_key: str, spinner: str, fn: Callable[[], Any]) -> None:
    """Run a service call and keep its result in session state across reruns."""
    try:
        with st.spinner(spinner):
            st.session_state[state_key] = fn()
    except psycopg.OperationalError:
        st.error("Can't reach PostgreSQL. Start it with `docker compose up -d --wait`.")
    except (LearnerNotFoundError, RetrievalError, ValueError) as exc:
        st.error(str(exc))


def show_warnings(warnings: Sequence[str]) -> None:
    for warning in warnings:
        st.warning(warning, icon="⚠️")


# --- Citations -------------------------------------------------------------------------------


def render_source(source: Source) -> None:
    if source.kind == "evidence":
        ranks = (
            f"semantic rank {source.semantic_rank or '–'} · "
            f"keyword rank {source.keyword_rank or '–'}"
        )
        st.markdown(
            f"**{source.label}** · {source.record_type} · {source.record_date} · "
            f"{source.learner_id}  \n:small[{ranks}]"
        )
    else:
        st.markdown(f"**{source.label}** · {source.title}")
    st.text(source.text)
    if source.chunk_id:
        st.caption(source.chunk_id)


def citation_links(labels: Sequence[str], sources: dict[str, Source]) -> None:
    """Each label opens the exact source supplied with this result, without a rerun."""
    with st.container(horizontal=True, gap="xsmall", vertical_alignment="center"):
        for label in dict.fromkeys(labels):
            if source := sources.get(label):
                with st.popover(label, icon=":material/description:"):
                    render_source(source)


# Turn.finish appends a bracketed label group to each validated claim.
_CITATIONS = re.compile(r" \[([PMS]\d+(?:, [PMS]\d+)*)\](?:\n\n|$)")


def render_answer(answer: str, citations: Sequence[Source]) -> None:
    """Keep chat text literal and resolve labels within this response only."""
    sources = {source.label: source for source in citations}
    start = 0
    for match in _CITATIONS.finditer(answer):
        st.text(answer[start : match.start()])
        labels = match[1].split(", ")
        if all(label in sources for label in labels):
            citation_links(labels, sources)
        else:
            st.caption("Source unavailable")
        start = match.end()
    if start < len(answer):
        st.text(answer[start:])


def render_items(items: Sequence[CitedItem], sources: dict[str, Source]) -> None:
    """Show source controls directly beneath each supported claim."""
    if not items:
        st.caption("None.")
        return
    for item in items:
        if item.supported and item.citations and all(c in sources for c in item.citations):
            st.markdown(f"- {item.text}")
            citation_links(item.citations, sources)
        else:
            st.markdown(f"- {item.text} :orange-badge[⚠ unsupported: no valid citation]")


def sources_expander(sources: dict[str, Source], title: str = "All context sources") -> None:
    with st.expander(f"{title} ({len(sources)})"):
        st.caption(
            "Everything the AI was given. P = learner profile, M = computed statistic, "
            "S = record retrieved by hybrid search."
        )
        for source in sources.values():
            render_source(source)


# --- Tables & charts -------------------------------------------------------------------------


def show_effects(effects: Sequence[InterventionEffect]) -> None:
    """Compact before/during table; the verdict column always stays in view."""
    frame = pd.DataFrame(
        [
            {
                "Intervention": e.name,
                "Domain": str(e.domain),
                "Period": f"{e.start_date} → {e.end_date or 'ongoing'}",
                "Before": e.baseline_mean,
                "During": e.during_mean,
                "Change": e.delta,
                "Verdict": VERDICT_LABELS[e.verdict],
            }
            for e in effects
        ]
    )
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            "Before": st.column_config.NumberColumn(format="%.1f", help="Mean score before"),
            "During": st.column_config.NumberColumn(format="%.1f", help="Mean score during"),
            "Change": st.column_config.NumberColumn(format="%+.1f"),
        },
    )


def progress_chart(
    measures: Sequence[ProgressMeasure], effects: Sequence[InterventionEffect]
) -> alt.LayerChart:
    df = pd.DataFrame(
        [
            {
                "date": m.measured_at,
                "domain": str(m.domain),
                "measure": m.measure,
                "score": m.score,
            }
            for m in measures
        ]
    )
    domains = [d for d in DOMAIN_COLORS if d in set(df["domain"])]
    color = alt.Color(
        "domain:N",
        scale=alt.Scale(domain=domains, range=[DOMAIN_COLORS[d] for d in domains]),
        legend=alt.Legend(orient="top", title=None, labelColor=INK_2) if len(domains) > 1 else None,
    )
    x = alt.X(
        "date:T",
        title=None,
        axis=alt.Axis(format="%b", grid=False, domainColor=AXIS, tickColor=AXIS, labelColor=INK_2),
    )
    y = alt.Y(
        "score:Q",
        title="Score (0–100)",
        scale=alt.Scale(domain=[0, 100]),
        axis=alt.Axis(gridColor=GRID, domainColor=AXIS, labelColor=INK_2, titleColor=INK_2),
    )
    tooltip = [
        alt.Tooltip("domain:N", title="Domain"),
        alt.Tooltip("measure:N", title="Measure"),
        alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
        alt.Tooltip("score:Q", title="Score", format=".1f"),
    ]
    base = alt.Chart(df).encode(x=x, y=y, color=color)
    lines = base.mark_line(strokeWidth=2)
    points = base.mark_point(filled=True, size=70, opacity=1, stroke=SURFACE, strokeWidth=2)
    hit_targets = base.encode(tooltip=tooltip).mark_point(size=500, opacity=0)  # > the mark
    last = df.sort_values("date").groupby("domain").tail(1)
    end_labels = (
        alt.Chart(last)
        .encode(x="date:T", y="score:Q", text="domain:N")
        .mark_text(align="left", dx=10, color=INK, fontSize=12)
    )
    layers: list[Any] = [lines, points, hit_targets, end_labels]
    if effects:
        # Earliest intervention labelled at the top; each rule stops at its own label, so a
        # later rule never crosses an earlier label. One shared 0-100 y-axis throughout.
        starts = (
            pd.DataFrame([{"date": e.start_date, "label": f"{e.name} starts"} for e in effects])
            .sort_values("date")
            .reset_index(drop=True)
        )
        starts["y"] = [99 - 7 * i for i in range(len(starts))]
        starts["zero"] = 0
        rules = (
            alt.Chart(starts)
            .encode(
                x="date:T",
                y="zero:Q",
                y2="y:Q",
                tooltip=[alt.Tooltip("label:N", title="Intervention")],
            )
            .mark_rule(strokeDash=[4, 4], color=INK_2, strokeWidth=1)
        )
        labels = (
            alt.Chart(starts)
            .encode(x="date:T", y="y:Q", text="label:N")
            .mark_text(align="left", dx=4, baseline="top", color=INK_2, fontSize=11)
        )
        layers += [rules, labels]
    chart = alt.layer(*layers).properties(height=340, padding={"right": 110, "top": 8})
    # Altair's config decorators are untyped for checkers; the result is still a LayerChart.
    return cast(alt.LayerChart, chart.configure_view(stroke=None))
