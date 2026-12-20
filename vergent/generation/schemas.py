"""Structured LLM output schemas. Every claim is a ``CitedItem`` so it can be checked.

Fields marked ``SkipJsonSchema`` are hidden from the schema sent to the model: they are set
by citation validation, never by the LLM.
"""

from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema


class _Output(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class CitedItem(_Output):
    text: str = Field(description="One concise claim or recommendation, without citation markers.")
    citations: list[str] = Field(
        description="Labels of the context blocks that support this item, e.g. ['S1', 'P1']."
    )
    supported: SkipJsonSchema[bool] = True
    dropped_citations: SkipJsonSchema[list[str]] = Field(default_factory=list)


INSUFFICIENT = Field(
    default=False,
    description="True if the context does not contain enough evidence to answer well.",
)


class SessionPlan(_Output):
    goals: list[CitedItem] = Field(description="2-4 measurable goals for the next session.")
    activities: list[CitedItem] = Field(description="Activities that work towards the goals.")
    accommodations: list[CitedItem] = Field(
        description="Supports and adjustments suited to this learner."
    )
    rationale: CitedItem = Field(description="Why this plan suits the learner, in 1-3 sentences.")
    insufficient_evidence: bool = INSUFFICIENT


class MatchExplanation(_Output):
    learner_id: str = Field(description="The matched learner's id, e.g. 'L-019'.")
    why_similar: list[CitedItem] = Field(description="1-3 reasons this learner is similar.")
    what_worked: list[CitedItem] = Field(
        description="Interventions or strategies that helped this learner, if any."
    )


class MatchingNarrative(_Output):
    """Assembled from one ``MatchExplanation`` call per matched learner."""

    matches: list[MatchExplanation]


class ProgressNarrative(_Output):
    overview: list[CitedItem] = Field(description="2-4 statements on overall development.")
    intervention_findings: list[CitedItem] = Field(
        description="How each intervention appears to be working, citing the statistics."
    )
    discussion_points: list[CitedItem] = Field(
        description="Questions or observations for the therapist to consider. Not prescriptions."
    )
    insufficient_evidence: bool = INSUFFICIENT
