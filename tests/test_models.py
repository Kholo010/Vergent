from datetime import date

import pytest
from pydantic import ValidationError

from vergent.models import (
    HomeEnvironment,
    Learner,
    Medication,
    PineconeMetadata,
    ProgressMeasure,
    Record,
    SeedData,
)

LEARNER = {
    "learner_id": "L-001",
    "birth_year": 2015,
    "diagnoses": ["ASD"],
    "support_level": "moderate",
    "communication_profile": "short phrases",
}
META = {
    "learner_id": "L-001",
    "record_type": "session_note",
    "record_date": date(2026, 3, 14),
    "household_type": "two_parent",
}


def test_valid_learner() -> None:
    assert Learner.model_validate(LEARNER).diagnoses == ["ASD"]


@pytest.mark.parametrize(
    "override",
    [
        {"learner_id": "Thandi"},
        {"learner_id": "L-1"},
        {"diagnoses": []},
        {"diagnoses": ["flu"]},
        {"birth_year": 1990},
        {"nickname": "extra field"},
    ],
)
def test_invalid_learner(override: dict) -> None:
    with pytest.raises(ValidationError):
        Learner.model_validate(LEARNER | override)


def test_models_are_frozen() -> None:
    learner = Learner.model_validate(LEARNER)
    with pytest.raises(ValidationError):
        learner.birth_year = 2016  # ty: ignore[invalid-assignment]


def test_medication_end_before_start() -> None:
    with pytest.raises(ValidationError, match="before start_date"):
        Medication(
            learner_id="L-001",
            medication_name="melatonin",
            dosage="3 mg",
            start_date=date(2026, 5, 1),
            end_date=date(2026, 4, 1),
        )


def test_score_out_of_range() -> None:
    with pytest.raises(ValidationError):
        ProgressMeasure.model_validate(
            {
                "learner_id": "L-001",
                "domain": "social",
                "measure": "x",
                "score": 101,
                "measured_at": date(2026, 1, 1),
            }
        )


def test_empty_record_body() -> None:
    with pytest.raises(ValidationError):
        Record.model_validate(
            {
                "record_id": 1,
                "learner_id": "L-001",
                "record_type": "report",
                "record_date": date(2026, 1, 1),
                "title": "t",
                "body": "   ",
            }
        )


def test_pinecone_metadata_whitelist() -> None:
    with pytest.raises(ValidationError):
        PineconeMetadata.model_validate(META | {"text": "note text must never reach Pinecone"})


def test_pinecone_metadata_serialisation() -> None:
    payload = PineconeMetadata.model_validate(META).to_pinecone()
    assert payload == {
        "learner_id": "L-001",
        "record_type": "session_note",
        "record_date": 20260314,
        "household_type": "two_parent",
    }  # empty diagnoses/medications omitted, date as int


def test_seed_rejects_unknown_learner_reference() -> None:
    learner = Learner.model_validate(LEARNER)
    home = HomeEnvironment(
        learner_id="L-001",
        household_type="two_parent",
        home_languages=["English"],
        siblings=1,
        routine_stability="high",
        notes="n",
    )
    orphan = Medication(
        learner_id="L-999", medication_name="m", dosage="d", start_date=date(2026, 1, 1)
    )
    with pytest.raises(ValidationError, match="unknown learner_ids"):
        SeedData(
            learners=[learner],
            medications=[orphan],
            home_environments=[home],
            records=[],
            interventions=[],
            progress_measures=[],
        )
