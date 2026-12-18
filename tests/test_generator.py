from vergent.data.catalog import MEDICATIONS
from vergent.data.generator import generate
from vergent.ingestion.redact import Redactor, redact_seed
from vergent.models import SeedData


def test_deterministic() -> None:
    assert generate(seed=7).model_dump() == generate(seed=7).model_dump()
    assert generate(seed=7).model_dump() != generate(seed=8).model_dump()


def test_shape() -> None:
    raw = generate()
    assert len(raw.learners) == 30
    assert len(raw.home_environments) == 30
    assert {r.record_type for r in raw.records} == {"report", "session_note", "assessment"}
    assert all(any(r.learner_id == lid for r in raw.records) for lid in raw.identity_map.values())


def test_medications_match_diagnoses() -> None:
    raw = generate()
    diagnoses = {learner.learner_id: learner.diagnoses for learner in raw.learners}
    for med in raw.medications:
        allowed = {name for dx in diagnoses[med.learner_id] for name, _ in MEDICATIONS.get(dx, [])}
        assert med.medication_name in allowed


def test_raw_text_contains_pii_and_redaction_removes_it() -> None:
    raw = generate()
    checker = Redactor(raw.identity_map, raw.guardian_names)
    raw_text = " ".join(r.body for r in raw.records)
    assert checker.find_leaks(raw_text)  # the generator really does inject PII

    data, totals = redact_seed(raw)
    assert type(data) is SeedData  # identity fields dropped
    assert {"learner_name", "guardian_name", "phone", "email", "address", "id_number"} <= set(
        totals
    )
    for text in [*(r.body for r in data.records), *(h.notes for h in data.home_environments)]:
        assert checker.find_leaks(text) == []


def test_intake_lists_only_medications_active_on_intake_date() -> None:
    raw = generate()
    for report in (r for r in raw.records if r.record_type == "report"):
        meds = [m for m in raw.medications if m.learner_id == report.learner_id]
        for med in meds:
            mentioned = med.medication_name in report.body
            assert mentioned == med.active_on(report.record_date), (report.learner_id, med)
