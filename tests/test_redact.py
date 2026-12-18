import pytest

from vergent.ingestion.redact import Redactor


@pytest.fixture
def redactor() -> Redactor:
    return Redactor({"Jabulani Dawson": "L-001", "Sipho Ndlovu": "L-002"}, ["Vusumuzi Dawson"])


def test_full_and_first_names(redactor: Redactor) -> None:
    result = redactor.redact("Jabulani Dawson arrived. Later, jabulani and Sipho played.")
    assert result.text == "L-001 arrived. Later, L-001 and L-002 played."
    assert result.counts == {"learner_name": 3}


def test_guardian_and_bare_surname(redactor: Redactor) -> None:
    text = "Spoke with Vusumuzi Dawson. Mr Dawson agreed; Vusumuzi will call back."
    assert redactor.redact(text).text == (
        "Spoke with [GUARDIAN]. Mr [NAME] agreed; [GUARDIAN] will call back."
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Call 082 555 0142 today", "Call [PHONE] today"),
        ("Call +27 82 555 0142.", "Call [PHONE]."),
        ("Call 0825550142", "Call [PHONE]"),
        ("Mail vusumuzi.dawson@example.com now", "Mail [EMAIL] now"),
        ("ID number 1802196912080.", "ID number [ID_NUMBER]."),
        ("Lives at 189 Jacaranda Crescent with", "Lives at [ADDRESS] with"),
    ],
)
def test_patterns(redactor: Redactor, text: str, expected: str) -> None:
    assert redactor.redact(text).text == expected


@pytest.mark.parametrize(
    "text",
    [
        "Seen on 2026-03-14 and 14 March 2026.",
        "Takes methylphenidate 10 mg twice daily and melatonin 3 mg at night.",
        "Self-regulation: 72/100 (baseline 41); clear improvement.",
        "Completed 3 of 4 activities over 10 minutes.",
        "Dawsonville is not a name.",
    ],
)
def test_no_false_positives(redactor: Redactor, text: str) -> None:
    result = redactor.redact(text)
    assert result.text == text
    assert result.counts == {}


def test_find_leaks(redactor: Redactor) -> None:
    assert redactor.find_leaks("L-001 was calm. [PHONE]") == []
    assert redactor.find_leaks("Jabulani called 082 555 0142") == ["Jabulani", "082 555 0142"]
