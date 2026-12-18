"""Rule-based PII redaction, applied before anything is stored, embedded or sent to an API.

Limitations: dictionary + regex redaction only catches known names and well-formed patterns.
It is adequate for the synthetic dataset; real clinical data would need a stronger approach.
"""

import re
from collections import Counter
from collections.abc import Iterable, Mapping

from vergent.models import RawSeed, RedactionResult, SeedData

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
ID_NUMBER_RE = re.compile(r"(?<!\d)\d{13}(?!\d)")
# International (+27 82 555 0142) and South African local (082 555 0142) mobile formats.
PHONE_RE = re.compile(r"(?<![\w+])(?:\+\d{1,3}[\s-]?\d{2,3}|0\d{2})[\s-]?\d{3}[\s-]?\d{4}(?!\d)")
ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}"
    r"(?:Street|Road|Avenue|Drive|Lane|Crescent|Close|Way|Boulevard)\b"
)

PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("email", EMAIL_RE, "[EMAIL]"),
    ("id_number", ID_NUMBER_RE, "[ID_NUMBER]"),
    ("phone", PHONE_RE, "[PHONE]"),
    ("address", ADDRESS_RE, "[ADDRESS]"),
]


def _word_pattern(words: Iterable[str]) -> re.Pattern[str] | None:
    """Whole-word, case-insensitive alternation; longest first so full names win."""
    unique = sorted(set(words), key=len, reverse=True)
    if not unique:
        return None
    return re.compile(
        r"(?<![\w-])(?:" + "|".join(re.escape(w) for w in unique) + r")(?![\w-])", re.IGNORECASE
    )


class Redactor:
    """Replaces known people and common PII patterns.

    - learner full or first name -> pseudonymous id (e.g. ``L-007``)
    - guardian full or first name -> ``[GUARDIAN]``
    - any remaining known surname -> ``[NAME]``
    - emails, SA ID numbers, phone numbers, street addresses -> ``[EMAIL]`` etc.
    """

    def __init__(self, learners: Mapping[str, str], guardians: Iterable[str]) -> None:
        guardians = list(guardians)
        self._replacement: dict[str, str] = {}
        self._kind: dict[str, str] = {}
        surnames: set[str] = set()

        def register(full: str, replacement: str, kind: str) -> None:
            first, _, last = full.partition(" ")
            for key in (full, first):
                self._replacement[key.lower()] = replacement
                self._kind[key.lower()] = kind
            if last:
                surnames.add(last)

        for full, learner_id in learners.items():
            register(full, learner_id, "learner_name")
        for full in guardians:
            register(full, "[GUARDIAN]", "guardian_name")
        for last in surnames:
            self._replacement.setdefault(last.lower(), "[NAME]")
            self._kind.setdefault(last.lower(), "surname")

        self._names_re = _word_pattern(self._replacement)

    def redact(self, text: str) -> RedactionResult:
        counts: Counter[str] = Counter()

        # Patterns first: emails contain name fragments that should vanish with the email.
        for kind, pattern, token in PATTERNS:
            text, n = pattern.subn(token, text)
            if n:
                counts[kind] += n

        if self._names_re is not None:

            def _sub(match: re.Match[str]) -> str:
                key = match.group(0).lower()
                counts[self._kind[key]] += 1
                return self._replacement[key]

            text = self._names_re.sub(_sub, text)

        return RedactionResult(text=text, counts=dict(counts))

    def find_leaks(self, text: str) -> list[str]:
        """Return any known name or PII pattern still present in ``text``."""
        leaks: list[str] = []
        if self._names_re is not None:
            leaks += self._names_re.findall(text)
        for _, pattern, _ in PATTERNS:
            leaks += pattern.findall(text)
        return leaks


def redact_seed(raw: RawSeed) -> tuple[SeedData, Counter[str]]:
    """Redact every free-text field and drop identity fields. Returns data + redaction totals."""
    redactor = Redactor(raw.identity_map, raw.guardian_names)
    totals: Counter[str] = Counter()

    def clean(text: str) -> str:
        result = redactor.redact(text)
        totals.update(result.counts)
        return result.text

    records = [
        r.model_copy(update={"body": clean(r.body), "title": clean(r.title)}) for r in raw.records
    ]
    homes = [h.model_copy(update={"notes": clean(h.notes)}) for h in raw.home_environments]

    # Re-validate through SeedData (model_copy skips validation) and drop identity fields.
    data = SeedData.model_validate(
        {
            "learners": raw.learners,
            "medications": raw.medications,
            "home_environments": [h.model_dump() for h in homes],
            "records": [r.model_dump() for r in records],
            "interventions": raw.interventions,
            "progress_measures": raw.progress_measures,
        }
    )
    return data, totals
