"""Deterministic synthetic dataset generator.

All learners and people are fictional. Raw text deliberately contains fake PII (names, phone
numbers, emails, addresses, ID numbers) so that redaction can be demonstrated and tested.
"""

import random
import re
from datetime import date, timedelta
from itertools import chain

from faker import Faker

from vergent.data.catalog import (
    COMMUNICATION_PROFILES,
    DIAGNOSIS_DOMAINS,
    HOME_LANGUAGES,
    INTERVENTIONS,
    MEASURES,
    MEDICATIONS,
    Diagnosis,
    Domain,
    HouseholdType,
    RecordType,
    RoutineStability,
    SupportLevel,
)
from vergent.models import (
    HomeEnvironment,
    Intervention,
    Learner,
    Medication,
    ProgressMeasure,
    RawSeed,
    Record,
)

MONTHS = 12

# --- Templates -------------------------------------------------------------------------------
# Learners are referred to with they/them throughout.

ARRIVALS = ["on time", "a few minutes late", "with their guardian", "straight from class"]
MOODS = ["calm", "tired", "energetic", "anxious", "cheerful", "withdrawn"]
SETTLING = ["quickly", "after a movement break", "with visual support", "slowly"]

OPENINGS = [
    "{full} arrived {arrival} and settled {settle}.",
    "Session with {full} today. {first} was {mood} on arrival.",
    "{first} attended the session {arrival}; presentation was {mood}.",
]

OBSERVATIONS: dict[Domain, dict[str, list[str]]] = {
    Domain.COMMUNICATION: {
        "low": [
            "{first} relied mostly on gestures and needed frequent prompting to request items.",
            "Expressive language was limited today; {first} used single words with support.",
        ],
        "mid": [
            "{first} made several spontaneous requests using short phrases, with some prompting.",
            "{first} answered simple questions and occasionally combined words into phrases.",
        ],
        "high": [
            "{first} initiated conversation independently and explained their ideas in sentences.",
            "{first} took part in a back-and-forth exchange of several turns without prompting.",
        ],
    },
    Domain.SOCIAL: {
        "low": [
            "{first} preferred solitary play and did not respond to peer invitations.",
            "Joint attention was brief; {first} needed adult support to stay with the group.",
        ],
        "mid": [
            "{first} joined a small group game for part of the session with adult support.",
            "{first} responded to peers when approached but rarely initiated contact.",
        ],
        "high": [
            "{first} invited a peer to play and shared materials without being asked.",
            "{first} took turns smoothly and showed interest in what peers were doing.",
        ],
    },
    Domain.MOTOR: {
        "low": [
            "Pencil grip was immature and {first} tired quickly during writing tasks.",
            "{first} found cutting and threading tasks difficult and needed hand-over-hand help.",
        ],
        "mid": [
            "{first} formed most letters legibly but spacing and sizing were inconsistent.",
            "Fine motor control is improving; {first} completed threading with light support.",
        ],
        "high": [
            "{first} wrote a short paragraph with consistent letter sizing and spacing.",
            "{first} completed cutting, threading and drawing tasks independently.",
        ],
    },
    Domain.REGULATION: {
        "low": [
            "{first} had difficulty regulating and needed several breaks to return to calm.",
            "Frustration escalated quickly today and co-regulation was needed.",
        ],
        "mid": [
            "{first} recognised rising frustration and accepted a suggested calming strategy.",
            "{first} needed one break but returned to the task within a few minutes.",
        ],
        "high": [
            "{first} chose a calming strategy independently when they began to feel overwhelmed.",
            "{first} stayed regulated throughout the session, including during transitions.",
        ],
    },
    Domain.ACADEMIC: {
        "low": [
            "{first} found decoding unfamiliar words hard and guessed from the first letter.",
            "Number facts were not yet secure; {first} relied on counting on fingers.",
        ],
        "mid": [
            "{first} decoded most single-syllable words and attempted longer words with support.",
            "{first} solved simple addition problems using concrete materials.",
        ],
        "high": [
            "{first} read a short passage fluently and answered comprehension questions.",
            "{first} solved two-step word problems and explained their reasoning.",
        ],
    },
}

TRIGGERS = [
    "Loud noise from the corridor led to a brief period of distress.",
    "A change to the usual timetable was difficult for {first}.",
    "Transitions between activities triggered some resistance.",
    "{first} became frustrated when a task felt too hard.",
    "Waiting for a turn was challenging.",
]

STRATEGIES = [
    "Visual timers helped {first} anticipate transitions.",
    "Movement breaks every ten minutes supported attention.",
    "Modelling and expansion were used to build longer responses.",
    "Task demands were broken into smaller steps.",
    "Choice boards gave {first} a sense of control.",
]

MED_EFFECTS = [
    "no side effects noted",
    "appetite slightly reduced at lunch",
    "sleep has improved",
    "afternoon focus remains variable",
]

PLANS = [
    "Next session: continue current goals.",
    "Next session: introduce a new visual support.",
    "Plan to review goals with the family next month.",
    "Next session: increase independence in the target activity.",
]

STREET_NAMES = ["Jacaranda", "Protea", "Acacia", "Marula", "Baobab", "Aloe", "Fynbos"]
STREET_TYPES = ["Street", "Road", "Avenue", "Drive", "Lane", "Crescent"]
EMAIL_DOMAINS = ["example.com", "example.org", "mail.example.net"]
MOBILE_PREFIXES = ["060", "061", "071", "072", "073", "076", "078", "079", "082", "083", "084"]

_TEMPLATE_TEXT = " ".join(
    chain(
        ARRIVALS,
        MOODS,
        SETTLING,
        OPENINGS,
        TRIGGERS,
        STRATEGIES,
        MED_EFFECTS,
        PLANS,
        COMMUNICATION_PROFILES,
        HOME_LANGUAGES,
        STREET_NAMES,
        STREET_TYPES,
        (s for d in OBSERVATIONS.values() for lvl in d.values() for s in lvl),
        (i for lst in INTERVENTIONS.values() for i in lst),
        MEASURES.values(),
        (m for opts in MEDICATIONS.values() for m, _ in opts),
        # fixed phrases used in the f-strings below
        [
            "intake report quarterly assessment session note baseline observation guardian reports "
            "household sibling siblings routines mornings evenings contact primary medication "
            "current improvement decline change clear some little referred born lives with at in "
            "the a of and on for about home plan sent activity call follow up support level "
            "stability is hardest part day results discussed reports that main language number "
            "id priority areas started we continued goals taking no"
        ],
    )
).lower()
TEMPLATE_VOCAB = frozenset(re.findall(r"[a-z]+", _TEMPLATE_TEXT))


# --- Helpers ---------------------------------------------------------------------------------


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    return date(d.year + y, m + 1, min(d.day, 28))


def _level(score: float) -> str:
    return "low" if score < 40 else "mid" if score < 70 else "high"


def _trend(delta: float) -> str:
    if delta > 10:
        return "clear improvement"
    if delta > 3:
        return "some improvement"
    if delta >= -3:
        return "little change"
    return "decline"


class _People:
    """Draws unique, collision-free fictional names."""

    def __init__(self, faker: Faker) -> None:
        self._faker = faker
        self._used_first: set[str] = set()

    def _ok(self, name: str) -> bool:
        tokens = re.findall(r"[a-z]+", name.lower())
        return all(len(t) >= 3 and t not in TEMPLATE_VOCAB for t in tokens)

    def first(self) -> str:
        while True:
            name = self._faker.first_name()
            if self._ok(name) and name.lower() not in self._used_first:
                self._used_first.add(name.lower())
                return name

    def last(self) -> str:
        while True:
            name = self._faker.last_name()
            if self._ok(name):
                return name


# --- Generator -------------------------------------------------------------------------------


def generate(n_learners: int = 30, seed: int = 42, start: date = date(2026, 1, 1)) -> RawSeed:
    """Generate a reproducible synthetic dataset (raw, i.e. containing fake PII)."""
    rng = random.Random(seed)
    faker = Faker(["zu_ZA", "en_GB"])
    faker.seed_instance(seed)
    people = _People(faker)

    learners: list[Learner] = []
    medications: list[Medication] = []
    homes: list[HomeEnvironment] = []
    records: list[Record] = []
    interventions: list[Intervention] = []
    measures: list[ProgressMeasure] = []
    identity_map: dict[str, str] = {}
    guardian_names: list[str] = []

    def add_record(learner_id: str, rtype: RecordType, day: date, title: str, body: str) -> None:
        records.append(
            Record(
                record_id=len(records) + 1,
                learner_id=learner_id,
                record_type=rtype,
                record_date=day,
                title=title,
                body=body,
            )
        )

    for i in range(1, n_learners + 1):
        learner_id = f"L-{i:03d}"

        # Identity (never persisted)
        first, last = people.first(), people.last()
        full = f"{first} {last}"
        guardian = f"{people.first()} {last if rng.random() < 0.7 else people.last()}"
        identity_map[full] = learner_id
        guardian_names.append(guardian)
        phone = f"{rng.choice(MOBILE_PREFIXES)} {rng.randint(100, 999)} {rng.randint(1000, 9999)}"
        if rng.random() < 0.3:
            phone = "+27 " + phone[1:]
        g_first, g_last = guardian.split(" ", 1)
        email = f"{g_first.lower()}.{g_last.lower()}@{rng.choice(EMAIL_DOMAINS)}"
        address = f"{rng.randint(1, 250)} {rng.choice(STREET_NAMES)} {rng.choice(STREET_TYPES)}"
        birth_year = rng.randint(2010, 2020)
        id_number = (
            f"{birth_year % 100:02d}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}"
            f"{rng.randint(0, 9999):04d}{rng.randint(0, 1)}8{rng.randint(0, 9)}"
        )

        # Profile
        primary = rng.choices(list(Diagnosis), weights=[30, 25, 15, 8, 10, 7, 5], k=1)[0]
        others = [d for d in Diagnosis if d != primary]
        diagnoses = [primary, *rng.sample(others, k=rng.choices([0, 1, 2], [45, 40, 15])[0])]
        support = rng.choice(list(SupportLevel))
        learners.append(
            Learner(
                learner_id=learner_id,
                birth_year=birth_year,
                diagnoses=diagnoses,
                support_level=support,
                communication_profile=rng.choice(COMMUNICATION_PROFILES),
            )
        )

        # Medications
        learner_meds: list[Medication] = []
        for dx in diagnoses:
            if dx in MEDICATIONS and rng.random() < 0.55:
                name, dosage = rng.choice(MEDICATIONS[dx])
                med_start = start + timedelta(days=rng.randint(-180, 150))
                med_end = (
                    med_start + timedelta(days=rng.randint(60, 200))
                    if rng.random() < 0.25
                    else None
                )
                learner_meds.append(
                    Medication(
                        learner_id=learner_id,
                        medication_name=name,
                        dosage=dosage,
                        start_date=med_start,
                        end_date=med_end,
                    )
                )
        medications.extend(learner_meds)

        # Home environment
        household = rng.choice(list(HouseholdType))
        stability = rng.choice(list(RoutineStability))
        languages = rng.sample(HOME_LANGUAGES, k=rng.choice([1, 1, 2]))
        siblings = rng.randint(0, 4)
        homes.append(
            HomeEnvironment(
                learner_id=learner_id,
                household_type=household,
                home_languages=languages,
                siblings=siblings,
                routine_stability=stability,
                notes=(
                    f"{guardian} reports that {first} lives at {address} with {siblings} "
                    f"sibling(s). Routine stability at home is {stability}; mornings are the "
                    f"hardest part of the day. Contact: {phone}."
                ),
            )
        )

        # Interventions (one per targeted domain) + monthly progress measures
        candidate_domains = list(
            dict.fromkeys(d for dx in diagnoses for d in DIAGNOSIS_DOMAINS[dx])
        )
        domains = rng.sample(candidate_domains, k=min(len(candidate_domains), rng.randint(1, 3)))
        series: dict[Domain, list[float]] = {}
        domain_intervention: dict[Domain, Intervention] = {}
        for domain in domains:
            iv_start = start + timedelta(days=rng.randint(30, 120))
            iv_end = (
                iv_start + timedelta(days=rng.randint(120, 200)) if rng.random() < 0.2 else None
            )
            iv = Intervention(
                intervention_id=len(interventions) + 1,
                learner_id=learner_id,
                name=rng.choice(INTERVENTIONS[domain]),
                domain=domain,
                start_date=iv_start,
                end_date=iv_end,
            )
            interventions.append(iv)
            domain_intervention[domain] = iv

            responder = rng.random() < 0.65
            gain = rng.uniform(2.5, 4.5) if responder else rng.uniform(-0.3, 0.6)
            baseline = rng.uniform(20, 55)
            series[domain] = []
            for m in range(MONTHS):
                day = _add_months(start, m)
                effective_end = min(day, iv_end) if iv_end else day
                months_active = max(0.0, (effective_end - iv_start).days / 30)
                active = iv_start <= day and (iv_end is None or day <= iv_end)
                score = round(
                    min(100.0, max(0.0, baseline + gain * months_active + rng.gauss(0, 2.5))), 1
                )
                series[domain].append(score)
                measures.append(
                    ProgressMeasure(
                        learner_id=learner_id,
                        intervention_id=iv.intervention_id if active else None,
                        domain=domain,
                        measure=MEASURES[domain],
                        score=score,
                        measured_at=day,
                    )
                )

        # Intake report
        intake_day = start + timedelta(days=rng.randint(0, 10))
        med_text = (
            ", ".join(
                f"{m.medication_name} {m.dosage}" for m in learner_meds if m.active_on(intake_day)
            )
            or "none"
        )
        add_record(
            learner_id,
            RecordType.REPORT,
            intake_day,
            "Intake report",
            (
                f"Intake report for {full} (ID number {id_number}), born {birth_year}. "
                f"Referred with {', '.join(diagnoses)}. Communication: "
                f"{learners[-1].communication_profile}. Support level: {support}. "
                f"{first} lives at {address} in a {household.replace('_', ' ')} household with "
                f"{siblings} sibling(s); home languages: {', '.join(languages)}. "
                f"Routine stability at home is {stability}. "
                f"Primary contact: {guardian} ({phone}, {email}). "
                f"Current medication: {med_text}. Priority areas: "
                f"{', '.join(MEASURES[d] for d in domains)}."
            ),
        )

        # Session notes
        for m in range(MONTHS):
            month_start = _add_months(start, m)
            for _ in range(rng.randint(2, 4)):
                day = month_start.replace(day=rng.randint(1, 28))
                domain = rng.choice(domains)
                iv = domain_intervention[domain]
                score = series[domain][m]
                fmt = {
                    "full": full,
                    "first": first,
                    "arrival": rng.choice(ARRIVALS),
                    "mood": rng.choice(MOODS),
                    "settle": rng.choice(SETTLING),
                }
                parts = [
                    rng.choice(OPENINGS).format(**fmt),
                    rng.choice(OBSERVATIONS[domain][_level(score)]).format(**fmt),
                ]
                if rng.random() < 0.5:
                    parts.append(rng.choice(TRIGGERS).format(**fmt))
                if iv.start_date <= day and (iv.end_date is None or day <= iv.end_date):
                    parts.append(f"We continued the {iv.name} for {domain} goals.")
                else:
                    parts.append(f"Baseline observation for {domain}; no current intervention.")
                parts.append(rng.choice(STRATEGIES).format(**fmt))
                active_meds = [med for med in learner_meds if med.active_on(day)]
                if active_meds and rng.random() < 0.3:
                    med = rng.choice(active_meds)
                    parts.append(
                        f"Guardian reports {first} is taking {med.medication_name} "
                        f"({med.dosage}); {rng.choice(MED_EFFECTS)}."
                    )
                roll = rng.random()
                if roll < 0.12:
                    parts.append(f"Follow-up call with {guardian} on {phone} about home routines.")
                elif roll < 0.2:
                    parts.append(f"Sent a home activity plan to {email}.")
                if rng.random() < 0.15:
                    parts.append(
                        f"At home, routine stability is {stability}; {languages[0]} is the main "
                        "home language."
                    )
                parts.append(rng.choice(PLANS))
                add_record(
                    learner_id,
                    RecordType.SESSION_NOTE,
                    day,
                    f"Session note: {domain}",
                    " ".join(parts),
                )

        # Quarterly assessments
        for q, m in enumerate((2, 5, 8, 11), start=1):
            lines = [f"Quarterly assessment (Q{q}) for {full}."]
            for domain in domains:
                score, baseline = series[domain][m], series[domain][0]
                iv = domain_intervention[domain]
                lines.append(
                    f"{MEASURES[domain].capitalize()}: {score:.0f}/100 (baseline "
                    f"{baseline:.0f}); {_trend(score - baseline)}. Current intervention: "
                    f"{iv.name}, started {iv.start_date:%d %B %Y}."
                )
            lines.append(f"Results discussed with {guardian}.")
            add_record(
                learner_id,
                RecordType.ASSESSMENT,
                _add_months(start, m).replace(day=25),
                f"Quarterly assessment Q{q}",
                " ".join(lines),
            )

    return RawSeed(
        learners=learners,
        medications=medications,
        home_environments=homes,
        records=records,
        interventions=interventions,
        progress_measures=measures,
        identity_map=identity_map,
        guardian_names=guardian_names,
    )
