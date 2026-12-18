"""Closed vocabularies and domain catalog for the (fictional) synthetic dataset."""

from enum import StrEnum


class Diagnosis(StrEnum):
    ASD = "ASD"
    ADHD = "ADHD"
    DYSLEXIA = "dyslexia"
    DYSPRAXIA = "dyspraxia"
    DLD = "DLD"  # developmental language disorder
    SPD = "SPD"  # sensory processing difficulties
    ANXIETY = "anxiety"


class Domain(StrEnum):
    COMMUNICATION = "communication"
    SOCIAL = "social"
    MOTOR = "motor"
    REGULATION = "regulation"
    ACADEMIC = "academic"


class RecordType(StrEnum):
    SESSION_NOTE = "session_note"
    ASSESSMENT = "assessment"
    REPORT = "report"


class HouseholdType(StrEnum):
    TWO_PARENT = "two_parent"
    SINGLE_PARENT = "single_parent"
    EXTENDED_FAMILY = "extended_family"
    KINSHIP_CARE = "kinship_care"


class RoutineStability(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SupportLevel(StrEnum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


HOME_LANGUAGES = ["English", "isiZulu", "Sesotho", "Afrikaans", "Setswana", "isiXhosa"]

COMMUNICATION_PROFILES = [
    "fluent verbal, literal interpretation of language",
    "short phrases, supported by visuals",
    "minimally verbal, uses AAC device",
    "verbal, word-finding difficulties",
    "verbal, rapid speech and frequent interruptions",
]

# Diagnosis -> (medication name, dosage) options. Illustrative only, not clinical guidance.
MEDICATIONS: dict[Diagnosis, list[tuple[str, str]]] = {
    Diagnosis.ADHD: [
        ("methylphenidate", "10 mg twice daily"),
        ("atomoxetine", "25 mg daily"),
        ("guanfacine", "1 mg daily"),
    ],
    Diagnosis.ANXIETY: [("sertraline", "25 mg daily")],
    Diagnosis.ASD: [("risperidone", "0.5 mg daily"), ("melatonin", "3 mg at night")],
}

# Domain -> interventions. Generic intervention descriptions, not branded programmes.
INTERVENTIONS: dict[Domain, list[str]] = {
    Domain.COMMUNICATION: [
        "picture exchange communication",
        "speech-language therapy",
        "AAC device training",
    ],
    Domain.SOCIAL: ["social skills group", "peer-mediated play", "social stories"],
    Domain.MOTOR: ["fine motor occupational therapy", "handwriting programme"],
    Domain.REGULATION: ["emotional regulation curriculum", "sensory diet", "visual schedules"],
    Domain.ACADEMIC: ["structured literacy programme", "multisensory maths support"],
}

# Diagnosis -> domains most likely to be targeted.
DIAGNOSIS_DOMAINS: dict[Diagnosis, list[Domain]] = {
    Diagnosis.ASD: [Domain.COMMUNICATION, Domain.SOCIAL, Domain.REGULATION],
    Diagnosis.ADHD: [Domain.REGULATION, Domain.ACADEMIC],
    Diagnosis.DYSLEXIA: [Domain.ACADEMIC],
    Diagnosis.DYSPRAXIA: [Domain.MOTOR],
    Diagnosis.DLD: [Domain.COMMUNICATION],
    Diagnosis.SPD: [Domain.REGULATION, Domain.MOTOR],
    Diagnosis.ANXIETY: [Domain.REGULATION, Domain.SOCIAL],
}

# Domain -> progress measure name.
MEASURES: dict[Domain, str] = {
    Domain.COMMUNICATION: "functional communication",
    Domain.SOCIAL: "social engagement",
    Domain.MOTOR: "fine motor control",
    Domain.REGULATION: "self-regulation",
    Domain.ACADEMIC: "literacy and numeracy",
}
