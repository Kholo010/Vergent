from datetime import date

import pytest

from vergent.models import Intervention, ProgressMeasure
from vergent.services.progress import domain_trends, effect_text, intervention_effects


def measure(month: int, score: float, iv: int | None = None, domain: str = "social"):
    return ProgressMeasure(
        learner_id="L-001",
        intervention_id=iv,
        domain=domain,
        measure="social engagement",
        score=score,
        measured_at=date(2026, month, 1),
    )


def iv(start_month: int, iv_id: int = 1, domain: str = "social") -> Intervention:
    return Intervention(
        intervention_id=iv_id,
        learner_id="L-001",
        name="peer-mediated play",
        domain=domain,
        start_date=date(2026, start_month, 1),
    )


def test_domain_trend() -> None:
    (trend,) = domain_trends([measure(1, 40), measure(2, 43), measure(3, 46), measure(4, 49)])
    assert (trend.first_score, trend.last_score, trend.change, trend.n) == (40, 49, 9, 4)
    assert trend.slope_per_month == pytest.approx(3.0, abs=0.2)
    assert domain_trends([]) == []
    (single,) = domain_trends([measure(1, 40)])
    assert single.slope_per_month is None


def test_effect_improved() -> None:
    measures = [measure(1, 40), measure(2, 42), measure(3, 50, iv=1), measure(4, 56, iv=1)]
    (effect,) = intervention_effects(measures, [iv(3)])
    assert (effect.baseline_mean, effect.during_mean, effect.delta) == (41.0, 53.0, 12.0)
    assert (effect.n_baseline, effect.n_during, effect.verdict) == (2, 2, "improved")
    assert "41.0 before (n=2) vs 53.0 during (n=2), difference +12.0" in effect_text(effect)


@pytest.mark.parametrize(
    ("during", "verdict"),
    [((44, 46), "no clear change"), ((30, 32), "declined"), ((60,), "insufficient data")],
)
def test_effect_verdicts(during: tuple, verdict: str) -> None:
    measures = [measure(1, 41), measure(2, 41)] + [
        measure(3 + i, s, iv=1) for i, s in enumerate(during)
    ]
    (effect,) = intervention_effects(measures, [iv(3)])
    assert effect.verdict == verdict


def test_effect_without_baseline_or_other_domain() -> None:
    measures = [measure(1, 50, iv=1), measure(2, 60, iv=1), measure(1, 10, domain="motor")]
    (effect,) = intervention_effects(measures, [iv(1)])
    assert effect.baseline_mean is None and effect.verdict == "insufficient data"
    assert "baseline n=0, during n=2" in effect_text(effect)
