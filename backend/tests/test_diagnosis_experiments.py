"""Controlled failure scenarios through the real diagnostic engine (trained models, no DB)."""

import pytest

from experiments import diagnosis_experiments as suite


@pytest.mark.parametrize("scenario", suite.SCENARIOS, ids=lambda fn: fn.__name__)
def test_failure_scenario(scenario) -> None:  # type: ignore[no-untyped-def]
    rows = scenario()
    failures = [f"{r.scenario}: expected {r.expected}; got {r.actual} [{'; '.join(r.issues)}]" for r in rows if not r.passed]
    assert not failures, "\n".join(failures)
