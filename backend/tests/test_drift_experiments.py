"""Runs the controlled drift experiment suite through the real engine.

Each experiment generates its own synthetic data from fixed seeds and judges the computed
results against expectations derived from the generating distributions and the
configured thresholds (see ``experiments/drift_experiments.py``). Nothing touches the
database or monitoring history.
"""

import pytest

from experiments import drift_experiments as suite


@pytest.mark.parametrize("experiment", suite.EXPERIMENTS, ids=lambda fn: fn.__name__)
def test_controlled_experiment(experiment) -> None:  # type: ignore[no-untyped-def]
    rows = experiment()
    assert rows, "experiment produced no results"
    failures = [f"{r.detector}: expected {r.expected}, got {r.actual} {r.explanation}" for r in rows if not r.passed]
    assert not failures, "\n".join(failures)
    for row in rows:
        assert row.expected and row.actual  # every result states what was expected and observed
