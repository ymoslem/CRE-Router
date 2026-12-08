"""The estimator's escalations against random escalation at the same rate."""
from __future__ import annotations

import numpy as np
import pytest

from cre_router.compose import escalation_vs_random


def test_perfect_estimator_beats_random():
    # Four gated questions, one run: the efficient model is wrong on q0 and q1, the strong model
    # right on every question; the estimator escalates exactly q0 and q1 (rate 0.5).
    eff = np.array([[0.0], [0.0], [1.0], [1.0]])
    esc = np.array([[1.0], [1.0], [0.0], [0.0]])
    d = escalation_vs_random(eff, np.ones(4), esc)
    # Estimator: all four right. Random at rate 0.5: q0, q1 right half the time, q2, q3 always.
    assert d.sum() == pytest.approx(4 - (0.5 + 0.5 + 1 + 1))


def test_random_choice_adds_nothing_on_average():
    rng = np.random.default_rng(0)
    eff = rng.integers(0, 2, (2000, 3)).astype(float)
    strong = rng.integers(0, 2, 2000).astype(float)
    esc = rng.integers(0, 2, (2000, 3)).astype(float)   # independent of correctness
    assert escalation_vs_random(eff, strong, esc).mean() == pytest.approx(0.0, abs=0.01)


def test_same_answer_from_both_models_adds_nothing():
    eff = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert np.all(escalation_vs_random(eff, eff, np.array([[1.0, 0.0], [0.0, 0.0]])) == 0)


def test_refuses_mismatched_grids():
    with pytest.raises(ValueError):
        escalation_vs_random(np.zeros((3, 2)), np.zeros(3), np.zeros((3, 1)))
