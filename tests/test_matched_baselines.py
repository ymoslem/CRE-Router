"""Matched baseline variants: the estimator's input for FrugalGPT, and threshold transfer by share."""
from __future__ import annotations

import numpy as np
import pytest

from cre_router.baselines.frugalgpt import fit_cascade
from cre_router.baselines.matched import (matched_scorer_input, share_above, transfer_cascade,
                                          transfer_check, transfer_cut)
from cre_router.qe.classifier import format_qe_input

RNG = np.random.default_rng(0)


def test_matched_scorer_input_is_the_estimator_input():
    answer = " ".join(f"w{i}" for i in range(1500))
    got = matched_scorer_input("What is 2+2?", answer, 1800, "[SEP]")
    assert got == format_qe_input("What is 2+2?", answer, 1800, "[SEP]")
    assert "w1499" in got and "w0 " not in got        # the tail is kept, the head dropped
    assert got.endswith("1800")


def test_share_above_is_strict():
    assert share_above([0.1, 0.5, 0.9], 0.5) == pytest.approx(1 / 3)


@pytest.mark.parametrize("target", [0.0, 0.25, 0.4, 1.0])
def test_transfer_cut_keeps_the_share(target):
    oof = RNG.random(200)
    thr = 1.0 if target == 0.0 else (-1.0 if target == 1.0 else float(np.quantile(oof, 1 - target)))
    full = RNG.random(500) * 0.5 + 0.4                # another scale, as an in-sample model gives
    new, achieved = transfer_cut(oof, thr, full)
    assert achieved == pytest.approx(share_above(oof, thr), abs=1 / 500)
    assert achieved == share_above(full, new)


def _pool(n=300, k=4):
    correct = (RNG.random((n, k)) < np.linspace(0.4, 0.8, k)).astype(float)
    cost = np.tile(np.linspace(1.0, 4.0, k), (n, 1)) + RNG.random((n, k)) * 0.1
    score = np.clip(correct * 0.6 + RNG.random((n, k)) * 0.4, 0, 1)
    return correct, cost, score


def test_transfer_cascade_keeps_order_and_quantiles_and_stage_shares():
    correct, cost, oof = _pool()
    fit = fit_cascade(correct, cost, oof, budget=2.5, depth=3)
    full = np.clip(oof * 0.7 + 0.25, 0, 1)            # a monotone rescaling of the same scores
    moved = transfer_cascade(fit, correct, cost, full)
    assert moved.models == fit.models and np.array_equal(moved.quantiles, fit.quantiles)
    check = transfer_check(fit, moved, correct, cost, oof, full, budget=2.5)
    # A monotone rescaling keeps every query's rank, so the shares and cost do not move.
    assert check.max_share_shift == pytest.approx(0.0, abs=1e-9)
    assert check.cost_shift == pytest.approx(0.0, abs=1e-9)
    assert check.within_budget


def test_transfer_check_reports_a_shift_when_the_ranking_changes():
    correct, cost, oof = _pool()
    fit = fit_cascade(correct, cost, oof, budget=2.5, depth=3)
    full = RNG.random(oof.shape)                      # unrelated scores: other queries pass
    moved = transfer_cascade(fit, correct, cost, full)
    check = transfer_check(fit, moved, correct, cost, oof, full, budget=2.5)
    assert len(check.share_fitted) == 3 and sum(check.share_transferred) == pytest.approx(1.0)
    assert np.isfinite(check.cost_shift)


def test_transfer_check_refuses_a_reordered_cascade():
    correct, cost, oof = _pool()
    fit = fit_cascade(correct, cost, oof, budget=2.5, depth=3)
    other = fit.__class__(tuple(reversed(fit.models)), fit.thresholds, fit.quantiles, fit.accuracy, fit.cost)
    with pytest.raises(ValueError):
        transfer_check(fit, other, correct, cost, oof, oof, budget=2.5)
