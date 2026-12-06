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


# --- cross-validation, without a GPU: fake fold and full fits -----------------------------------

from cre_router.baselines.matched import FOLD_SEED, cross_validate  # noqa: E402
from cre_router.qe.train import group_folds  # noqa: E402


def _groups(nq=40, runs=5):
    return [f"q{q}" for q in range(nq) for _ in range(runs)]


def test_cross_validate_picks_the_best_mean_epoch_and_covers_every_row_once():
    groups = _groups()
    seen_full = []

    def fit_fold(tr, va):
        assert not {groups[i] for i in tr} & {groups[i] for i in va}   # no question on both sides
        metrics = [0.5, 0.7, 0.6]                                       # epoch 2 is best
        scores = [[100 * e + i for i in va] for e in range(3)]          # epoch-tagged, row-tagged
        return metrics, scores

    full, oof, rec = cross_validate(groups, 5, FOLD_SEED, 3, fit_fold, lambda e: seen_full.append(e) or "model",
                                    metric="macro-F1")
    assert rec.chosen_epoch == 2 and seen_full == [2] and full == "model"
    assert np.array_equal(oof, 100 + np.arange(len(groups)))            # each row once, from epoch 2


def test_cross_validate_minimises_a_loss():
    groups = _groups()
    _, _, rec = cross_validate(groups, 5, FOLD_SEED, 3, lambda tr, va: ([0.9, 0.4, 0.6], [[0.0] * len(va)] * 3),
                               lambda e: None, metric="loss", higher_is_better=False)
    assert rec.chosen_epoch == 2 and rec.means == pytest.approx([0.9, 0.4, 0.6])


def test_fold_seed_is_the_estimators_training_seed():
    assert FOLD_SEED == 42


def test_cross_validate_uses_the_estimators_folds():
    groups = _groups()
    held = []
    cross_validate(groups, 5, FOLD_SEED, 1, lambda tr, va: (held.append(va) or ([1.0], [[0.0] * len(va)])),
                   lambda e: None, metric="f1")
    fold = group_folds(groups, 5, 42)
    assert [sorted(h) for h in held] == [[i for i, f in enumerate(fold) if f == k] for k in range(5)]


def test_cross_validate_refuses_a_short_fold_report():
    with pytest.raises(ValueError):
        cross_validate(_groups(), 5, FOLD_SEED, 3, lambda tr, va: ([0.5, 0.6], [[0.0] * len(va)] * 2),
                       lambda e: None, metric="f1")


def test_matched_runs_use_the_estimators_epoch_range():
    import inspect

    from cre_router.baselines.matched import MATCHED_EPOCHS, train_router_matched, train_scorer_matched
    from cre_router.qe.train import build_parser

    assert MATCHED_EPOCHS == build_parser().get_default("epochs") == 10
    for fn in (train_scorer_matched, train_router_matched):
        assert inspect.signature(fn).parameters["epochs"].default == MATCHED_EPOCHS
