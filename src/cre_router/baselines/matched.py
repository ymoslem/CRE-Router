"""Matched variants of the FrugalGPT and HybridLLM baselines.

The published protocols (:mod:`cre_router.baselines.frugal_scorer`,
:mod:`cre_router.baselines.hybrid_llm`) each hold out one validation split and use
it twice: to pick the trained model's checkpoint and to fit the routing choice
(FrugalGPT's cascade order and thresholds, HybridLLM's pair and threshold). The
matched variants give both baselines the data use of CRE-Router's quality
estimators instead:

- **Training.** Question-split k-fold cross-validation picks the number of epochs
  (:func:`cre_router.qe.train.group_folds`, :func:`cre_router.qe.train.choose_epoch`),
  then one model is retrained on the whole training split for that many epochs.
  That model scores the test set.
- **Fitting.** The routing choice is fitted on the fold models' out-of-fold scores,
  so no choice is made on scores a model produced for its own training answers.
- **Transfer.** A threshold fitted on out-of-fold scores is carried to the full
  model by share: it becomes the full-model threshold that passes the same share
  of training queries (:func:`transfer_cut`, :func:`transfer_cascade`). The full
  model's training scores are in-sample, so :func:`transfer_check` reports how far
  the cost moves under the transferred thresholds.
- **Input.** FrugalGPT's matched scorer reads what CRE-Router's estimator reads
  (:func:`matched_scorer_input`): the question, the delivered answer trimmed to its
  last 1,000 words, and the answer's length in tokens. HybridLLM routes before any
  answer exists, so its router keeps the question alone.

The published settings stay the defaults of the two baseline modules; these are
named variants beside them.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from cre_router.baselines.frugalgpt import (CascadeFit, _first_acceptance, _stage_matrices,
                                            _thresholds_from_quantiles)
from cre_router.qe.classifier import MAX_OUTPUT_WORDS, format_qe_input

__all__ = ["matched_scorer_input", "share_above", "transfer_cut", "transfer_cascade",
           "TransferCheck", "transfer_check"]


def matched_scorer_input(question: str, output: str, num_tokens: int, sep_token: str,
                         max_output_words: int = MAX_OUTPUT_WORDS) -> str:
    """The matched FrugalGPT scorer's input: exactly CRE-Router's estimator input.

    ``query [SEP] output [SEP] num_tokens``, the reasoning dropped and the answer
    trimmed to its last ``max_output_words`` words (:func:`format_qe_input`).
    """
    return format_qe_input(question, output, num_tokens, sep_token, max_output_words)


def share_above(scores: Sequence[float], threshold: float) -> float:
    """Share of ``scores`` strictly above ``threshold``, HybridLLM's small-model share."""
    s = np.asarray(scores, dtype=float)
    if s.size == 0:
        raise ValueError("no scores")
    return float((s > threshold).mean())


def transfer_cut(oof_scores: Sequence[float], threshold: float,
                 full_scores: Sequence[float]) -> tuple[float, float]:
    """Carry a HybridLLM threshold from out-of-fold scores to the full model's scores.

    A query goes to the small model when its score is above the threshold. The
    returned threshold sends the same share of ``full_scores`` above it as
    ``threshold`` sends of ``oof_scores``, to the nearest whole query. Returns the
    threshold and the share it achieves; ties among ``full_scores`` can make the two
    shares differ, so the achieved share is returned rather than assumed.
    """
    target = share_above(oof_scores, threshold)
    f = np.sort(np.asarray(full_scores, dtype=float))[::-1]
    n = f.size
    if n == 0:
        raise ValueError("no full-model scores")
    k = int(round(target * n))
    if k <= 0:
        thr = float(f[0])                      # nothing above the largest score
    elif k >= n:
        thr = float(f[-1] - 1.0)               # everything above
    else:
        thr = float((f[k - 1] + f[k]) / 2.0)   # between the k-th and (k+1)-th largest
    return thr, share_above(f, thr)


def transfer_cascade(fit: CascadeFit, correct: np.ndarray, cost: np.ndarray, full_score: np.ndarray,
                     tokens: np.ndarray | None = None) -> CascadeFit:
    """Carry a FrugalGPT cascade from out-of-fold scores to the full models' scores.

    FrugalGPT fits its thresholds as quantiles of the distances (``1 - score``) of
    the queries that reach each stage (:func:`_thresholds_from_quantiles`). The
    transfer keeps the fitted order and quantiles and recomputes the thresholds on
    the full models' scores of the same training queries, so each stage passes the
    same share of the queries that reach it. The returned fit holds the new
    thresholds and the accuracy and cost they give on those training queries; with
    in-sample scores those are a check, not an estimate.
    """
    L_mat, C_mat, d_mat = _stage_matrices(correct, cost, full_score, fit.models, tokens)
    thresholds = _thresholds_from_quantiles(d_mat, fit.quantiles)
    answered = _first_acceptance(d_mat, thresholds)
    acc = float((answered * L_mat).sum() / correct.shape[0])
    spend = float((answered * C_mat).sum() / correct.shape[0])
    return replace(fit, thresholds=thresholds, accuracy=acc, cost=spend)


@dataclass(frozen=True)
class TransferCheck:
    """How a transferred choice behaves on training data, against the fitted one.

    ``share_*`` is the share of queries each stage answers (HybridLLM: one value,
    the small model's share); ``cost_*`` the mean training cost. ``budget`` is the
    cost the fitted choice had to meet.
    """

    share_fitted: tuple[float, ...]
    share_transferred: tuple[float, ...]
    cost_fitted: float
    cost_transferred: float
    budget: float

    @property
    def max_share_shift(self) -> float:
        return float(max(abs(a - b) for a, b in zip(self.share_fitted, self.share_transferred)))

    @property
    def cost_shift(self) -> float:
        """Relative change in mean training cost, transferred against fitted."""
        return (self.cost_transferred - self.cost_fitted) / self.cost_fitted

    @property
    def within_budget(self) -> bool:
        return self.cost_transferred <= self.budget * (1 + 1e-12)


def transfer_check(fitted: CascadeFit, transferred: CascadeFit, correct: np.ndarray, cost: np.ndarray,
                   oof_score: np.ndarray, full_score: np.ndarray, budget: float,
                   tokens: np.ndarray | None = None) -> TransferCheck:
    """Stage shares and cost of a FrugalGPT cascade before and after the transfer.

    ``fitted`` is applied to the out-of-fold scores it was fitted on, ``transferred``
    to the full models' scores, both on the same training queries.
    """
    def run(fit, score):
        L_mat, C_mat, d_mat = _stage_matrices(correct, cost, score, fit.models, tokens)
        answered = _first_acceptance(d_mat, fit.thresholds)
        share = tuple(float(x) for x in answered.mean(axis=0))
        return share, float((answered * C_mat).sum() / correct.shape[0])

    if fitted.models != transferred.models:
        raise ValueError("the transfer must keep the fitted order of models")
    s_f, c_f = run(fitted, oof_score)
    s_t, c_t = run(transferred, full_score)
    return TransferCheck(s_f, s_t, c_f, c_t, float(budget))
