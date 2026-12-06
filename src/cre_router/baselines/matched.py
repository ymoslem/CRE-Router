"""Matched variants of the FrugalGPT and HybridLLM baselines.

The published protocols (:mod:`cre_router.baselines.frugal_scorer`,
:mod:`cre_router.baselines.hybrid_llm`) each hold out one validation split and use
it twice: to pick the trained model's checkpoint and to fit the routing choice
(FrugalGPT's cascade order and thresholds, HybridLLM's pair and threshold). The
matched variants give both baselines the data use of CRE-Router's quality
estimators instead:

- **Training.** Over the estimators' range of 10 epochs, question-split k-fold
  cross-validation picks the number of epochs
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

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from cre_router.baselines.frugalgpt import (CascadeFit, _first_acceptance, _stage_matrices,
                                            _thresholds_from_quantiles)
from cre_router.baselines.frugal_scorer import ScorerConfig
from cre_router.baselines.hybrid_llm import RouterConfig
from cre_router.qe.classifier import MAX_OUTPUT_WORDS, format_qe_input
from cre_router.qe.train import choose_epoch, group_folds

__all__ = ["matched_scorer_input", "share_above", "transfer_cut", "transfer_cascade",
           "TransferCheck", "transfer_check", "CVRecord", "cross_validate", "MATCHED_SCORER_MAX_LENGTH",
           "FOLD_SEED", "MATCHED_EPOCHS", "train_scorer_matched", "train_router_matched"]

#: Token limits of CRE-Router's estimators, which the matched FrugalGPT scorer takes over:
#: 4,096 on TeleMath and AIME, 512 on TeleQnA (short multiple-choice answers).
MATCHED_SCORER_MAX_LENGTH = {"telemath": 4096, "aime": 4096, "teleqna": 512}
#: The epoch range every matched run trains over, CRE-Router's estimators' (`cre qe train --epochs`):
#: cross-validation chooses the epoch from the same candidates for all three methods, and the
#: learning-rate schedule spans the same length.
MATCHED_EPOCHS = 10
#: The seed CRE-Router's estimators were trained with (`cre qe train --seed 42`, which also deals
#: the folds; the command's own default is 0). With the same question strings as groups, the
#: baselines then hold out the same folds as the estimators.
FOLD_SEED = 42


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


@dataclass(frozen=True)
class CVRecord:
    """What the cross-validation chose, and the per-epoch scores it chose from."""

    folds: int
    seed: int
    epochs_schedule: int
    metric: str
    higher_is_better: bool
    per_fold: list = field(default_factory=list)
    means: list = field(default_factory=list)
    chosen_epoch: int = 0


def cross_validate(groups: Sequence, folds: int, seed: int, epochs: int,
                   fit_fold: Callable, fit_full: Callable, metric: str,
                   higher_is_better: bool = True):
    """k-fold cross-validation over question groups, then one model on every row.

    ``fit_fold(train_idx, held_idx)`` trains on ``train_idx`` for the full ``epochs``
    schedule and returns, after every epoch, the held-out metric and the held-out
    scores: ``(metrics, scores)`` with ``len(metrics) == len(scores) == epochs`` and
    ``scores[e]`` one value per row of ``held_idx``. The chosen epoch has the best
    mean metric over the folds (:func:`cre_router.qe.train.choose_epoch`; a metric
    where lower is better, such as a loss, is negated first). ``fit_full(epoch)``
    then trains on every row under the same schedule, stopping after that epoch.

    Returns ``(full, out_of_fold, record)``: what ``fit_full`` returned, each row's
    held-out score after the chosen epoch from the fold model that never saw its
    group, and the :class:`CVRecord`. Torch-free, so the procedure is tested without
    a GPU; the training itself is in the two ``train_*_matched`` functions.
    """
    fold_of = group_folds(list(groups), folds, seed)
    n = len(fold_of)
    per_fold, held, scored = [], [], []
    for k in range(folds):
        tr = [i for i, f in enumerate(fold_of) if f != k]
        va = [i for i, f in enumerate(fold_of) if f == k]
        metrics, scores = fit_fold(tr, va)
        if len(metrics) != epochs or len(scores) != epochs:
            raise ValueError(f"fold {k}: {len(metrics)} metrics and {len(scores)} score sets for {epochs} epochs")
        if any(len(s) != len(va) for s in scores):
            raise ValueError(f"fold {k}: a score set does not cover the {len(va)} held-out rows")
        per_fold.append([float(m) for m in metrics])
        held.append(va)
        scored.append(scores)
    signed = per_fold if higher_is_better else [[-m for m in f] for f in per_fold]
    epoch, signed_means = choose_epoch(signed)
    means = signed_means if higher_is_better else [-m for m in signed_means]
    oof = np.full(n, np.nan)
    for va, scores in zip(held, scored):
        oof[va] = np.asarray(scores[epoch - 1], dtype=float)
    if np.isnan(oof).any():
        raise ValueError("out-of-fold scores do not cover every row")
    full = fit_full(epoch)
    return full, oof, CVRecord(folds, seed, epochs, metric, higher_is_better, per_fold, means, epoch)


def _hf_matched(texts, targets, groups, out_dir, *, base_model, max_length, epochs, batch_size,
                eval_batch_size, warmup_steps, weight_decay, seed, attn_implementation, soft,
                folds, fold_seed, extra=None):
    """Fold models and one full model for a two-class encoder, through Hugging Face.

    ``soft`` trains on soft targets for class 0 (HybridLLM's router: the epoch is
    chosen on held-out cross-entropy, the router's own loss, and the score is the
    probability of class 0); otherwise on 0/1 labels (FrugalGPT's scorer: the epoch
    is chosen on held-out macro-F1, as CRE-Router's estimators are, and the score is
    the probability of class 1). Every run uses the baseline's own schedule over
    ``epochs``; fold runs keep no checkpoints, and the full run stops after the
    chosen epoch, so it and the folds share one learning-rate schedule.
    """
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import f1_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                              TrainerCallback, TrainingArguments)

    out_dir = Path(out_dir)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    y = np.asarray(targets, dtype=float)
    col = 0 if soft else 1

    class _Dataset(torch.utils.data.Dataset):
        def __init__(self, idx):
            self.enc = tokenizer([texts[i] for i in idx], truncation=True, padding=True, max_length=max_length)
            self.ys = [float(y[i]) if soft else int(y[i]) for i in idx]

        def __len__(self):
            return len(self.ys)

        def __getitem__(self, i):
            item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.ys[i], dtype=torch.float if soft else torch.long)
            return item

    class _Trainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            lab = inputs.pop("labels")
            logits = model(**inputs).logits
            target = torch.stack([lab, 1.0 - lab], dim=-1) if soft else lab
            loss = F.cross_entropy(logits, target)
            return (loss, {"logits": logits}) if return_outputs else loss

    attn = attn_implementation if torch.cuda.is_available() else "sdpa"

    def make(train_idx, eval_idx, run_dir, callbacks=(), metrics=None):
        args = TrainingArguments(
            output_dir=str(run_dir), num_train_epochs=epochs, per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=eval_batch_size, warmup_steps=warmup_steps, weight_decay=weight_decay,
            eval_strategy="epoch" if eval_idx is not None else "no", save_strategy="no",
            logging_steps=50, seed=seed, report_to=[], label_names=["labels"], **(extra or {}))
        model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=2,
                                                                   attn_implementation=attn)
        return _Trainer(model=model, args=args, train_dataset=_Dataset(train_idx),
                        eval_dataset=_Dataset(eval_idx) if eval_idx is not None else None,
                        compute_metrics=metrics, callbacks=list(callbacks))

    def fit_fold(train_idx, held_idx):
        seen_metric, seen_scores = [], []

        def metrics(eval_pred):
            logits = np.asarray(eval_pred.predictions, dtype=np.float64)
            z = np.exp(logits - logits.max(axis=1, keepdims=True))
            prob = z / z.sum(axis=1, keepdims=True)
            seen_scores.append(prob[:, col].tolist())
            lab = np.asarray(eval_pred.label_ids, dtype=float)
            if soft:
                target = np.stack([lab, 1.0 - lab], axis=1)
                value = float(-(target * np.log(np.clip(prob, 1e-12, 1.0))).sum(axis=1).mean())
            else:
                value = float(f1_score(lab.astype(int), prob.argmax(axis=1), average="macro", zero_division=0))
            seen_metric.append(value)
            return {"held_out": value}

        make(train_idx, held_idx, out_dir / f"fold_run{len(done)}", metrics=metrics).train()
        done.append(1)
        return seen_metric, seen_scores

    done: list = []

    def fit_full(epoch):
        class StopAfter(TrainerCallback):
            def on_epoch_end(self, train_args, state, control, **kwargs):
                if state.epoch is not None and state.epoch >= epoch - 1e-6:
                    control.should_training_stop = True
                return control

        trainer = make(list(range(len(texts))), None, out_dir / "final_run", callbacks=[StopAfter()])
        trainer.train()
        if round(trainer.state.epoch or 0) != epoch:
            raise RuntimeError(f"full model trained {trainer.state.epoch} epochs, expected {epoch}")
        trainer.save_model(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        return out_dir

    return cross_validate(groups, folds, fold_seed, epochs, fit_fold, fit_full,
                          metric="held-out cross-entropy" if soft else "held-out macro-F1",
                          higher_is_better=not soft)


def train_scorer_matched(texts, labels, groups, out_dir, config: ScorerConfig | None = None,
                         folds: int = 5, fold_seed: int = FOLD_SEED, epochs: int = MATCHED_EPOCHS):
    """FrugalGPT's scorer with CRE-Router's data use: k-fold CV picks the epoch, one model on all.

    ``texts`` are :func:`matched_scorer_input` strings and ``config.max_length`` the
    estimator's limit for the benchmark (:data:`MATCHED_SCORER_MAX_LENGTH`). The
    epoch range is CRE-Router's (:data:`MATCHED_EPOCHS`); the other training settings
    stay FrugalGPT's (``ScorerConfig``; its ``epochs`` is not used). ``groups`` (one per
    row, the question) keep every answer to a question in one fold. Returns
    ``(model_dir, out_of_fold_accept_probabilities, CVRecord)``.
    """
    cfg = config or ScorerConfig()
    if len(texts) != len(labels) or len(texts) != len(groups):
        raise ValueError("texts, labels and groups must be of one length")
    if not set(int(v) for v in labels) <= {0, 1}:
        raise ValueError("labels must be 0 or 1")
    return _hf_matched(texts, labels, groups, out_dir, base_model=cfg.base_model, max_length=cfg.max_length,
                       epochs=epochs, batch_size=cfg.batch_size, eval_batch_size=cfg.eval_batch_size,
                       warmup_steps=cfg.warmup_steps, weight_decay=cfg.weight_decay, seed=cfg.seed,
                       attn_implementation=cfg.attn_implementation, soft=False, folds=folds,
                       fold_seed=fold_seed, extra=cfg.extra)


def train_router_matched(texts, labels, groups, out_dir, config: RouterConfig | None = None,
                         folds: int = 5, fold_seed: int = FOLD_SEED, epochs: int = MATCHED_EPOCHS):
    """HybridLLM's router with CRE-Router's data use: k-fold CV picks the epoch, one model on all.

    ``labels`` are HybridLLM's soft targets (the probability that the small model is
    good enough); the input stays the question alone. The epoch range is CRE-Router's
    (:data:`MATCHED_EPOCHS`); the other training settings are HybridLLM's
    (``RouterConfig``; its ``epochs`` is not used). Returns ``(model_dir, out_of_fold_scores, CVRecord)``,
    the scores being the probability of class 0, the small model, as
    :func:`cre_router.baselines.hybrid_llm.router_scores` reads them.
    """
    cfg = config or RouterConfig()
    if len(texts) != len(labels) or len(texts) != len(groups):
        raise ValueError("texts, labels and groups must be of one length")
    lab = np.asarray(labels, dtype=float)
    if lab.size and (lab.min() < 0.0 or lab.max() > 1.0):
        raise ValueError("labels are probabilities and must lie in [0, 1]")
    return _hf_matched(texts, labels, groups, out_dir, base_model=cfg.base_model, max_length=cfg.max_length,
                       epochs=epochs, batch_size=cfg.batch_size, eval_batch_size=cfg.eval_batch_size,
                       warmup_steps=cfg.warmup_steps, weight_decay=cfg.weight_decay, seed=cfg.seed,
                       attn_implementation=cfg.attn_implementation, soft=True, folds=folds,
                       fold_seed=fold_seed)
