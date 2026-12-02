"""Test-set outcome grids of single models and prior methods, from the batches they served.

Each system is measured as it was served: every model answers the queries a system sends it as
one batch, in 5 runs, and a request is priced on the batch that answered it. The functions here
turn those captures into the (question, run, 1) grids that :mod:`cre_router.bootstrap` compares,
so a baseline's mean and its interval against CRE-Router come from the same per-request values.

A capture is what :func:`cre_router.captures.load_capture` returns, ``{(qid, run): row}`` with
``correct``, ``tokens``, ``tpot_ms`` and ``e2el_s``. Every function checks that each capture holds
exactly the requests the system sent it, so no request is priced on a batch it was not part of.

- :func:`single_grids`, one model serving every question (a single-model row).
- :func:`hybrid_grids`, HybridLLM: each query routed before generation to one of two models,
  each model's routed queries served as one batch (Ding et al., 2024).
- :func:`frugal_grids`, a FrugalGPT cascade (Chen, Zaharia and Zou, 2024): the first model answers
  every query; an answer is kept when ``1 - p_accept < threshold``, else the query passes to the
  next stage, whose escalation batch for run ``r`` holds exactly run ``r``'s passed queries and
  was served once. E2EL adds the passes; TPOT is the decode time of every pass over the delivered
  tokens, the rule of :func:`cre_router.baselines.frugalgpt._stage_matrices` and
  :func:`cre_router.cascade.per_request_metrics`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

__all__ = ["single_grids", "hybrid_grids", "frugal_grids"]

Grids = tuple[np.ndarray, np.ndarray, np.ndarray]   # correct, TPOT ms, E2EL s; (q, runs, 1)


def _cell(row: Mapping) -> tuple[float, float, float, float]:
    return float(row["correct"]), float(row["tpot_ms"]), float(row["e2el_s"]), float(row["tokens"])


def _stack(values: list[list[tuple[float, float, float]]]) -> Grids:
    a = np.asarray(values, dtype=float)              # (q, runs, 3)
    return a[:, :, 0:1], a[:, :, 1:2], a[:, :, 2:3]


def _keys(cap: Mapping) -> set[tuple[str, int]]:
    return {(str(q), int(r)) for q, r in cap}


def single_grids(cap: Mapping, qids: Sequence[str], runs: int = 5) -> Grids:
    """One model serving every question in ``qids``: the capture must hold each (qid, run) once."""
    want = {(str(q), r) for q in qids for r in range(runs)}
    if _keys(cap) != want:
        raise ValueError("the capture does not hold exactly every question in every run")
    return _stack([[_cell(cap[(q, r)])[:3] for r in range(runs)] for q in qids])


def hybrid_grids(caps: Mapping[str, Mapping], routed: Mapping[str, str], qids: Sequence[str],
                 runs: int = 5) -> Grids:
    """HybridLLM on the batches served: ``routed`` maps each qid to the model it was sent to,
    ``caps`` each model to the capture of the batch holding exactly its routed queries."""
    if set(routed) != {str(q) for q in qids}:
        raise ValueError("every question must be routed to exactly one model")
    for m, cap in caps.items():
        want = {(q, r) for q, mm in routed.items() if mm == m for r in range(runs)}
        if _keys(cap) != want:
            raise ValueError(f"{m}: its batch does not hold exactly the queries routed to it")
    missing = set(routed.values()) - set(caps)
    if missing:
        raise ValueError(f"no capture for {sorted(missing)}")
    return _stack([[_cell(caps[routed[str(q)]][(str(q), r)])[:3] for r in range(runs)] for q in qids])


def frugal_grids(first: Mapping, later: Sequence[Mapping[int, Mapping]],
                 scores: Sequence[Mapping[tuple[str, int], float]], thresholds: Sequence[float],
                 qids: Sequence[str], runs: int = 5) -> tuple[Grids, np.ndarray]:
    """A FrugalGPT cascade on the batches served.

    ``first`` is the first model's capture of the whole test set; ``later[k][r]`` is stage
    ``k + 1``'s escalation capture for run ``r`` (one served run, its rows keyed ``(qid, 0)``);
    ``scores[k]`` maps (qid, run) to stage ``k``'s accept probability for that answer;
    ``thresholds`` has one entry per stage, the last 1.0. Returns the grids and, per (qid, run),
    the stage that answered.
    """
    if len(later) != len(thresholds) - 1 or len(scores) < len(thresholds) - 1:
        raise ValueError("stages, scores and thresholds do not line up")
    if thresholds[-1] != 1.0:
        raise ValueError("the last stage must always answer (threshold 1.0)")
    if _keys(first) != {(str(q), r) for q in qids for r in range(runs)}:
        raise ValueError("the first stage does not hold every question in every run")
    stage = np.zeros((len(qids), runs), dtype=int)
    values = []
    reached = [{r: set() for r in range(runs)} for _ in later]
    for i, q in enumerate(qids):
        row_vals = []
        for r in range(runs):
            c, t, e, n = _cell(first[(str(q), r)])
            decode, wait, k = t * max(n - 1.0, 1.0), e, 0
            while k < len(later) and not (1.0 - scores[k][(str(q), r)] < thresholds[k]):
                reached[k][r].add(str(q))
                c, t, e, n = _cell(later[k][r][(str(q), 0)])
                decode += t * max(n - 1.0, 1.0)
                wait += e
                k += 1
            stage[i, r] = k
            row_vals.append((c, decode / max(n - 1.0, 1.0), wait))
        values.append(row_vals)
    for k, by_run in enumerate(later):
        for r in range(runs):
            have = {str(q) for q, _ in by_run.get(r, {})} if reached[k][r] or r in by_run else set()
            if have != reached[k][r]:
                raise ValueError(f"stage {k + 1}, run {r}: the escalation batch does not hold "
                                 f"exactly the queries passed to it")
    return _stack(values), stage
