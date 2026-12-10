"""Accept probabilities for a gated model's answers, as ``cre batches`` and ``cre compose`` read them.

Each answer in the ``cre evaluate`` generations is turned into the estimator's
input exactly as for training (:func:`cre_router.qe.data.qe_row`) and scored
with :class:`cre_router.qe.QEClassifier`, the class the serving router uses.
One row per answer is written: ``qid``, ``run``, ``cluster``, ``num_tokens``,
``p_accept`` and the answer's graded ``correct``. Whether an answer escalates
is decided later from ``p_accept`` and the threshold, never here.
``cre qe-score`` is its command line.
"""

from __future__ import annotations

import json
from pathlib import Path

from cre_router.qe.data import qe_row


def score_generations(generations: list[dict], classifier, task: str | None = None,
                      batch_size: int = 32) -> list[dict]:
    """One row per answer with the classifier's ``p_accept``; refuses an answer scored twice."""
    rows = [qe_row(g, task=task) for g in generations]
    seen: set[tuple] = set()
    for r in rows:
        if r["qid"] is None or r["run"] is None:
            raise ValueError("every generation needs its qid and run")
        if r["num_tokens"] is None:
            raise ValueError(f"question {r['qid']} run {r['run']}: no num_tokens")
        key = (str(r["qid"]), int(r["run"]))
        if key in seen:
            raise ValueError(f"question {key[0]} run {key[1]} appears twice")
        seen.add(key)
    out = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        decisions = classifier.predict_batch(
            [(r["question"], r["full_output"], r["num_tokens"]) for r in chunk])
        for r, d in zip(chunk, decisions):
            out.append({"qid": str(r["qid"]), "run": int(r["run"]), "cluster": r["cluster"],
                        "num_tokens": r["num_tokens"], "p_accept": d.p_accept,
                        "correct": bool(r["decision_label"])})
    return out


def read_generations(paths: list[str]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        with Path(path).open() as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return rows


def write_scores(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
