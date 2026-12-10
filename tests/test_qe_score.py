"""`cre qe-score` writes the accept probabilities `cre batches` and `cre compose` read."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from cre_router.compose import load_accept_probs
from cre_router.qe.score import score_generations


class FakeClassifier:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.seen = []

    def predict_batch(self, items):
        self.seen.extend(items)
        return [SimpleNamespace(p_accept=min(n / 10, 1.0)) for _, _, n in items]


def gens():
    return [{"qid": q, "run": r, "cluster": "1", "prompt": f"Q{q}", "full_output": f"out {q} {r}",
             "num_tokens": n, "correct": n > 4, "scorer_version": None}
            for q, n in (("a", 3), ("b", 7)) for r in (0, 1)]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_one_row_per_answer_with_its_probability():
    clf = FakeClassifier()
    rows = score_generations(gens(), clf, batch_size=3)
    assert [(r["qid"], r["run"], r["p_accept"]) for r in rows] == [
        ("a", 0, 0.3), ("a", 1, 0.3), ("b", 0, 0.7), ("b", 1, 0.7)]
    assert [r["correct"] for r in rows] == [False, False, True, True]
    assert clf.seen[0] == ("Qa", "out a 0", 3)       # the training input: question, answer, length


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_an_answer_scored_twice_is_refused():
    g = gens()
    with pytest.raises(ValueError, match="appears twice"):
        score_generations(g + g[:1], FakeClassifier())


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_command_writes_what_compose_reads(tmp_path, monkeypatch):
    import cre_router.qe as qe
    from cre_router.cli import main

    made = []
    monkeypatch.setattr(qe, "QEClassifier", lambda **kw: made.append(kw) or FakeClassifier(**kw))
    g = tmp_path / "e2b_generations.jsonl"
    g.write_text("".join(json.dumps(r) + "\n" for r in gens()))
    out = tmp_path / "scores.jsonl"
    main(["qe-score", "--classifier", "ymoslem/cre-router-estimators-cv", "--subfolder", "tm1x_e2b",
          "--generations", str(g), "--out", str(out)])
    assert made[0]["subfolder"] == "tm1x_e2b" and made[0]["max_length"] == 4096
    probs = load_accept_probs(out)
    assert probs[("b", 1)] == {"p_accept": 0.7, "num_tokens": 7}
    with pytest.raises(SystemExit, match="exists"):
        main(["qe-score", "--classifier", "c", "--generations", str(g), "--out", str(out)])
