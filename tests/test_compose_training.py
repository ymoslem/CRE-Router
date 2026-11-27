"""Composing a routing on the training questions, from whole-training-set captures."""
from __future__ import annotations

import pytest

from cre_router.compose import compose_training

RUNS = 2


def cap(correct, e2el, tpot, tokens=10):
    """A whole-train capture: questions a, b in cluster 0 and c, d in cluster 1."""
    clusters = {"a": "0", "b": "0", "c": "1", "d": "1"}
    return {(q, r): {"cluster": clusters[q], "batch": "all", "correct": correct[q][r],
                     "e2el_s": e2el, "tpot_ms": tpot, "tokens": tokens}
            for q in clusters for r in range(RUNS)}


EFF = cap({"a": [1, 0], "b": [0, 0], "c": [1, 1], "d": [1, 0]}, e2el=1.0, tpot=10.0)
STRONG = cap({"a": [1, 1], "b": [1, 1], "c": [1, 1], "d": [1, 1]}, e2el=4.0, tpot=20.0)
CAPS = {"E": EFF, "S": STRONG}


def probs(escalate):
    """Accept probabilities for E's cluster-0 answers; escalate the listed (question, run)."""
    return {(q, r): {"p_accept": 0.1 if (q, r) in escalate else 0.9, "num_tokens": 10}
            for q in ("a", "b") for r in range(RUNS)}


def test_stage1_prices_each_request_from_its_own_models_capture():
    comp = compose_training({"0": "E", "1": "S"}, [], None, CAPS, {}, runs=RUNS)
    acc, tpot, e2el = comp.stage1
    assert acc == pytest.approx((1 + 0 + 0 + 0 + 4) / 8)       # E on a, b; S on c, d
    assert e2el == pytest.approx((4 * 1.0 + 4 * 4.0) / 8)
    assert comp.stage1plus2 == comp.stage1


def test_escalated_answers_take_the_strong_models_paired_run():
    comp = compose_training({"0": "E", "1": "S"}, ["0"], "S", CAPS, probs({("b", 0), ("b", 1)}),
                            runs=RUNS)
    acc, _tpot, e2el = comp.stage1plus2
    # b is escalated in both runs and S answers it right; a keeps E's answers (1, 0).
    assert acc == pytest.approx((1 + 0 + 2 + 4) / 8)
    # Escalated requests pay both passes: 2 of 8 requests cost 1 + 4 s.
    assert e2el == pytest.approx((2 * 1.0 + 2 * 5.0 + 4 * 4.0) / 8)
    assert comp.escalated_per_run == {"0": [1, 1]}


def test_probabilities_for_other_answers_are_refused():
    wrong = {k: {**v, "num_tokens": 99} for k, v in probs(set()).items()}
    with pytest.raises(ValueError, match="agree with the capture on output length"):
        compose_training({"0": "E", "1": "S"}, ["0"], "S", CAPS, wrong, runs=RUNS)


def test_the_strong_model_cannot_gate_its_own_cluster():
    with pytest.raises(ValueError, match="cannot be the efficient model"):
        compose_training({"0": "S", "1": "E"}, ["0"], "S", CAPS, probs(set()), runs=RUNS)
