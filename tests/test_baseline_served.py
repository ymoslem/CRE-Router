"""Tests for the served-batch grids of single models, HybridLLM and FrugalGPT."""
import numpy as np
import pytest

from cre_router.baselines.served import frugal_grids, hybrid_grids, single_grids


def row(correct, tpot, e2el, tokens):
    return {"correct": correct, "tpot_ms": tpot, "e2el_s": e2el, "tokens": tokens}


QS = ["1", "2"]


def full(c, t, e, n, runs=2):
    return {(q, r): row(c, t, e, n) for q in QS for r in range(runs)}


def test_single_reads_every_cell():
    a, t, e = single_grids(full(1, 10.0, 2.0, 11), QS, runs=2)
    assert a.shape == (2, 2, 1) and a.mean() == 1 and t.mean() == 10 and e.mean() == 2


def test_single_refuses_a_missing_request():
    cap = full(1, 10.0, 2.0, 11)
    del cap[("2", 1)]
    with pytest.raises(ValueError):
        single_grids(cap, QS, runs=2)


def test_hybrid_prices_each_query_on_its_model():
    small = {("1", r): row(0, 5.0, 1.0, 11) for r in range(2)}
    large = {("2", r): row(1, 20.0, 4.0, 11) for r in range(2)}
    a, t, e = hybrid_grids({"S": small, "L": large}, {"1": "S", "2": "L"}, QS, runs=2)
    assert a[:, :, 0].tolist() == [[0, 0], [1, 1]]
    assert t[:, :, 0].tolist() == [[5, 5], [20, 20]]


def test_hybrid_refuses_a_batch_with_extra_queries():
    small = {(q, r): row(0, 5.0, 1.0, 11) for q in QS for r in range(2)}
    large = {("2", r): row(1, 20.0, 4.0, 11) for r in range(2)}
    with pytest.raises(ValueError):
        hybrid_grids({"S": small, "L": large}, {"1": "S", "2": "L"}, QS, runs=2)


def test_frugal_two_stages_combines_passes():
    first = full(0, 10.0, 2.0, 11)                       # 10 decoded intervals at 10 ms
    # query 1 accepted (score 0.9 -> distance 0.1 < 0.5); query 2 passes in both runs
    s1 = {(q, r): (0.9 if q == "1" else 0.2) for q in QS for r in range(2)}
    later = [{r: {("2", 0): row(1, 20.0, 3.0, 21)} for r in range(2)}]   # 20 intervals at 20 ms
    (a, t, e), stage = frugal_grids(first, later, [s1], [0.5, 1.0], QS, runs=2)
    assert stage.tolist() == [[0, 0], [1, 1]]
    assert a[:, :, 0].tolist() == [[0, 0], [1, 1]]
    # escalated: (10*10 + 20*20) / 20 = 25 ms; E2EL 2 + 3 = 5 s
    assert np.allclose(t[1, :, 0], 25.0) and np.allclose(e[1, :, 0], 5.0)
    assert np.allclose(t[0, :, 0], 10.0) and np.allclose(e[0, :, 0], 2.0)


def test_frugal_refuses_a_batch_that_does_not_match_the_passed_queries():
    first = full(0, 10.0, 2.0, 11)
    s1 = {(q, r): 0.2 for q in QS for r in range(2)}      # both pass
    later = [{r: {("2", 0): row(1, 20.0, 3.0, 21)} for r in range(2)}]   # query 1 missing
    with pytest.raises((ValueError, KeyError)):
        frugal_grids(first, later, [s1], [0.5, 1.0], QS, runs=2)


def test_frugal_last_threshold_must_be_one():
    with pytest.raises(ValueError):
        frugal_grids(full(0, 1.0, 1.0, 2), [{}], [{}], [0.5, 0.9], QS, runs=2)
