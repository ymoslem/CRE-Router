"""Rule points: the routings a table reports, fixed by a rule on the training sweep."""
from __future__ import annotations

import json

import pytest

from cre_router.cli import main
from cre_router.routing import (RULE_POINTS, ModelStats, routing_regions, rule_point_target,
                                rule_points, select_exhaustive, select_lambda, stage2_plan,
                                system_metrics)

SIZES = {"0": 50, "1": 50}


def pool():
    # E is the cheapest (40% accurate), S the most accurate (90%); the gap is 50 points.
    # Sweep regions by cost: E/E 40% at 10, F/E 60% at 12, F/G 77.5% at 17, F/S 85% at 22, S/S 90% at 30.
    return [ModelStats("E", 10.0, {"0": 0.6, "1": 0.6}),
            ModelStats("F", 14.0, {"0": 0.2, "1": 0.55}),
            ModelStats("G", 20.0, {"0": 0.3, "1": 0.25}),
            ModelStats("S", 30.0, {"0": 0.1, "1": 0.1})]


def test_cpt_takes_the_cheapest_region_recovering_the_share_of_the_gap():
    pts = rule_points(pool(), SIZES)
    assert list(pts) == list(RULE_POINTS)
    # 50% of the gap is 65%: F/E (60%) falls short, F/G (77.5%) is the cheapest above it.
    assert pts["CPT(50%)"].region.assignment == {"0": "F", "1": "G"}
    # 80% of the gap is 80%: F/G falls short, F/S (85%) is the cheapest above it.
    assert pts["CPT(80%)"].region.assignment == {"0": "F", "1": "S"}


def test_lambda_zero_is_the_most_accurate_routing_of_the_sweep():
    pts = rule_points(pool(), SIZES)
    best = max(routing_regions(pool()), key=lambda r: system_metrics(pool(), r.assignment, SIZES)[0])
    assert pts["lambda = 0"].region.assignment == best.assignment == {"0": "S", "1": "S"}


def test_each_point_reports_the_training_accuracy_and_cost_of_its_routing():
    for p in rule_points(pool(), SIZES).values():
        acc, cost = system_metrics(pool(), p.region.assignment, SIZES)
        assert (p.accuracy, p.budget_ms) == (acc, cost)


def test_the_sweep_at_a_rule_budget_selects_the_rule_routing():
    for p in rule_points(pool(), SIZES).values():
        assert select_lambda(pool(), SIZES, p.budget_ms).region.assignment == p.region.assignment


def test_exhaustive_search_at_a_rule_budget_is_never_less_accurate():
    for p in rule_points(pool(), SIZES).values():
        assert select_exhaustive(pool(), SIZES, p.budget_ms).accuracy >= p.accuracy - 1e-12


def test_dominated_models_do_not_set_the_gap():
    # X costs more than S and is less accurate in every cluster, so it is pruned and
    # changes neither end of the gap nor any region.
    models = pool() + [ModelStats("X", 40.0, {"0": 0.2, "1": 0.2})]
    assert rule_points(models, SIZES) == rule_points(pool(), SIZES)


def test_cre_fit_rule_sets_the_budget_to_the_rule_routing(tmp_path, capsys):
    stats = {"cluster_sizes": SIZES,
             "models": {m.name: {"tpot_ms": m.tpot_ms, "errors": m.errors} for m in pool()}}
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(stats))
    main(["fit", "--stats", str(path), "--rule", "cpt50"])
    out = capsys.readouterr().out
    assert "Rule CPT(50%)" in out and "Budget B = 17.0 ms" in out
    assert "{'0': 'F', '1': 'G'}" in out.split("Budget B =")[1]


def test_cre_fit_takes_a_budget_or_a_rule_not_both(tmp_path):
    path = tmp_path / "stats.json"
    path.write_text(json.dumps({"cluster_sizes": SIZES,
                                "models": {m.name: {"tpot_ms": m.tpot_ms, "errors": m.errors}
                                           for m in pool()}}))
    with pytest.raises(SystemExit):
        main(["fit", "--stats", str(path), "--budget", "17", "--rule", "cpt50"])
    with pytest.raises(SystemExit):
        main(["fit", "--stats", str(path)])


def test_the_k1_target_is_the_full_systems_strong_model_at_the_same_rule():
    pts = rule_points(pool(), SIZES)
    for name, p in pts.items():
        want = stage2_plan(pool(), p.region.assignment, SIZES).target
        assert rule_point_target(pool(), SIZES, name) == want
    # F/G at CPT(50%) escalates to G, the more accurate model it uses; S/S at lambda = 0
    # uses one model and gates nothing.
    assert rule_point_target(pool(), SIZES, "CPT(50%)") == "G"
    assert rule_point_target(pool(), SIZES, "lambda = 0") is None


def test_an_unknown_rule_is_refused():
    with pytest.raises(ValueError):
        rule_point_target(pool(), SIZES, "CPT(60%)")


def test_cre_fit_rule_accepts_crossover_ties_and_reports_a_different_pick(tmp_path, capsys):
    path = tmp_path / "stats.json"
    path.write_text(json.dumps({"cluster_sizes": SIZES,
                                "models": {m.name: {"tpot_ms": m.tpot_ms, "errors": m.errors}
                                           for m in pool()}}))
    main(["fit", "--stats", str(path), "--rule", "cpt50", "--crossover-tol", "auto"])
    out = capsys.readouterr().out
    assert "Rule CPT(50%)" in out
    picked = out.split("assignment: ")[1].splitlines()[0]
    # The note appears exactly when the pick is not the rule routing.
    assert ("note: the selection differs" in out) == (picked != "{'0': 'F', '1': 'G'}")
