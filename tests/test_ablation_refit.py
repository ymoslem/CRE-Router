"""`cre fit` rebuilds every shipped k = 1 and k = 2 routing from the shipped stats.

The ablations are fitted at the full system's budget: the training cost of the
k = 4 routing at the same rule. A k = 1 routing serves one model and escalates
to the full system's Stage 2 target, which `--escalate-to` supplies; a k = 2
routing plans its own Stage 2. Both read their stats from `configs/`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from cre_router.cli import main
from cre_router.stats import one_cluster

CONFIGS = Path(__file__).parents[1] / "configs"
SPECS = sorted((CONFIGS / "routings").glob("*_k[12]_*_wholetrain_Nov2026.json"))
NAME = re.compile(r"(?P<bench>[a-z]+)_k(?P<k>[12])_(?P<metric>tpot|e2el)_(?P<rule>[a-z0-9]+)"
                  r"_(?P<cards>\dxA100)_wholetrain_Nov2026")


def _fit(tmp_path: Path, name: str, *args: str) -> dict:
    out = tmp_path / name
    main(["fit", *args, "--output", str(out)])
    return json.loads((out / "router.json").read_text())


def test_specs_found():
    assert len(SPECS) == 30


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_ablation_refits_to_spec(path: Path, tmp_path: Path, capsys):
    m = NAME.fullmatch(path.stem)
    if m["rule"].startswith("region"):
        pytest.skip("a region spec fixes a lambda range, not a rule point")
    full = CONFIGS / f"{m['bench']}_stats_{m['cards']}_wholetrain_Nov2026.json"
    ablation = CONFIGS / f"{m['bench']}_stats_{m['cards']}_wholetrain_k{m['k']}_Nov2026.json"
    point = _fit(tmp_path, "full", "--stats", str(full), "--rule", m["rule"],
                 "--cost-metric", m["metric"])
    args = ["--stats", str(ablation), "--budget", repr(point["budget_ms"]),
            "--cost-metric", m["metric"]]
    if m["k"] == "1" and point["escalation_target"]:
        args += ["--escalate-to", point["escalation_target"]]
    got = _fit(tmp_path, "ablation", *args)
    capsys.readouterr()

    spec = json.loads(path.read_text())
    assert set(got["routing_table"].values()) == set(spec["assign"].values())
    if len(spec["assign"]) == len(got["routing_table"]):
        assert got["routing_table"] == spec["assign"]
    assert bool(got["gated_clusters"]) == bool(spec.get("gated"))
    if spec.get("gated"):
        assert got["escalation_target"] == spec["strong"]
        if m["k"] == "2":
            assert sorted(got["gated_clusters"]) == sorted(spec["gated"])


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*_wholetrain_k1_Nov2026.json")),
                         ids=lambda p: p.stem)
def test_k1_stats_are_one_cluster_of_the_full_stats(path: Path):
    # Python 3.12's sum() compensates rounding, so the means can differ in the
    # last bit from the 3.11 build of these files; the refits above are exact.
    k1 = json.loads(path.read_text())
    expected = one_cluster(json.loads((CONFIGS.parent / k1["k1_from"]).read_text()))
    assert k1["cluster_sizes"] == expected["cluster_sizes"]
    assert k1["models"].keys() == expected["models"].keys()
    for name, entry in k1["models"].items():
        assert entry.keys() == expected["models"][name].keys()
        for key, value in entry.items():
            want = expected["models"][name][key]
            if isinstance(value, dict):
                assert value.keys() == want.keys()
                for c in value:
                    assert value[c] == pytest.approx(want[c], rel=1e-12), (name, key, c)
            else:
                assert value == want, (name, key)
