"""``cre`` command-line interface.

  cre cluster     embed training queries, select k, fit centroids
  cre evaluate    serve a model and capture its answers and latency (requires [eval])
  cre fit         Pareto-prune the pool, sweep lambda, select lambda* for a budget,
                  and plan Stage 2: the escalation target and the gated clusters
  cre qe-data     build a gated model's estimator training data from its graded answers
  cre qe-train    fine-tune the accept/escalate QE classifier (requires [qe])
  cre qe-eval     evaluate a trained QE classifier on a split (requires [qe])
  cre qe-score    accept probabilities for a gated model's answers (requires [qe])
  cre qe-cascade  replay a QE classifier over saved generations (requires [qe])
  cre serve       run the cascade router (requires [serve])
  cre stats       build the stats file cre fit reads from saved captures
  cre compose     measure Stage 1 and Stage 1 + 2 on the batches that were served
  cre batches     write the batches that serve a fitted routing, one per model

End to end: cluster -> evaluate --one-batch (per model) -> stats -> fit -> qe-data
-> qe-train -> serve.
Measuring a routing on held-out questions: batches -> evaluate --one-batch -> qe-score
-> batches --probs -> evaluate --one-batch --runs 1 -> compose.
Offline, from the released captures: stats -> fit -> compose.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from cre_router import __version__
from cre_router.artifacts import RouterArtifacts
from cre_router.clustering import DEFAULT_EMBEDDING_MODEL
from cre_router.evaluate import TASKS
from cre_router.textutils import HelpFormatter
from cre_router.routing import (
    COST_CONDITIONING,
    DEFAULT_COST_CONDITIONING,
    LAMBDA_ZERO,
    cpt_fraction,
    cpt_name,
    crossover_gaps,
    error_tol_from_stats,
    is_tied,
    eta,
    models_from_stats,
    pareto_prune,
    routing_regions,
    rule_point_target,
    rule_points,
    select_exhaustive,
    select_lambda,
    selection_margins,
    stage2_plan,
    system_metrics,
)


def _rule(value: str) -> str:
    """`cre fit --rule` value to the rule point it selects: 'cpt<x>' is CPT(x%), 'lambda0' lambda = 0."""
    if value == "lambda0":
        return LAMBDA_ZERO
    if value.startswith("cpt"):
        try:
            return cpt_name(cpt_fraction(f"CPT({value[3:]}%)"))
        except ValueError:
            pass
    raise argparse.ArgumentTypeError(f"expected 'cpt<x>' with 0 < x <= 100, or 'lambda0'; got {value!r}")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_cluster(args: argparse.Namespace) -> None:
    import numpy as np

    from cre_router.clustering import embed, fit_clusters

    rows = _read_jsonl(Path(args.input))
    if args.embeddings_field:
        # Reproduction aid: cluster precomputed embeddings (e.g. the frozen
        # `embeddings` column of the released clustered datasets) instead of
        # re-embedding, which reproduces the paper's exact split even for
        # boundary-sensitive datasets like AIME.
        embeddings = np.asarray([row[args.embeddings_field] for row in rows], dtype=np.float32)
        print(f"Using {len(embeddings)} precomputed embeddings from '{args.embeddings_field}'")
    else:
        texts = [row[args.text_field] for row in rows]
        print(f"Embedding {len(texts)} queries with {args.embedding_model}...")
        embeddings = embed(texts, model_name=args.embedding_model, show_progress=True)

    result = fit_clusters(
        embeddings, k_range=range(args.k_min, args.k_max + 1), k=args.k, seed=args.seed
    )
    if result.silhouette_by_k:
        print("\nSilhouette scores by k:")
        for k, score in sorted(result.silhouette_by_k.items()):
            marker = "  <-- selected" if k == result.k else ""
            print(f"  k={k}: {score:.4f}{marker}")
    counts = {int(c): int((result.labels == c).sum()) for c in range(result.k)}
    print(f"\nk={result.k}, cluster sizes: {counts}")

    out_dir = Path(args.output)
    artifacts = (
        RouterArtifacts.load(out_dir)
        if (out_dir / "router.json").exists()
        else RouterArtifacts()
    )
    artifacts.embedding_model = args.embedding_model
    artifacts.centroids = result.centroids
    artifacts.save(out_dir)

    assignments_path = out_dir / "train_assignments.jsonl"
    with assignments_path.open("w") as f:
        for i, label in enumerate(result.labels):
            f.write(json.dumps({"index": i, "cluster": int(label)}) + "\n")
    print(f"Saved centroids and assignments to {out_dir}/")


def cmd_fit(args: argparse.Namespace) -> None:
    stats = json.loads(Path(args.stats).read_text())
    models, cluster_sizes = models_from_stats(stats, args.cost_metric)
    error_tol = (error_tol_from_stats(stats) if args.error_tol is None
                 else float(args.error_tol))

    efficient, dominated = pareto_prune(models, error_tol, args.cost_conditioning)
    label = args.cost_metric.upper()
    # eta is accuracy points per millisecond of cost. That reads well for TPOT
    # (single-digit ms) but collapses to 0.00 for E2EL, whose costs run to
    # hundreds of thousands of ms, so E2EL is reported per second instead.
    eta_scale, eta_unit = (1000.0, "pp/s") if args.cost_metric == "e2el" else (1.0, "pp/ms")
    print(f"Pareto analysis (cost = {label}):")
    for m in sorted(models, key=lambda m: m.cost_ms):
        status = "dominated" if m in dominated else "efficient"
        print(f"  {m.name:<24} {label} {m.cost_ms:10.3f} ms  {status}")
    if dominated:
        print(f"Pruned {len(dominated)} dominated model(s); "
              f"routing over: {[m.name for m in efficient]}")

    clusters = sorted(cluster_sizes)
    print(f"\nRouting regions (lambda sweep) over clusters {clusters}:")
    header = f"  {'lambda range':>16}  " + "  ".join(f"{('C' + c):>24}" for c in clusters) \
        + f"  {'Acc':>7}  {label:>11}  {('eta ' + eta_unit):>10}"
    print(header)
    for region in routing_regions(efficient, error_tol, args.cost_conditioning):
        acc, cost = system_metrics(efficient, region.assignment, cluster_sizes)
        e = eta(efficient, region.assignment, cluster_sizes, error_tol,
                args.cost_conditioning)
        row = f"  {region.interval_str:>16}  " + "  ".join(
            f"{region.assignment[c]:>24}" for c in clusters
        ) + f"  {acc:>6.1%}  {cost:>9.1f}ms  " + (
            f"{e * eta_scale:>10.3f}" if e is not None else f"{'---':>10}")
        print(row)

    crossover_tol = _crossover_tol(args.crossover_tol)
    if args.rule:
        fractions = () if args.rule == LAMBDA_ZERO else (cpt_fraction(args.rule),)
        point = rule_points(models, cluster_sizes, error_tol, args.cost_conditioning, fractions)[args.rule]
        args.budget = point.budget_ms
        print(f"\nRule {point.name}: routing {point.region.assignment}, training accuracy "
              f"{point.accuracy:.1%}; its training cost sets the budget")
        target = rule_point_target(models, cluster_sizes, args.rule, error_tol,
                                   args.cost_conditioning)
        if target:
            print(f"  Stage 2 target of this routing: {target}. If these are the full "
                  f"system's stats, the k = 1 ablation at this rule escalates there "
                  f"(pass it as --escalate-to when fitting the k = 1 stats)")
        else:
            print("  Stage 2 target of this routing: none (it gates nothing)")
    if args.selection == "exhaustive":
        # Every model, not only the Pareto-efficient ones: a model dominated within
        # the error tolerance can still be part of the most accurate routing.
        selection = select_exhaustive(models, cluster_sizes, args.budget, error_tol)
    else:
        selection = select_lambda(efficient, cluster_sizes, args.budget, error_tol,
                                  args.cost_conditioning, crossover_tol)
    if args.selection == "exhaustive":
        lam_text = "none (exhaustive search over every assignment)"
    elif selection.region.swapped:
        a, b = selection.region.swapped
        lam_text = (f"none (C{b} switched before C{a}, a crossover order the data "
                    f"cannot resolve; no lambda selects this routing)")
    else:
        lam_text = f"{selection.lambda_star}"
    print(f"\nBudget B = {args.budget} ms {label}  ->  lambda* = {lam_text}")
    if args.rule and args.selection == "sweep" and selection.region.assignment != point.region.assignment:
        # Rule points are defined on the sweep's own regions; crossover ties add swapped
        # routings the rules do not consider, and one of them can win at the rule's budget.
        print(f"  note: the selection differs from the {point.name} routing because "
              f"--crossover-tol adds swapped routings the rule does not consider")
    print(f"  assignment: {selection.region.assignment}")
    print(f"  training accuracy {selection.accuracy:.1%} at {selection.tpot_ms:.1f} ms {label}"
          + (f", eta {selection.eta * eta_scale:.3f} {eta_unit}"
             if selection.eta is not None else ""))

    if args.selection == "sweep":
        _print_near_ties(efficient, cluster_sizes, selection, error_tol,
                         args.cost_conditioning, crossover_tol)

    plan = stage2_plan(models, selection.region.assignment, cluster_sizes, args.escalate_to)
    if plan.target is None:
        print("\nStage 2: none; no cluster is served by a model cheaper than the target")
    else:
        how = ("set by --escalate-to" if args.escalate_to
               else "the most accurate model in the routing on the training data")
        print(f"\nStage 2: escalate to {plan.target} ({how})")
        for model, clusters in plan.estimators.items():
            print(f"  gate {', '.join('C' + c for c in clusters)}: train an estimator on "
                  f"{model}'s answers")
        print("Next, for each gated model: cre qe-data on its training answers, then "
              "cre qe-train on the result")

    if args.output:
        out_dir = Path(args.output)
        artifacts = (
            RouterArtifacts.load(out_dir)
            if (out_dir / "router.json").exists()
            else RouterArtifacts()
        )
        artifacts.routing_table = selection.region.assignment
        artifacts.lambda_star = selection.lambda_star
        artifacts.budget_ms = args.budget
        artifacts.cost_metric = args.cost_metric
        artifacts.cost_conditioning = args.cost_conditioning
        artifacts.selection = args.selection
        artifacts.escalation_target = plan.target
        artifacts.gated_clusters = plan.gated
        artifacts.stats = stats
        artifacts.save(out_dir)
        print(f"Saved routing table to {out_dir}/router.json")


def _crossover_tol(value: str) -> float | str:
    if value == "auto":
        return "auto"
    try:
        tol = float(value)
    except ValueError:
        raise SystemExit(f"--crossover-tol takes a number or 'auto', not {value!r}")
    if tol < 0:
        raise SystemExit(f"--crossover-tol must be non-negative, got {tol}")
    return tol


def _print_near_ties(models, cluster_sizes, selection, error_tol, cost_conditioning,
                     crossover_tol) -> None:
    """Report both kinds of near-tie, so the user can see what the data could not decide."""
    lines = []
    lam = selection.lambda_star
    if lam is not None:
        for c, m in selection_margins(models, lam, cluster_sizes, error_tol,
                                      cost_conditioning).items():
            if m.gap < 0:
                lines.append(f"  C{c}: {m.chosen} and {m.runner_up} tied on error "
                             f"(within --error-tol {error_tol:g}); the cheaper, {m.chosen}, "
                             f"is chosen")
    for g in crossover_gaps(models, cluster_sizes, error_tol, cost_conditioning):
        tied = is_tied(g, crossover_tol)
        if g.resolvable and not tied:
            continue
        state = "resolved" if g.resolvable else "unresolved"
        if tied:
            action = "both orders considered (--crossover-tol)"
        elif crossover_tol != "auto" and crossover_tol > 0:
            action = f"wider than --crossover-tol {crossover_tol:g}, so not considered"
        else:
            action = "set --crossover-tol to consider both orders"
        lines.append(f"  C{g.lower.cluster}/C{g.upper.cluster}: switching order {state}, "
                     f"crossovers {g.gap:.4f} apart against a standard error of "
                     f"{g.se:.4f}; {action}")
    if lines:
        print("\nNear-ties:")
        print("\n".join(lines))


def cmd_compose(args: argparse.Namespace) -> None:
    from cre_router.captures import dataset_loader, load_capture
    from cre_router.compose import Routing, compose

    routing = Routing.from_json(args.routing)
    if args.dataset:
        load = dataset_loader(args.dataset)
    else:
        load = lambda tag: load_capture(tag, args.captures)  # noqa: E731
    if routing.gated and not args.probs:
        raise SystemExit("this routing gates clusters, so it needs --probs")
    if args.probs and not routing.gated:
        print("note: this routing gates nothing, so --probs is not read", file=sys.stderr)
        args.probs = None
    if (args.probs and not args.probs_source and routing.probs_sources
            and all(str(p).endswith(".parquet") for p in args.probs)):
        # The routing names the dumps it reads: take each from the parquet.
        probs: dict = {}
        for source in routing.probs_sources:
            part = _merged_probs(args.probs, source)
            if set(part) & set(probs):
                raise SystemExit(f"{source} scores answers another source scores already")
            probs.update(part)
    else:
        probs = _merged_probs(args.probs, args.probs_source)
    result = compose(routing, load, probs)
    rows = (("Stage 1", result.stage1), ("Stage 1 + 2", result.stage1plus2))
    if args.json:
        print(json.dumps({"name": routing.name,
                          "stage1": dict(zip(("accuracy", "tpot_ms", "e2el_s"), result.stage1)),
                          "stage1plus2": dict(zip(("accuracy", "tpot_ms", "e2el_s"),
                                                  result.stage1plus2)),
                          "escalated_per_run": result.escalated_per_run}, indent=1))
        return
    print(routing.name or args.routing)
    for label, (acc, tpot, e2el) in rows:
        print(f"  {label:12s} accuracy {acc:.5f}   TPOT {tpot:.3f} ms   E2EL {e2el:.2f} s")
    for c, n in result.escalated_per_run.items():
        print(f"  cluster {c} escalations per run: {n}")


def _merged_probs(paths, source) -> dict:
    """Accept probabilities from one or more files, refusing any answer scored twice."""
    from cre_router.compose import load_accept_probs

    probs: dict = {}
    for path in paths or []:
        part = load_accept_probs(path, source)
        if set(part) & set(probs):
            raise SystemExit(f"{path} scores answers another --probs file scores already")
        probs.update(part)
    return probs


def cmd_batches(args: argparse.Namespace) -> None:
    from cre_router.batches import write_plan

    art = RouterArtifacts.load(args.router)
    datasets = {}
    for spec in args.dataset:
        model, sep, path = spec.partition("=")
        if not sep:
            raise SystemExit(f"--dataset takes MODEL=PATH, not {spec!r}")
        datasets[model] = _read_jsonl(Path(path))
    probs = _merged_probs(args.probs, args.probs_source) if args.probs else None
    tags = None
    if args.stage1_tag:
        tags = dict(spec.partition("=")[::2] for spec in args.stage1_tag)
    routing = write_plan(args.out, args.prefix, args.name, art.routing_table, datasets,
                         strong=art.escalation_target, gated=sorted(art.gated_clusters),
                         probs=probs, tau=args.tau, runs=args.runs, seed=args.seed,
                         stage1_tags=tags, strong_runs=args.strong_runs)
    step = "Stage 1 + 2" if probs is not None else "Stage 1"
    print(f"wrote the {step} batches for {args.name} to {args.out}")
    if art.gated_clusters and probs is None:
        print("next: serve them with cre evaluate --one-batch, score the gated models' "
              "answers with cre qe-score, and run cre batches again with --probs")
    elif "strong_batch" in routing or not art.gated_clusters:
        print(f"routing file: {Path(args.out) / (args.name + '_routing.json')}")
        if "strong_batch" in routing:
            print(f"next: serve each strong batch with cre evaluate --one-batch "
                  f"--runs {routing.get('strong_runs') or routing['runs']}, then cre compose")


def cmd_stats(args: argparse.Namespace) -> None:
    from cre_router.captures import dataset_loader, load_capture
    from cre_router.stats import build_stats, load_clusters, load_pool

    pool = load_pool(args.pool)
    if args.dataset:
        source = dataset_loader(args.dataset)
        load = lambda tag: source(tag, require_cost=False)  # noqa: E731
    else:
        load = lambda tag: load_capture(tag, args.captures, require_cost=False)  # noqa: E731
    clusters = load_clusters(args.clusters) if args.clusters else None
    stats = build_stats(pool, load, clusters)
    if args.clusters:
        stats["clusters_from"] = str(args.clusters)
    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to replace it")
    out.write_text(json.dumps(stats, indent=1) + "\n")
    print(f"wrote {out}: {len(stats['models'])} models, clusters {stats['cluster_sizes']}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from cre_router.evaluate import (
        ONE_BATCH,
        cluster_sizes,
        evaluate_model,
        merge_model_into_stats,
        model_entry,
        save_raw_measurements,
    )

    if not args.stats_out and not getattr(args, "one_batch", False):
        raise SystemExit("--stats-out is required without --one-batch")
    task = TASKS[args.task]
    # The cap belongs to the task so every capture of a benchmark is capped
    # alike. One case defeats that: a model whose whole context is smaller than
    # the cap plus the prompt cannot be served at all, and Qwen3-8B on AIME is
    # exactly that, 40,960 tokens of context against a 40,960-token cap. Lower
    # it only for such a model, and only downwards, so a capture can never claim
    # more room than the task allows.
    if args.max_output_tokens is not None:
        if args.max_output_tokens > task.max_tokens:
            raise SystemExit(
                f"--max-output-tokens {args.max_output_tokens} exceeds the "
                f"{args.task} cap of {task.max_tokens}. The cap is the task's "
                f"definition and may only be lowered."
            )
        task = replace(task, max_tokens=args.max_output_tokens)

    dataset = _read_jsonl(Path(args.dataset))
    if args.limit is not None:
        dataset = dataset[: args.limit]
    if any("cluster" not in row for row in dataset):
        if not args.artifacts:
            raise SystemExit(
                "dataset rows lack a 'cluster' field; pass --artifacts to assign "
                "them via the fitted centroids"
            )
        _assign_clusters_into(dataset, args.artifacts, args.text_field)
    if getattr(args, "one_batch", False):
        dataset = one_batch_rows(dataset, args.shuffle)
    elif args.shuffle is not None:
        raise SystemExit("--shuffle orders a one-batch run; pass it with --one-batch")

    print(
        f"Evaluating {args.model} on {args.task}: {len(dataset)} queries across "
        f"{len(cluster_sizes(dataset))} clusters x {args.runs} run(s) via vLLM "
        f"benchmark at {args.host}:{args.port}"
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = args.model.replace("/", "_")
    stem = f"{args.task}_{safe_model}_{timestamp}"
    outcomes_path = Path(args.results_dir) / f"{stem}_outcomes.jsonl"
    generations_path = (
        Path(args.results_dir) / f"{stem}_generations.jsonl"
        if getattr(args, "save_generations", True)
        else None
    )
    # Derived from --results-dir rather than asked for separately, so a capture
    # cannot end up with measurements in one place and no per-request record
    # anywhere.
    detail_dir = (
        None if getattr(args, "no_detail", False)
        else (args.detail_dir or str(Path(args.results_dir) / "detail"))
    )
    for off, what in ((generations_path is None,
                       "generations: accuracy cannot be regraded after this run"),
                      (detail_dir is None,
                       "per-request detail: no per-question cost, so no paired "
                       "test and no interval")):
        if off:
            print(f"WARNING: not writing {what}")
    measurements = evaluate_model(
        dataset,
        model=args.model,
        task=task,
        host=args.host,
        port=args.port,
        runs=args.runs,
        max_concurrency=args.concurrency,
        base_seed=args.seed,
        workdir=Path(args.results_dir) / "splits",
        download_dir=args.download_dir,
        outcomes_out=outcomes_path,
        generations_out=generations_path,
        detail_dir=detail_dir,
        one_batch=getattr(args, "one_batch", False),
    )

    raw_path = Path(args.results_dir) / f"{stem}.jsonl"
    save_raw_measurements(measurements, raw_path)

    # Always printed, in a fixed shape, so a batch of runs can be checked with a
    # single grep instead of by opening each log.
    gen_n = (sum(1 for _ in open(generations_path))
             if generations_path and Path(generations_path).exists() else 0)
    det_n = (len(list(Path(detail_dir).glob("*.json")))
             if detail_dir and Path(detail_dir).exists() else 0)
    state = lambda n: f"OK ({n})" if n else "MISSING"  # noqa: E731
    print(f"\ncapture {stem}: generations {state(gen_n)}  detail {state(det_n)}")
    if not gen_n or not det_n:
        print("  this capture cannot support regrading or per-request cost. "
              "Re-run without --no-save-generations / --no-detail to keep them.")

    entry = model_entry(measurements, max_output_tokens=task.max_tokens)
    entry["one_batch"] = bool(getattr(args, "one_batch", False))
    sizes = ({ONE_BATCH: len(dataset)} if getattr(args, "one_batch", False)
             else cluster_sizes(dataset))
    if args.stats_out:
        merge_model_into_stats(args.stats_out, args.model, entry, sizes)

    print(f"\nPer-cluster results for {args.model}:")
    e2el = entry.get("cluster_e2el_ms", {})
    trunc = entry.get("cluster_truncated_frac", {})
    for c in sorted(entry["errors"]):
        line = (
            f"  C{c}: error {entry['errors'][c]:.3f}  "
            f"TPOT {entry['cluster_tpot_ms'][c]:.3f} ms"
        )
        if c in e2el:
            line += f"  E2EL {e2el[c]:.0f} ms"
        if c in trunc:
            line += f"  trunc {trunc[c]:.2f}"
        print(line)
    print(f"\nRaw measurements: {raw_path}")
    print(f"Per-question:     {outcomes_path}")
    if generations_path is not None:
        print(f"Generations:      {generations_path}")
    if args.stats_out:
        print(f"Updated stats:    {args.stats_out}")
    else:
        print(f"Next: cre stats --pool <pool spec> --captures {Path(args.results_dir).parent} "
              f"prices each cluster from this capture")


def one_batch_rows(dataset: list[dict], shuffle: int | None = None) -> list[dict]:
    """The rows of a one-batch run, in serving order.

    A file with no ``stage`` on any row is a measurement of the whole set, so every
    row becomes a Stage 1 request. ``shuffle`` reorders the rows with that seed,
    so the batch does not arrive grouped by cluster.
    """
    rows = [dict(r) for r in dataset]
    if all("stage" not in r for r in rows):
        for r in rows:
            r["stage"] = 1
    if shuffle is not None:
        import random

        random.Random(shuffle).shuffle(rows)
    return rows


def _assign_clusters_into(dataset: list[dict], artifacts_dir: str, text_field: str) -> None:
    from cre_router.artifacts import RouterArtifacts
    from cre_router.clustering import assign_clusters, embed

    artifacts = RouterArtifacts.load(artifacts_dir)
    if artifacts.centroids is None:
        raise SystemExit(f"{artifacts_dir} has no centroids.npy; run `cre cluster` first")
    embeddings = embed(
        [row[text_field] for row in dataset], model_name=artifacts.embedding_model
    )
    labels = assign_clusters(embeddings, artifacts.centroids)
    for row, label in zip(dataset, labels):
        row["cluster"] = int(label)


def cmd_qe_data(args: argparse.Namespace) -> None:
    from cre_router.qe.data import build

    sizes = build(args.train, args.test, args.out, task=args.task)
    print(f"Wrote {args.out}/train.jsonl ({sizes['train']})"
          + (f" and test.jsonl ({sizes['test']})" if "test" in sizes else ""))
    print(f"Next: cre qe-train --dataset {args.out} --output-dir <checkpoint dir>")


def cmd_qe_train(args: argparse.Namespace, extra: list[str]) -> None:
    from cre_router.qe.train import main as qe_train_main

    qe_train_main(extra)


def cmd_qe_score(args: argparse.Namespace) -> None:
    from cre_router.qe import QEClassifier
    from cre_router.qe.score import read_generations, score_generations, write_scores

    if Path(args.out).exists():
        raise SystemExit(f"{args.out} exists")
    generations = read_generations(args.generations)
    if not generations:
        raise SystemExit("no generations to score")
    classifier = QEClassifier(model_name=args.classifier, subfolder=args.subfolder or "",
                              base_tokenizer=args.base_tokenizer, max_length=args.max_length)
    try:
        rows = score_generations(generations, classifier, task=args.task, batch_size=args.batch_size)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    write_scores(rows, args.out)
    print(f"Wrote {len(rows)} accept probabilities to {args.out}")
    print(f"Next: cre batches ... --probs {args.out}")


def cmd_qe_cascade(args: argparse.Namespace) -> None:
    from cre_router.qe import QEClassifier
    from cre_router.qe.cascade import (
        compose_cascade,
        run_qe,
        strong_correct_by_qid,
    )

    generations = _read_jsonl(Path(args.generations))
    if args.clusters:
        keep = set(args.clusters.split(","))
        generations = [g for g in generations if str(g["cluster"]) in keep]
    if not generations:
        raise SystemExit("no generations to score (check --generations and --clusters)")
    strong = strong_correct_by_qid(_read_jsonl(Path(args.strong_outcomes)))

    classifier = QEClassifier(
        model_name=args.classifier,
        subfolder=args.subfolder or "",
        base_tokenizer=args.base_tokenizer,
        accept_threshold=args.accept_threshold,
        max_length=args.max_length,
    )
    escalate = run_qe(classifier, generations, batch_size=args.batch_size)
    report = compose_cascade(generations, escalate, strong)

    print(f"QE cascade over {len(generations)} generations, escalating to {args.strong_model}:")
    for cluster in sorted(report):
        r = report[cluster]
        print(
            f"  C{cluster} (n={r['n']}): cascade acc {r['cascade_accuracy']:.3f}, "
            f"escalate {r['escalations']:g}/run"
        )


def cmd_serve(args: argparse.Namespace) -> None:
    from cre_router.server.app import serve

    serve(args.config, host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="cre", description="Cluster, Route, Escalate: cost-aware LLM routing.",
        epilog="End to end: cluster -> evaluate --one-batch (per model) -> stats -> fit -> "
               "qe-data -> qe-train -> serve. Measuring a routing: batches -> evaluate "
               "--one-batch -> qe-score -> batches --probs -> evaluate --one-batch --runs 1 "
               "-> compose. Offline, from the released captures: stats -> fit -> compose.")
    parser.add_argument("--version", action="version", version=f"cre {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name: str, help: str, **kw) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help, description=help,
                              formatter_class=HelpFormatter, **kw)

    p = command("cluster", "fit k-means centroids over training queries")
    p.add_argument("--input", required=True, help="JSONL file of training queries")
    p.add_argument("--text-field", default="prompt", help="JSONL field to embed")
    p.add_argument("--embeddings-field", default=None,
                   help="cluster precomputed embeddings from this field instead of re-embedding "
                        "(reproduction aid; e.g. the released datasets' 'embeddings' column)")
    p.add_argument("--output", required=True, help="artifacts directory")
    p.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL,
                   help="sentence-transformers model that embeds the queries")
    p.add_argument("--k", type=int, default=None, help="force k instead of Silhouette selection")
    p.add_argument("--k-min", type=int, default=2, help="smallest k Silhouette selection tries")
    p.add_argument("--k-max", type=int, default=9, help="largest k Silhouette selection tries, inclusive")
    p.add_argument("--seed", type=int, default=0, help="k-means seed")
    p.set_defaults(func=cmd_cluster)

    p = command(
        "evaluate",
        "serve one model through vLLM's benchmark and capture its graded answers and "
        "per-request latency; with --one-batch the whole file is one batch, as deployed "
        "(requires [eval] + a running vLLM server, started with --no-enable-prefix-caching)",
    )
    p.add_argument("--task", required=True, choices=sorted(TASKS),
                   help="dataset task")
    p.add_argument("--model", required=True, help="served model name (stats key and vLLM model id)")
    p.add_argument("--dataset", required=True, help="JSONL with prompt, answer[, cluster]")
    p.add_argument("--stats-out", default=None,
                   help="stats JSON to create/update; required without --one-batch. A one-batch "
                        "run is priced per cluster by cre stats from its capture instead")
    p.add_argument("--host", default="127.0.0.1", help="running vLLM server host")
    p.add_argument("--port", type=int, default=8000, help="running vLLM server port")
    p.add_argument("--artifacts", default=None, help="artifacts dir for cluster assignment if dataset lacks 'cluster'")
    p.add_argument("--text-field", default="prompt", help="field to embed for cluster assignment")
    p.add_argument("--runs", type=int, default=5, help="inference repetitions to average")
    p.add_argument("--limit", type=int, default=None, help="only evaluate the first N queries (for quick smoke tests)")
    p.add_argument("--concurrency", type=int, default=32, help="vLLM benchmark max concurrency")
    p.add_argument(
        "--one-batch", action="store_true",
        help="serve every row as ONE batch, in file order, instead of one batch per "
             "cluster: a model's whole routed traffic, Stage 1 clusters and escalations "
             "together, as deployed. Rows need their true cluster (or --artifacts), and "
             "a stage (1 or 2) and, for stage 2, eff_run, as cre batches writes them; a "
             "file with no stage is served as Stage 1. All three are kept in the "
             "generations")
    p.add_argument(
        "--shuffle", type=int, default=None, metavar="SEED",
        help="with --one-batch, shuffle the rows with this seed before serving, so the "
             "batch does not arrive ordered by cluster; give every model the same seed")
    p.add_argument(
        "--max-output-tokens", type=int, default=None,
        help="lower the task's output cap for this run, for a model whose context "
             "cannot hold the task cap plus the prompt. May only be lowered. The "
             "stats file records the cap, since captures at different caps are "
             "not comparable")
    p.add_argument("--seed", type=int, default=0, help="base seed; run r uses seed+r")
    p.add_argument("--download-dir", default=None, help="vLLM model download/cache directory")
    p.add_argument("--results-dir", default="results", help="where to write raw measurements and cluster splits")
    # Both default ON. Opting out is cheap to regret and expensive to undo: the
    # run still exits 0 and still writes a stats file, but its accuracy can never
    # be recomputed and its cost can never be resolved below the cluster mean, so
    # recovering either means paying for the GPU time again. The files can be
    # deleted at any point; the measurement cannot be recreated.
    p.add_argument(
        "--detail-dir",
        default=None,
        help="directory for the vLLM benchmark's per-request record (ttfts, itls, "
             "output_lens). vLLM writes no per-request E2EL, so derive it as "
             "ttft + sum(itls). Defaults to <results-dir>/detail; this is the "
             "only source of per-question cost, so without it no paired test or "
             "interval is possible",
    )
    p.add_argument(
        "--no-detail",
        action="store_true",
        help="skip the per-request record. Metrics-only runs (smoke tests, "
             "throughput probes) are the case for this; anything whose numbers "
             "are reported should keep it",
    )
    p.add_argument(
        "--save-generations",
        dest="save_generations",
        action="store_true",
        default=True,
        help="write per-question full_output + num_tokens; on by default, and "
             "the only thing that makes a score re-gradable later",
    )
    p.add_argument(
        "--no-save-generations",
        dest="save_generations",
        action="store_false",
        help="skip the per-question text. The accuracy of such a run can never "
             "be recomputed, only trusted as graded on the day",
    )
    p.set_defaults(func=cmd_evaluate)

    p = command("fit", "compute the routing table and lambda* from model stats")
    p.add_argument("--stats", required=True, help="JSON stats file (see configs/)")
    budget = p.add_mutually_exclusive_group(required=True)
    budget.add_argument("--budget", type=float,
                        help="cost budget B in ms, in the units of --cost-metric")
    budget.add_argument("--rule", type=_rule, metavar="{cpt<x>,lambda0}",
                        help="set the budget by a rule on the training sweep instead of --budget. "
                             "'cpt<x>', for any 0 < x <= 100 (e.g. cpt50, cpt80, cpt90, cpt92.5): the "
                             "cheapest routing that recovers x%% of the training-accuracy gap between "
                             "the cheapest Pareto model and the most accurate one, each serving every "
                             "cluster (RouteLLM's call-performance threshold, CPT). 'lambda0': the "
                             "routing at lambda = 0, the most accurate the sweep reaches. The budget is "
                             "that routing's training cost; the Stage 2 target of the routing is printed "
                             "too, for --escalate-to of the k = 1 ablation")
    p.add_argument("--error-tol", type=float, default=None,
                   help="within one cluster, models whose error is within this of the "
                        "best are tied and the cheaper is chosen; default reads 'error_tol' "
                        "from --stats (0.001 if absent). Pass 0 for an exact comparison.")
    p.add_argument("--crossover-tol", default="0",
                   help="largest gap between two clusters' switching points (lambda "
                        "crossovers) treated as a tie; for a tie the fit also considers the "
                        "routing that switches the clusters in the other order. A number, or "
                        "'auto' to tie every gap below twice its standard error (default: "
                        "0, off)")
    p.add_argument(
        "--cost-conditioning", choices=COST_CONDITIONING, default=DEFAULT_COST_CONDITIONING,
        help="whether the cost term prices a model or a (model, cluster) pair: 'model' "
             "prices one cost per model; 'cluster' prices each cluster on its own "
             "measurement and needs per-cluster costs",
    )
    p.add_argument("--cost-metric", choices=("tpot", "e2el"), default="tpot",
                   help="measurement used as Cost: 'tpot' or 'e2el' "
                        "end-to-end request latency, "
                        "needed when pool members differ in output length rather "
                        "than decode speed, such as a thinking/non-thinking pair")
    p.add_argument("--escalate-to", default=None,
                   help="Stage 2 escalation target; default is the most accurate model "
                        "the routing uses. Needed when the routing uses one model only")
    p.add_argument("--selection", choices=("sweep", "exhaustive"), default="sweep",
                   help="how the routing is chosen under the budget: 'sweep' takes the "
                        "most accurate routing region of the lambda sweep (Eq. 4); "
                        "'exhaustive' searches every assignment of a model to each "
                        "cluster and can spend budget the sweep leaves unused "
                        "(default: sweep)")
    p.add_argument("--output", default=None, help="artifacts directory to update")
    p.set_defaults(func=cmd_fit)

    p = command("qe-data", "build a gated model's estimator training data from its graded answers")
    p.add_argument("--train", nargs="+", required=True,
                   help="the gated model's *_generations.jsonl on the training questions")
    p.add_argument("--test", nargs="+", default=None,
                   help="optional: the gated model's *_generations.jsonl on held-out questions, "
                        "for cre qe-eval; cre qe-train reads only the training split")
    p.add_argument("--out", required=True, help="directory for train.jsonl (and test.jsonl)")
    p.add_argument("--task", choices=sorted(TASKS), default=None,
                   help="regrade every answer from full_output with this task's grader; "
                        "without it the stored verdict is copied")
    p.set_defaults(func=cmd_qe_data)

    p = command("stats", "build the per-cluster stats file cre fit reads, from saved captures")
    p.add_argument("--pool", required=True, help="pool spec JSON (see configs/pools/)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--captures", help="directory of raw captures, as cre evaluate saves them")
    src.add_argument("--dataset", help="download of the released captures dataset "
                                       "(needs the data extra)")
    p.add_argument("--clusters", default=None,
                   help="JSONL of the questions with a cluster on each row: price the "
                        "captures under this clustering instead of the one they were "
                        "served with (one-batch captures only), e.g. k = 1 or k = 2")
    p.add_argument("--out", required=True, help="stats JSON to write")
    p.add_argument("--overwrite", action="store_true", help="replace --out if it exists")
    p.set_defaults(func=cmd_stats)

    p = command("batches", "write the one-batch-per-model batches that serve a fitted routing")
    p.add_argument("--router", required=True, help="artifacts directory written by cre fit --output")
    p.add_argument("--dataset", action="append", required=True, metavar="MODEL=PATH",
                   help="the questions as MODEL is prompted, with their clusters; once per "
                        "model the routing uses")
    p.add_argument("--prefix", required=True, help="tag prefix, e.g. cvb")
    p.add_argument("--name", required=True, help="routing name in the tags, e.g. tm1x_tpot20")
    p.add_argument("--out", required=True, help="directory for the batches and manifests")
    p.add_argument("--probs", action="append", default=None,
                   help="accept probabilities for the gated models' Stage 1 answers: "
                        "writes the strong model's Stage 1 + 2 batches; once per gated "
                        "model when several are gated")
    p.add_argument("--stage1-tag", action="append", default=None, metavar="MODEL=TAG",
                   help="a Stage 1 capture served already, once per model; then only the "
                        "strong model's batches and the routing spec are written")
    p.add_argument("--strong-runs", type=int, default=1,
                   help="times each strong batch is served, recorded in the routing spec: 1 "
                        "serves strong batch r once and pairs it with efficient run r; "
                        "--runs serves every strong batch as often as the efficient models")
    p.add_argument("--probs-source", default=None, help="source_file within a parquet --probs")
    p.add_argument("--tau", type=float, default=0.5, help="escalate unless p_accept > 0.5 and p_accept >= tau, the serving classifier's rule (default 0.5)")
    p.add_argument("--runs", type=int, default=5, help="efficient-model runs, one strong batch each")
    p.add_argument("--seed", type=int, default=0, help="row order within each batch")
    p.set_defaults(func=cmd_batches)

    p = command(
        "compose",
        "measure a routing's Stage 1 and Stage 1 + 2 accuracy, TPOT and E2EL on the "
        "batches that were served",
    )
    p.add_argument("--routing", required=True, help="routing JSON (see configs/routings/)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--captures", help="directory of raw captures, as cre evaluate saves them")
    src.add_argument("--dataset", help="download of the released captures dataset "
                                       "(needs the data extra)")
    p.add_argument("--probs", action="append", default=None,
                   help="accept probabilities: a JSONL dump, or the scores dataset's parquet; "
                        "needed only when the routing gates a cluster; once per gated model "
                        "when several are gated")
    p.add_argument("--probs-source", help="with a parquet --probs, the source_file to use; "
                                          "by default the routing's probs_sources, when it lists them")
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    p.set_defaults(func=cmd_compose)

    p = sub.add_parser(
        "qe-train",
        help="fine-tune the QE classifier (requires [qe]; see cre qe-train --help)",
        add_help=False,
    )

    p = sub.add_parser(
        "qe-eval",
        help="evaluate a trained QE classifier on a split (requires [qe]; see cre qe-eval --help)",
        add_help=False,
    )

    p = command("qe-score", "accept probabilities for a gated model's answers, as cre batches "
                            "--probs and cre compose --probs read them (requires [qe])")
    p.add_argument("--classifier", required=True, help="the gated model's estimator: a Hub id or a folder")
    p.add_argument("--subfolder", default=None,
                   help="one estimator inside a repository that holds several, e.g. tm1x_e2b "
                        "in ymoslem/cre-router-estimators-cv")
    p.add_argument("--generations", nargs="+", required=True,
                   help="the gated model's *_generations.jsonl from cre evaluate, every run")
    p.add_argument("--out", required=True, help="JSONL to write, one row per answer")
    p.add_argument("--task", choices=sorted(TASKS), default=None,
                   help="regrade every answer from full_output with this task's grader")
    p.add_argument("--base-tokenizer", default=None,
                   help="defaults to the checkpoint's own tokenizer")
    p.add_argument("--max-length", type=int, default=4096,
                   help="the estimator's training length: 4096 for AIME and TeleMath, 512 for TeleQnA")
    p.add_argument("--batch-size", type=int, default=32, help="classifier batch size")
    p.set_defaults(func=cmd_qe_score)

    p = command(
        "qe-cascade",
        "run the QE classifier over an efficient model's generations and "
        "compose per-cluster cascade accuracy + escalation counts (requires [qe])",
    )
    p.add_argument("--classifier", required=True, help="trained QE checkpoint")
    p.add_argument("--subfolder", default=None, help="one estimator inside a repository that holds several")
    p.add_argument("--generations", required=True,
                   help="efficient model's *_generations.jsonl (qid, cluster, run, correct, full_output, num_tokens)")
    p.add_argument("--strong-outcomes", required=True,
                   help="strong model's *_outcomes.jsonl or *_generations.jsonl (qid, correct)")
    p.add_argument("--strong-model", required=True, help="strong model name recorded in the escalations")
    p.add_argument("--clusters", default=None, help="comma-separated clusters to cascade (default: all present)")
    p.add_argument("--base-tokenizer", default=None,
                   help="defaults to the checkpoint itself, which ships its own tokenizer; "
                        "give a base model id only for a checkpoint saved without one")
    p.add_argument("--max-length", type=int, default=4096, help="4096 for long reasoning, 512 for short MCQ")
    p.add_argument("--accept-threshold", type=float, default=0.5,
                   help="escalate when the accept probability is below this")
    p.add_argument("--batch-size", type=int, default=32, help="classifier batch size")
    p.set_defaults(func=cmd_qe_cascade)

    p = command("serve", "run the cascade router (requires [serve])")
    p.add_argument("--config", required=True, help="YAML serving config")
    p.add_argument("--host", default="0.0.0.0", help="address to listen on")
    p.add_argument("--port", type=int, default=4000, help="port to listen on")
    p.set_defaults(func=cmd_serve)

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "qe-train":
        from cre_router.qe.train import main as qe_train_main

        qe_train_main(argv[1:])
        return
    if argv and argv[0] == "qe-eval":
        from cre_router.qe.evaluate import main as qe_eval_main

        qe_eval_main(argv[1:])
        return

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
