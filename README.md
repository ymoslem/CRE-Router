# CRE-Router

[![arXiv](https://img.shields.io/badge/arXiv-2606.27457-b31b1b.svg?labelColor=3C3F42)](https://arxiv.org/abs/2606.27457)
[![PyPI](https://img.shields.io/pypi/v/cre-router.svg?labelColor=3C3F42)](https://pypi.org/project/cre-router/)
[![release](https://img.shields.io/github/v/release/ymoslem/CRE-Router?labelColor=3C3F42)](https://github.com/ymoslem/CRE-Router/releases/latest)
[![tests](https://github.com/ymoslem/CRE-Router/actions/workflows/tests.yml/badge.svg)](https://github.com/ymoslem/CRE-Router/actions/workflows/tests.yml)

Implementation of the paper, [**Cluster, Route, Escalate: Latency-Aware LLM Routing and Cascading on Self-Hosted Hardware**](https://arxiv.org/abs/2606.27457).


## System overview

Production deployment of large language models forces a trade-off between
accuracy and cost. CRE-Router framework routes each query to the most
cost-effective model in a pool, then escalates low-quality outputs to a
stronger model:

- **Stage 1 (clustering-based routing).** Queries are embedded and
  clustered offline; each cluster is assigned to the model minimizing
  `Error(m, c) + lambda * Cost_norm(m)`, where `lambda` ($\lambda$, the cost weight) is
  tuned once to `lambda*` ($\lambda^{\ast}$) to satisfy a latency budget (TPOT or E2EL).
- **Stage 2 (quality-estimation cascade).** A lightweight classifier
  inspects each efficient-model output and escalates low-quality answers to
  a stronger model. `cre fit` plans this stage from the routing: the target is
  the most accurate model the routing uses, every cluster served by a cheaper
  model is gated, and each gated model gets its own classifier.

Both stages train only on task-correctness labels obtainable from standard
benchmark evaluation; no extra annotation is required.

### Choosing the cost metric

Stage 1 scores each model with `Error(m, c) + lambda * Cost_norm(m)`, where `Cost` is
either time per output token (`--cost-metric tpot`, the default) or end-to-end
request latency (`--cost-metric e2el`).

TPOT and E2EL rank the models the same way while pool members emit similar
numbers of tokens, and diverge as soon as they do not. A reasoning model and a non-reasoning one can differ by less
than a millisecond in TPOT while differing several-fold in E2EL, because
`E2EL = TTFT + TPOT * L` and TPOT divides the output length `L` out. Use E2EL
whenever the pool mixes thinking and non-thinking members, or verbose and brief
ones.

<p align="center"><img src="img/system.svg" alt="Two-stage cascaded routing system" width="760"></p>

## Pipeline

The full workflow is driven by the `cre` CLI, one command per step:

`cre cluster` → `cre evaluate --one-batch` → `cre stats` → `cre fit` → `cre qe-data` → `cre qe-train` → `cre serve`

Serving (`cre serve`) switches between the live vLLM backends through [LiteLLM](https://github.com/BerriAI/litellm).
Four commands measure a fitted routing before it is deployed (see
[Serving a routing on held-out questions](#serving-a-routing-on-held-out-questions)).
`cre batches` writes the batches that serve a routing, each model receiving
exactly its routed traffic as one batch.
`cre qe-score` scores a gated model's answers with its estimator.
`cre compose` measures the routing's Stage 1 and Stage 1 + 2 accuracy, TPOT and
E2EL on the batches that were served, with no GPU; the paper's numbers come from it.
`cre qe-cascade` replays an estimator over saved answers, as a quick check
before serving.

The main commands and options are summarized in the following table. For full
flags for any command, run:

```bash
cre <command> --help
```

| Command | What it does | Input | Output | Key options |
|---|---|---|---|---|
| `cre cluster` | Embeds training queries and fits k-means centroids (k chosen by Silhouette) | JSONL of training queries | `centroids.npy` and `router.json`; `train_assignments.jsonl` | `--k`, `--embedding-model` |
| `cre evaluate` | Serves a model through vLLM's benchmark and grades its answers. With `--one-batch` the whole file is one batch, as a deployed model receives it; this is the slowest step, and it runs once per model | dataset JSONL with clusters (or fitted centroids), a running vLLM server | a capture directory: answers, per-request latency, batch means | `--one-batch`, `--shuffle`, `--runs`, `--results-dir` |
| `cre fit` | Pareto-prunes the pool, sweeps $\lambda$, selects $\lambda^{\ast}$ under the cost budget, and plans Stage 2: the escalation target and the clusters to gate | stats JSON, budget B or a rule point | routing table, $\lambda^{\ast}$ and the Stage 2 plan in `router.json`; prints which estimators to train next | `--budget` or `--rule` (one required), `--cost-metric`, `--error-tol`, `--escalate-to`, `--selection`, `--output` |
| `cre qe-data` | Builds a gated model's estimator training data from its training answers | the gated model's `*_generations.jsonl` | `train.jsonl` for `cre qe-train` | `--train`, `--task`, `--out` |
| `cre qe-train` | Fine-tunes ModernBERT-base as the accept/escalate classifier; 5-fold cross-validation by question chooses the epoch count, and no test answer is read | a `cre qe-data` folder, or a Hub dataset | classifier checkpoint, `cv.json`, out-of-fold scores | `--dataset`, `--dataset-config`, `--max-length`, `--grad-accum` |
| `cre qe-score` | Scores a gated model's answers with its estimator | the classifier, the gated model's `*_generations.jsonl` | accept probabilities, one row per answer, for `cre batches` and `cre compose` | `--classifier`, `--subfolder`, `--generations`, `--out` |
| `cre qe-cascade` | Replays an estimator over saved answers, composing per-cluster cascade accuracy and escalation counts | generations JSONL, the strong model's outcomes, a classifier | per-cluster cascade accuracy and escalations per run | `--clusters`, `--accept-threshold` |
| `cre stats` | Rebuilds per-cluster stats from saved captures, regrading every answer; prices a one-batch capture under any clustering of its questions | pool spec, captures directory or the released captures dataset | stats JSON for `cre fit` | `--pool`, `--captures`, `--dataset`, `--clusters` |
| `cre batches` | Writes one batch per model holding exactly its routed traffic, then the strong model's batches with each run's escalations, and the routing spec `cre compose` reads | `router.json` from `cre fit`, each model's questions, accept probabilities | batch JSONL files, manifests with SHA-256, routing spec | `--router`, `--dataset`, `--prefix`, `--name`, `--probs` |
| `cre compose` | Measures a routing's Stage 1 and Stage 1 + 2 accuracy, TPOT and E2EL from the batches that served it | routing spec, captures, accept probabilities | accuracy, TPOT, E2EL, escalations per run | `--routing`, `--dataset`, `--probs`, `--json` |
| `cre serve` | Runs the live router: sends each incoming query to its cluster's assigned model, and escalates weak answers to a stronger model | serving config, running backends | live HTTP router on port 4000 | `--config`, `--port` |

## Installation

From PyPI:

```bash
pip install "cre-router[full]"
```

From source, for changes not yet released:

```bash
pip install "cre-router[full] @ git+https://github.com/ymoslem/CRE-Router.git@main"
```

From a clone, to edit the code or to use the files in `configs/` and `data/`,
which the wheel does not include:

```bash
git clone https://github.com/ymoslem/CRE-Router.git
cd CRE-Router
pip install -e ".[full]"
```

`full` installs the whole pipeline on one machine. For a narrower install, pick
from the extras below.

| Extra | Adds | For |
|---|---|---|
| (core) | numpy, scikit-learn, sentence-transformers, pyyaml, anyio | `cre cluster`, `cre fit`; always installed |
| `data` | + pyarrow, datasets | `cre stats`, `cre compose` on the released datasets; `data/download.py` |
| `serve` | + litellm, fastapi, uvicorn, httpx, torch, transformers | `cre serve`, the Stage 1 + Stage 2 cascade router (loads ModernBERT in-process) |
| `qe` | + torch, transformers, datasets, accelerate | `cre qe-train`, `cre qe-score`, `cre qe-eval`, `cre qe-cascade` |
| `eval` | + vllm | `cre evaluate`; also provides `vllm serve` for backends |
| `full` | data + qe + serve + eval | the whole pipeline on one machine |

The vLLM backends the router talks to are separate processes started with
`vllm serve <model>` (cf.
[Quickstart: serve CRE-Router](#quickstart-serve-cre-router-gpu-required)); a
`serve`-only host still needs vLLM installed wherever those backends run.

Efficient QE training also needs [FlashAttention](https://github.com/Dao-AILab/flash-attention)
(`flash-attn`), installed as a second step once torch is already present
(e.g. after `pip install "cre-router[qe]"`):

```bash
pip install flash-attn --no-build-isolation
```

(the paper used `flash-attn==2.8.3`). The flag matters: without it, pip's
isolated build environment can't see your installed torch/CUDA, so the build
targets the wrong version. Without flash-attn at all, pass
`cre qe-train --attn-implementation sdpa` to fall back.

## Quickstart: routing table (no GPU)

A standalone, zero-setup demo of the routing math itself, no serving and no
GPU involved. It fits a routing table and $\lambda^{\ast}$ directly from the
checked-in stats, so you can see how Stage 1 decides which model handles which
cluster before setting up any backends.
It is *not* a prerequisite for the end-to-end GPU-based serving,
which fits its own routing table as one of its steps (cf.
[Quickstart: serve CRE-Router](#quickstart-serve-cre-router-gpu-required)).
The per-cluster
stats measured in the paper are checked in under
[`configs/`](configs), so the routing table and budgeted $\lambda^{\ast}$ reproduce
without any GPU:

```bash
cre fit --stats configs/aime_stats_1xA100_wholetrain_Nov2026.json --rule cpt50
```

`--rule` sets the budget from the training sweep: `--rule cpt50` takes the
cheapest routing that recovers 50% of the accuracy gap between the cheapest and
the most accurate model (any share works, e.g. `cpt80` or `cpt90`), and
`--rule lambda0` the most accurate routing the sweep reaches. `--budget` sets a
budget in milliseconds instead, in the units of the cost term.

This prints the Pareto analysis, the $\lambda$ sweep (routing regions), and the
$\lambda^{\ast}$ selection. Regenerating the stats from scratch instead, by clustering
and measuring each model yourself, needs a GPU: see
[Measuring your own pool](#measuring-your-own-pool-gpu-required) below.

## Measuring your own pool (GPU required)

The section above reproduces a routing table from stats checked into the repo,
and the one below serves a router built from one. This is the step that produces
those stats in the first place: every model in the pool serves the whole
training set as one batch, the load it carries once deployed, and is then priced
per cluster. It is the experiments path, and the slowest part of the pipeline.

Each model is measured while a vLLM server is serving it. Start the server in
its own terminal, since it keeps running, with prefix caching off: every run
resends the same prompts, so with caching on, runs after the first skip their
prefill and the measured cost comes out lower.

```bash
vllm serve WeiboAI/VibeThinker-1.5B --port 8000 --max-model-len 42000 --no-enable-prefix-caching
```

Then, in another terminal:

```bash
# 0. fetch the training split
python data/download.py --dataset ymoslem/AIME-clustered --split train --output data/aime_train.jsonl

# 1. cluster the training queries; --embeddings-field reuses the released
#    embeddings, so the centroids reproduce the dataset's cluster column
cre cluster --input data/aime_train.jsonl --embeddings-field embeddings --output artifacts/aime

# 2. measure the served model: the whole training set as one batch, five runs
#    (repeat per model, restarting the server for each, with the same --shuffle seed)
cre evaluate --one-batch --shuffle 0 --task aime --model WeiboAI/VibeThinker-1.5B \
    --dataset data/aime_train.jsonl --artifacts artifacts/aime --runs 5 \
    --results-dir captures/results_aime_vibe_WeiboAI_VibeThinker-1.5B

# 3. price each cluster from the captures; the pool spec maps each model to its
#    capture tag, here aime_vibe (see configs/pools/ for the format)
cre stats --pool pool.json --captures captures --out configs/aime_stats.json

# 4. compute the routing table, lambda* and the Stage 2 plan; it prints the
#    escalation target and each gated model, which needs an estimator
cre fit --stats configs/aime_stats.json --rule cpt50 --output artifacts/aime

# 5. for each gated model, build its estimator data from the answers step 2 saved
cre qe-data --task aime --out data/qe-vibethinker \
    --train captures/results_aime_vibe_WeiboAI_VibeThinker-1.5B/*_generations.jsonl

# 6. train that estimator; 5-fold cross-validation, with every answer to one
#    question in the same fold, chooses the number of epochs, and the final model
#    then trains on every answer
cre qe-train --dataset data/qe-vibethinker --output-dir qe-vibethinker
```

Each checkpoint from step 6 goes under `qe.classifiers` in the serving config,
keyed by its gated model (see the next section).

A capture is the directory `results_<tag>_<model id with / as _>` that step 2
writes, and a pool spec names each model's capture by its tag. `--artifacts`
gives each question its cluster from the fitted centroids when the file has no
`cluster` column of its own; the released datasets carry one. The answers
the run saves are what Stage 2 trains on, and they let every score be graded
again later. [REPRODUCE.md](REPRODUCE.md) carries the full worked sequence for
the paper's pools.

### Serving a routing on held-out questions

A fitted routing is measured as it would be deployed: every model receives
exactly the questions routed to it, as one batch, and the strong model then
receives its own clusters together with each run's escalations. The sequence
below serves a routing on held-out questions and measures both stages:

```bash
# 1. the Stage 1 batches: one per model, exactly its routed clusters
cre batches --router artifacts/aime --dataset MODEL=test.jsonl ... \
    --prefix p --name rt --out batches/
# 2. serve each with cre evaluate --one-batch --runs 5, then score the gated model's answers
cre qe-score --classifier qe-vibethinker --task aime \
    --generations <its Stage 1 *_generations.jsonl> --out scores.jsonl
# 3. the strong model's batches: its own clusters plus each run's escalations
cre batches --router artifacts/aime --dataset MODEL=test.jsonl ... \
    --prefix p --name rt --out batches/ --probs scores.jsonl
# 4. serve each strong batch once (cre evaluate --one-batch --runs 1), then measure
cre compose --routing batches/rt_routing.json --captures captures --probs scores.jsonl
```

Each batch `batches/<tag>.jsonl` is served with
`--results-dir captures/results_<tag>_<model id with / as _>`, so `cre compose`
finds it by its tag. Strong batch `r` holds run `r`'s escalations and is served
once, so each Stage 1 + 2 run pairs one efficient run with its own escalations.

### Near-ties

`cre fit` lists, under "Near-ties", any routing decision the training data
cannot resolve. Two options control how such ties are handled.

| Option | Compares | On a tie | Default |
| --- | --- | --- | --- |
| `--error-tol` | two models within one cluster, also in Pareto pruning | the cheaper model is chosen | `0.001`, unless the stats file sets `"error_tol"` |
| `--crossover-tol` | the switching points of two clusters | the routing that switches the clusters in the other order is also considered, and the budget picks between them | `0` (off) |

`--crossover-tol` takes a number, the largest gap between two clusters' lambda
crossovers treated as a tie, or `auto`, which ties every gap below twice its
standard error. When the selected routing comes from a tie, no lambda reaches
it, and `lambda*` is reported as none. Pass `--error-tol 0` for an exact
comparison within clusters.

```bash
cre fit --stats configs/teleqna_stats_1xA100_wholetrain_Nov2026.json --rule cpt50 --crossover-tol auto
```

## Quickstart: serve CRE-Router (GPU required)

This walks through standing up the live router end to end, using the paper's
AIME pool as a concrete, runnable example. Swap in your own models, dataset,
and config the same way once you see the shape of it.

1. Start one vLLM server per pool model. `--max-model-len` must cover input +
   the task's generation length (40,960 for AIME), or long outputs truncate:

   ```bash
   vllm serve WeiboAI/VibeThinker-1.5B --port 8001 --max-model-len 42000
   vllm serve Qwen/Qwen3-30B-A3B-Thinking-2507-FP8 --port 8002 --max-model-len 42000
   ```

2. Cluster the training queries and write the routing table into an artifacts
   directory.
   Reusing the checked-in stats skips the GPU measurement step:

   ```bash
   python data/download.py --dataset ymoslem/AIME-clustered --split train --output data/aime_train.jsonl
   cre cluster --input data/aime_train.jsonl --embeddings-field embeddings --output artifacts/aime
   cre fit --stats configs/aime_stats_1xA100_wholetrain_Nov2026.json --rule cpt50 --output artifacts/aime
   ```

3. Write a serving config. It carries only deployment wiring, the model pool
   (each model's endpoint) and the QE classifier checkpoints. The routing
   table, $\lambda^{\ast}$, the escalation target and the gated clusters are read from
   the artifacts, never set by hand. Point
   [`example_config_aime24.yaml`](src/cre_router/server/example_config_aime24.yaml)
   at your backends and serve:

   ```bash
   cre serve --config example_config_aime24.yaml
   ```

   TeleQnA and TeleMath configs,
   [`example_config_teleqna.yaml`](src/cre_router/server/example_config_teleqna.yaml)
   and [`example_config_telemath.yaml`](src/cre_router/server/example_config_telemath.yaml)
   (the E2EL cost term), are also provided, and
   [`example_config_telemath_tpot.yaml`](src/cre_router/server/example_config_telemath_tpot.yaml)
   serves the TeleMath routing under the TPOT cost term. Each config's header gives
   the `cre fit` command that writes its routing. A model's `params` in the config
   are laid over each request sent to it, which is how a config sets the paper's
   sampling and turns Gemma 4's reasoning on or off. An estimator is read from
   `checkpoint`, a Hub repository or local folder, and `subfolder` names one
   estimator inside a repository that holds several, such as
   [`ymoslem/cre-router-estimators-cv`](https://huggingface.co/ymoslem/cre-router-estimators-cv).

4. Send a standard chat-completions request to the router on port 4000, not to
   a vLLM backend. The endpoint is OpenAI-compatible, so an existing client
   only needs its base URL changed. No `model` field is needed: choosing the
   model per query is what the router does.

   ```bash
   curl http://localhost:4000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"messages": [{"role": "user", "content": "..."}]}'
   ```

   Routing decisions are returned as `x-cre-cluster`, `x-cre-stage1-model`,
   `x-cre-final-model`, `x-cre-escalated`, and `x-cre-path` response headers.
   Streaming is not supported: Stage 2 must inspect the complete response before
   deciding whether to escalate it.

5. Monitor the deployment. `GET /health` and `GET /v1/models` are also served.
   `GET /stats` returns live tallies (total requests,
   escalation rate, and counts per cluster, per final model, and per
   escalation path). Setting `decision_log: <path>` in the config also appends
   one JSON record per request to that file. Both are designed to add no
   latency to requests: `/stats` is in-memory counters, and the decision log
   is written by a background task fed through a non-blocking queue.

## Supported models and datasets

**Models.** Any model you can serve behind a chat-completions HTTP endpoint
(the paper uses vLLM). The pool is arbitrary and can mix sizes and families;
routing, Pareto pruning, and the Stage 2 plan adapt to whatever pool you
measure. The paper's pools are Qwen 3 / Qwen 3.5, Gemma 4, and VibeThinker
(see [REPRODUCE.md](REPRODUCE.md)).

**Datasets.** `cre evaluate` ships tasks for three benchmarks: `aime` and
`telemath` (numeric answers) and `teleqna` (multiple choice), each defining an
answer parser and sampling preset. A benchmark may also ship variants for a
model's thinking and non-thinking modes, differing in sampling and in whether the
prompt is pre-rendered.

`max output tokens` is fixed by the task, not by the caller, so every capture of
a benchmark is capped identically however it was launched. What the caller does
choose is the served context (`--max-model-len`), which must leave room for the
prompt on top of this cap or requests are rejected on length.

One model can defeat that: if its whole context is smaller than the task cap plus
the prompt, it cannot be served at all. Qwen3-8B on `aime` is exactly this, a
40,960-token context against a 40,960-token cap, leaving nothing for the question.
`--max-output-tokens` lowers the cap for such a run, and only lowers it. The stats
entry then records `max_output_tokens`, because a capture taken at a lower cap is
not comparable with the rest of the pool on either cost or accuracy.

Sampling follows Qwen's recommended settings for thinking mode (temperature 0.6,
top-p 0.95) and non-thinking mode (0.7, 0.8), with top-k 20 and min-p 0 in every
task. They apply to every model a task serves for consistency, including Gemma 4, whose model
card recommends temperature 1.0 and top-p 0.95.

| task | mode | temperature | top-p | max output tokens | prompt in the dataset |
| --- | --- | --- | --- | --- | --- |
| `aime`, `telemath`, `teleqna_think` | thinking | 0.6 | 0.95 | 40,960 | raw, templated at serve time |
| `telemath_gemma4` | thinking | 0.6 | 0.95 | 40,960 | pre-rendered, served verbatim |
| `telemath_nothink` | non-thinking | 0.7 | 0.8 | 16,384 | raw, templated at serve time |
| `teleqna` | non-thinking | 0.7 | 0.8 | 1,024 | raw, templated at serve time |

Gemma 4's thinking switch is a chat-template keyword argument, and vLLM's
benchmark loader does not forward it, so those prompts are rendered ahead of
time by [prep_gemma4_thinking.py](data/prep_gemma4_thinking.py) and served with
the template skipped. Mixing the two prompt kinds does not raise an error.
Serving a raw prompt under `telemath_gemma4` loses the thinking switch, and
serving a pre-rendered prompt under any other task applies the template twice.

A new dataset with a different answer format needs one new
`Task` entry (a parser + sampling) in [evaluate.py](src/cre_router/evaluate.py);
clustering, routing, and the QE cascade are domain-agnostic and need no
changes.

## Data formats

Inputs are JSONL, one object per line. Cluster ids are strings ("0", "1", ...)
throughout.

- **Training queries** (`cre cluster`): `prompt` (text to embed). Any other
  fields are ignored.
- **Evaluation dataset** (`cre evaluate`): `prompt` (sent to the model),
  `answer` (ground truth), and optionally `cluster`. Without `cluster`, pass
  `--artifacts` and each row is assigned to its nearest fitted centroid. With
  `--one-batch` a row also carries `stage`, 1 or 2 with the `eff_run` it
  escalates from, as `cre batches` writes them; a file with no `stage` is
  served as Stage 1.
- **QE dataset** (`cre qe-train`, `cre qe-eval`): `question`, `full_output`
  (the model's completion), `num_tokens` (output length), and `decision_label`
  (1 = accept, 0/2 = escalate), plus `qid` and `run`. `cre qe-data` writes it,
  and `ymoslem/cre-router-estimator-data` releases the paper's, one configuration per estimator.
- **Accept probabilities** (`cre batches --probs`, `cre compose --probs`): JSONL
  with `qid`, `run` and `p_accept` per answer, as `cre qe-score` writes it, or
  the parquet of `ymoslem/cre-decision-scores`.
- **Model stats** (`cre fit`): JSON with `cluster_sizes`, an optional pool-level
  `error_tol`, and per-model `errors`
  and `cluster_tpot_ms`; see
  [`configs/aime_stats_1xA100_wholetrain_Nov2026.json`](configs/aime_stats_1xA100_wholetrain_Nov2026.json).
  Fitting with `--cost-metric e2el` also needs `cluster_e2el_ms`.
- **Pool spec** (`cre stats`): JSON mapping each model name to its capture tag
  under `models`, plus fields copied into the stats file (`error_tol`,
  `vllm_version`); see [`configs/pools/`](configs/pools).
- **Routing spec** (`cre compose`): JSON with `tiers` (model name to test
  capture), `assign` (cluster to model), `gated` (cluster to escalation batch
  stem, one batch `<stem>_r<run>` per run), `strong`, `tau` (default 0.5) and
  `runs`; see [`configs/routings/`](configs/routings). `cre batches` writes it
  with `basis` `"per_model"`: every model served its routed traffic as one batch.
  It then adds `served` (the one-batch capture of each model routed several
  clusters), `strong_batch` (the stem of the strong model's batches, run `r`
  holding its own clusters and run `r`'s escalations) and `strong_runs` (1 when
  each strong batch was served once). A spec without `basis` reads each cluster,
  and each run's escalations, as its own batch.
- **Serving config** (`cre serve`): YAML; see
  [`example_config_aime24.yaml`](src/cre_router/server/example_config_aime24.yaml).

An artifacts directory (written by `cre cluster` / `cre fit`) holds
`centroids.npy`, `router.json`, and `train_assignments.jsonl`. `router.json`
carries the embedding model, the routing table, $\lambda^{\ast}$, the budget, the cost
metric it was fitted under, the Stage 2 plan (escalation target and gated
clusters), and the pool stats. `cre serve` reads the plan back, so the served
system escalates exactly as `cre fit` planned.

## Repository layout

```
cre-router/
├── src/cre_router/
│   ├── clustering.py            Stage 1: embed queries, fit k-means centroids
│   ├── routing.py               Stage 1: cost-aware routing, Pareto, lambda*
│   ├── evaluate.py              Stage 1: measure per-cluster accuracy and TPOT via vLLM
│   ├── artifacts.py             load/save centroids + routing table
│   ├── captures.py              read saved captures: regrade answers, join cost per request
│   ├── stats.py                 per-cluster stats from captures (`cre stats`)
│   ├── compose.py               Stage 1 and Stage 1 + 2 from served batches (`cre compose`)
│   ├── batches.py               one batch per model for a fitted routing (`cre batches`)
│   ├── cascade.py               per-request Stage 1 + 2 cost, used by `cre compose`
│   ├── bootstrap.py             confidence intervals over questions and runs
│   ├── throughput.py            whole-run and full-load throughput and token time
│   ├── baselines/               FrugalGPT and HybridLLM re-implementations
│   ├── cli.py                   the `cre` entry point
│   ├── textutils.py             shared text helpers (strip reasoning blocks)
│   ├── qe/                      Stage 2: QE classifier
│   │   ├── data.py              estimator training data from generations (`cre qe-data`)
│   │   ├── train.py             fine-tune the accept/escalate classifier (`cre qe-train`)
│   │   ├── score.py             accept probabilities for answers (`cre qe-score`)
│   │   ├── classifier.py        inference wrapper used by the router
│   │   ├── cascade.py           replay the QE over saved generations (`cre qe-cascade`)
│   │   └── evaluate.py          standalone QE metrics (`cre qe-eval`)
│   └── server/                  live cascade router
│       ├── cascade_router.py    Stage 1 routing + Stage 2 escalation
│       ├── app.py               HTTP endpoint, /stats, decision log
│       ├── example_config_aime24.yaml    serving config (AIME)
│       ├── example_config_teleqna.yaml   serving config (TeleQnA)
│       ├── example_config_telemath.yaml  serving config (TeleMath, E2EL routing)
│       └── example_config_telemath_tpot.yaml  serving config (TeleMath, TPOT routing)
├── configs/                     per-cluster stats for `cre fit`
│   ├── clusters/                cluster assignments for `cre stats --clusters`
│   ├── pools/                   pool specs for `cre stats`
│   └── routings/                routing specs for `cre compose`
├── data/
│   ├── download.py              fetch released datasets from the Hugging Face Hub
│   ├── prep_qe.py               build QE train/test splits from generation logs
│   ├── prep_telemath.py         fetch and split TeleMath
│   └── prep_gemma4_thinking.py  pre-render Gemma 4 prompts with thinking enabled
├── img/system.svg               architecture figure
├── tests/                       unit tests (routing math, cascade, ...)
├── requirements-paper.txt       frozen environment behind the paper's numbers
├── REPRODUCE.md                 reproducing the paper
├── DEVELOP.md                   local development and running the tests
└── README.md
```

## Development

For local setup and running the test suite, see [DEVELOP.md](DEVELOP.md).

## License

Apache-2.0. See [LICENSE](LICENSE).

## Citation

```bibtex
@article{moslem2026crerouter,
      title={Cluster, Route, Escalate: Latency-Aware LLM Routing and Cascading on Self-Hosted Hardware}, 
      author={Yasmin Moslem and Magdalena Kacmajor and Vasudevan Nedumpozhimana and Ammar Abbas and Solmaz Panahi and Patricia Buffini and John D. Kelleher},
      year={2026},
      eprint={2606.27457},
      archivePrefix={arXiv},
      primaryClass={cs.PF},
      url={https://arxiv.org/abs/2606.27457}, 
}
```

