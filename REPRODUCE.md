# Reproducing the paper

This document fits every routing the paper reports, at each operating point,
from the per-cluster statistics shipped in [`configs/`](configs); measures each
routing on the test split from the released model answers, without a GPU; and
lists the commands that regenerate the statistics and the Stage 2 estimators on
a GPU.
For the tool itself (install, CLI, serving) see the [README](README.md).

## System design

The framework is a two-stage cascade. **Stage 1 (clustering-based routing)**
embeds each query, assigns it to a semantic cluster, and routes the cluster to
the model that minimizes a cost-adjusted score `Error + lambda * Cost` under a
latency budget, measured per output token (TPOT) or per request (E2EL); this
produces the routing table and the budgeted $\lambda^*$. **Stage 2
(quality-estimation cascade)** inspects an efficient model's output with a
lightweight ModernBERT classifier and escalates low-quality answers to a
stronger model.

<p align="center"><img src="img/system.svg" alt="Two-stage cascaded routing system" width="640"></p>

The stages map onto the `cre` commands:

- **Stage 1.** Cluster the training queries (`cre cluster`), serve each model
  the whole training split as one batch (`cre evaluate --one-batch`), price
  each cluster from those captures (`cre stats`), then fit the routing table
  and $\lambda^*$ (`cre fit`).
- **Stage 2.** Build each gated model's training data (`cre qe-data`), train
  its accept/escalate classifier (`cre qe-train`), and score answers with it
  (`cre qe-score`).
- **Both stages, measured.** `cre stats` rebuilds the per-cluster statistics
  from saved captures, and `cre compose` prices a routing, with its
  escalations, on the batches that were actually served.
- **Both stages, deployed.** `cre serve`.

## Installation (from source)

Everything below runs from a checkout. The configs this document reads live in
the repository and in the source distribution, not in the wheel.

```bash
git clone https://github.com/ymoslem/CRE-Router.git
cd CRE-Router
pip install -e ".[data]"
```

The `data` extra reads the released datasets and is all the no-GPU sections
need. Add `qe` to train classifiers, `eval` (which pulls vLLM) to measure
models, and `serve` to deploy; `full` installs all four. To pin the exact
environment see [Pinned environment](#pinned-environment).

## Routings at the operating points (no GPU)

Every routing the paper reports is fitted from the training statistics of its
pool, one file per benchmark and card count:

| config | basis |
| --- | --- |
| `<benchmark>_stats_1xA100_wholetrain_Nov2026.json` | 1 x A100 SXM 80 GB at concurrency 32, vLLM 0.19.0, prefix caching off |
| `<benchmark>_stats_2xA100_wholetrain_Nov2026.json` | 2 x A100 SXM 80 GB (tensor parallel 2) at concurrency 32, vLLM 0.19.0, prefix caching off |

Each model served the whole training split as one batch, in a fixed random
order, so each cluster's error and cost are the means of its own requests under
the load of the whole set, the load a deployed model carries. Each card count is
priced on its own measurements, because a budget priced on one card is not the
same budget on two.

The paper reports four operating points. Each sets the budget from the training
sweep, so no budget is chosen by hand:

- `cpt50`, `cpt80`, `cpt90`: the cheapest routing that recovers 50%, 80% or 90%
  of the training-accuracy gap between the cheapest Pareto-efficient model and
  the most accurate one, each serving every cluster;
- `lambda0`: the routing at $\lambda = 0$, the most accurate one the sweep reaches.

```bash
for bench in aime teleqna telemath; do
  for cards in 1xA100 2xA100; do
    for rule in cpt50 cpt80 cpt90 lambda0; do
      cre fit --stats configs/${bench}_stats_${cards}_wholetrain_Nov2026.json --rule $rule
    done
  done
done

# TeleMath under the E2EL cost term
for rule in cpt50 cpt80 cpt90 lambda0; do
  cre fit --stats configs/telemath_stats_1xA100_wholetrain_Nov2026.json --rule $rule --cost-metric e2el
done
```

Each prints the Pareto analysis, the $\lambda$ sweep (routing regions), the
budget the rule sets, which is the selected routing's training cost, the routing
table and the Stage 2 plan: the escalation target and the gated clusters. The
budget is in the units of the cost term, milliseconds per token for TPOT (the
default) and milliseconds per request for E2EL. Clusters are written C0, C1, and
so on. Under "Near-ties", `cre fit` lists any routing decision the training data
cannot resolve.

**The same budget on other hardware.** To see what a second card does at a fixed
budget, pass the budget one card count's rule sets to the other card count's
statistics with `--budget`:

```bash
cre fit --stats configs/telemath_stats_2xA100_wholetrain_Nov2026.json --budget <B from 1xA100>
```

**The clustering ablations.** The no-clustering ablation (k = 1) and the
TeleMath routings on two clusters (k = 2) are fitted at the full system's
budget, the B that `cre fit --rule` prints for the k = 4 statistics. A k = 1
routing serves one model and escalates to the full system's Stage 2 target,
which `--escalate-to` passes on; a k = 2 routing plans its own Stage 2:

```bash
cre fit --stats configs/telemath_stats_1xA100_wholetrain_Nov2026.json --rule cpt50
cre fit --stats configs/telemath_stats_1xA100_wholetrain_k1_Nov2026.json --budget <B> \
    --escalate-to <Stage 2 target>
cre fit --stats configs/telemath_stats_1xA100_wholetrain_k2_Nov2026.json --budget <B>
```

The k = 1 statistics, `<benchmark>_stats_<cards>_wholetrain_k1_Nov2026.json`,
are the k = 4 statistics averaged over clusters by
`cre_router.stats.one_cluster`, so a single model costs exactly what the k = 4
statistics give it. Re-measuring them from the captures agrees only to the
stored precision, which can put the model a rounding error over a budget equal
to its own cost. The k = 2 statistics are rebuilt from the captures with the
cluster of each training question in
[`configs/clusters/telemath_train_k2.jsonl`](configs/clusters/telemath_train_k2.jsonl):

```bash
cre stats --pool configs/pools/telemath_1xA100_wholetrain_Nov2026.json --dataset hub/captures \
    --clusters configs/clusters/telemath_train_k2.jsonl --out stats/telemath_stats_1xA100_wholetrain_k2_Nov2026.json
```

[`tests/test_ablation_refit.py`](tests/test_ablation_refit.py) refits all 30
k = 1 and k = 2 routing specs this way.

**Stage 2 cost estimated before deployment.** The budget bounds Stage 1, and
Stage 2 adds to it. `estimate_stage2_cost` computes what Stage 2 adds to TPOT and
E2EL from the training statistics alone, assuming each gated cluster escalates
exactly the efficient model's incorrect answers:

```python
import json
from cre_router.routing import (estimate_stage2_cost, error_tol_from_stats,
                                models_from_stats, rule_points, stage2_plan)

stats = json.load(open("configs/telemath_stats_1xA100_wholetrain_Nov2026.json"))
models, sizes = models_from_stats(stats, "tpot")
assignment = rule_points(models, sizes, error_tol_from_stats(stats))["CPT(50%)"].region.assignment
est = estimate_stage2_cost(stats, assignment, stage2_plan(models, assignment, sizes))
print(est.added_tpot_ms, est.added_e2el_s)
```

A trained Stage 2 does not escalate exactly the incorrect answers, so its
measured cost differs from this estimate.

### Configuration names

Cost is a property of the serving setup, so every config names the setup that
produced it, and there is no basis-less default. `1xA100` and `2xA100` name the
card count, and `wholetrain_Nov2026` the measurement: the whole training split
served as one batch per model, at concurrency 32 under vLLM 0.19.0 with prefix
caching off.

| path | contents |
| --- | --- |
| `configs/<benchmark>_stats_<cards>_wholetrain_Nov2026.json` | per-cluster statistics, read by `cre fit` |
| `configs/<benchmark>_stats_<cards>_wholetrain_k1_Nov2026.json`, `..._k2_...` | the same measurements under k = 1 and k = 2 clusters |
| `configs/pools/` | the capture behind each model, read by `cre stats` |
| `configs/clusters/` | cluster assignments for `cre stats --clusters` |
| `configs/routings/` | fitted routings on the test split, read by `cre compose` |

## Test-split results from the released data (no GPU)

Every model answer the paper scores was saved as it was served, with its output,
its grade and its latency, and is released as
[`ymoslem/cre-serving-captures`](https://huggingface.co/datasets/ymoslem/cre-serving-captures).
The Stage 2 estimators' accept probabilities on those answers are released as
[`ymoslem/cre-decision-scores`](https://huggingface.co/datasets/ymoslem/cre-decision-scores).
From these two datasets the routings run on the test split without a GPU, with no
model served and no estimator loaded.

```bash
hf download ymoslem/cre-serving-captures --repo-type dataset --local-dir hub/captures
hf download ymoslem/cre-decision-scores --repo-type dataset --local-dir hub/scores
```

Answers are graded again from the full output by each benchmark's own grader
whenever they are read, never taken from a stored verdict, and each request is
joined to its question by output length, so a capture that does not match its
records is refused rather than composed.

**The statistics come from the same data.** A pool spec in
[`configs/pools/`](configs/pools) names the training capture behind each model,
and `cre stats` rebuilds from the release the statistics file `cre fit` reads.
The rebuilt files are identical to the ones shipped in [`configs/`](configs):

```bash
mkdir -p stats
for pool in aime_1xA100 aime_2xA100 teleqna_1xA100 teleqna_2xA100 telemath_1xA100 telemath_2xA100; do
  bench=${pool%%_*}; rest=${pool#*_}
  cre stats --pool configs/pools/${pool}_wholetrain_Nov2026.json --dataset hub/captures \
      --out stats/${bench}_stats_${rest}_wholetrain_Nov2026.json --overwrite
  cmp stats/${bench}_stats_${rest}_wholetrain_Nov2026.json configs/${bench}_stats_${rest}_wholetrain_Nov2026.json
done
```

**Each routing is measured on the batches that served it.** A routing spec in
[`configs/routings/`](configs/routings) fixes a fitted routing: the capture of
each model's Stage 1 batch, the clusters Stage 2 gates, the strong model's
batches, the threshold $\tau$ = 0.5, and in `probs_sources` the accept
probabilities it reads. `cre compose` prices every request on the batch that
actually served it and reports Stage 1 and Stage 1 + 2 accuracy, TPOT and E2EL,
averaged over the runs:

```bash
cre compose --routing configs/routings/telemath_tpot_cpt50_1xA100_wholetrain_Nov2026.json \
    --dataset hub/captures --probs hub/scores/data/estimator_scores.parquet
```

The spec names follow the routing: `<benchmark>_<cost term>_<operating
points>_<cards>_wholetrain_Nov2026.json` for CRE-Router, `<benchmark>_k1_...` for
the no-clustering ablation (k = 1), `<benchmark>_k2_...` for the routings on two
TeleMath clusters, and `telemath_<cost term>_region<i>_...` for the other routing
regions of the TeleMath sweeps. A spec that covers several operating points, such
as `aime_tpot_cpt80_cpt90_lambda0_1xA100_wholetrain_Nov2026.json`, is the one
routing they all select. A routing that gates no cluster needs no `--probs`.

An escalated request keeps the strong model's answer and pays for both passes. Its
E2EL is the sum of the two, since Stage 2 reads the complete efficient answer before
escalating; its TPOT is the two decodes over the strong model's tokens, following
vLLM's per-request mean TPOT. With `--json` the result is machine-readable.

## Regenerating the data (GPU)

This section produces the statistics and the estimators the sections above
start from.

### Clustering

The released clustered datasets carry the paper's clustering in their
`cluster` column. To reproduce it, cluster the frozen embeddings they ship in
their `embeddings` column:

```bash
python data/download.py --dataset ymoslem/AIME-clustered --split train --output data/aime_train.jsonl
cre cluster --input data/aime_train.jsonl --embeddings-field embeddings --output artifacts/aime
```

Dropping `--embeddings-field` re-embeds with all-MiniLM-L6-v2. The paper's
embeddings were computed on Apple Silicon (MPS), and re-embedding on other
hardware can move a few questions between clusters. The training-split cluster
sizes are AIME 194 / 405 / 322, TeleQnA 5,211 / 3,789 and TeleMath
98 / 98 / 51 / 52.

### Preparing TeleMath

TeleMath ([`netop/TeleMath`](https://huggingface.co/datasets/netop/TeleMath)) is
a gated dataset of 500 telecom mathematics problems with numerical answers, and
it ships no train split. `data/prep_telemath.py` creates one, stratified by
category and pinned by seed; its defaults reproduce the paper's 299 / 201
train / test split exactly:

```bash
HF_TOKEN=<your token> python data/prep_telemath.py --out data/telemath
cre cluster --input data/telemath_train.jsonl --k 4 --output artifacts/telemath
```

The pool mixes thinking and non-thinking models, served under three tasks:

| task | models | `--max-model-len` |
| --- | --- | --- |
| `telemath` | Qwen3-30B-A3B-Thinking, Qwen3-4B-Thinking | 45000 |
| `telemath_nothink` | Gemma4-E2B, Gemma4-E4B, Gemma4-26B, Qwen3-4B-Instruct (thinking off) | 32768 |
| `telemath_gemma4` | Gemma4-E2B, Gemma4-E4B, Gemma4-26B (thinking on) | 45000 |

Gemma 4's thinking switch is a chat-template argument, so `telemath_gemma4`
serves prompts rendered in advance with it switched on, once per Gemma model and
split. The task passes them to the model verbatim:

```bash
python data/prep_gemma4_thinking.py --in data/telemath_train.jsonl \
    --out data/telemath_train_gemma --model google/gemma-4-26B-A4B-it
```

### Measuring each model

Serve each model with vLLM, with prefix caching off: every run resends the same
prompts, so with caching on, runs after the first skip their prefill and the
measured cost comes out lower.

```bash
vllm serve Qwen/Qwen3-30B-A3B-Thinking-2507-FP8 --port 8000 --max-model-len 45000 --no-enable-prefix-caching
```

Each model serves the whole training split as one batch, five times, in the
same shuffled order:

```bash
cre evaluate --one-batch --shuffle 0 --task telemath --model Qwen/Qwen3-30B-A3B-Thinking-2507-FP8 \
    --dataset data/telemath_train.jsonl --artifacts artifacts/telemath --runs 5 \
    --results-dir captures/results_tm1x_q30b_Qwen_Qwen3-30B-A3B-Thinking-2507-FP8
```

The capture is the directory `results_<tag>_<model id with / as _>`; the tag,
here `tm1x_q30b`, is how a pool spec names it. `--artifacts` gives each
question its cluster from the fitted centroids, and `--shuffle` with the same
seed for every model keeps the batch from arriving grouped by cluster. The
generations keep the full answers the grader and the estimator read. Each task
fixes its own sampling settings, listed in `TASKS` in
[`evaluate.py`](src/cre_router/evaluate.py). `--max-model-len` must cover the
input plus the generation cap, 40,960 tokens for AIME and the thinking TeleMath
tasks.

`cre stats` then prices each cluster from the captures and writes the
statistics file `cre fit` reads. A pool spec in
[`configs/pools/`](configs/pools) names the capture behind each model:

```bash
cre stats --pool configs/pools/telemath_1xA100_wholetrain_Nov2026.json \
    --captures captures --out stats/telemath_stats_1xA100_wholetrain_Nov2026.json
```

### Estimators (Stage 2)

Each gated model has its own estimator, a ModernBERT-base classifier trained on
that model's graded answers to the training questions, all five runs. `cre qe-data`
builds its data from the generations of the model's training capture. `cre
qe-train` then chooses the number of epochs by 5-fold cross-validation, with
every answer to one question in the same fold, and trains the final model on
every answer for that many epochs. No test answer is read. Its defaults are the
paper's settings: learning rate 2e-5, an effective batch of 64, class weights,
up to 10 epochs, the last 1,000 words of each answer, and seed 42.

```bash
cre qe-data --task telemath_nothink --out qe-data/telemath-e2b \
    --train captures/results_tm1x_e2b_google_gemma-4-E2B-it/*_generations.jsonl
cre qe-train --dataset qe-data/telemath-e2b --output-dir qe-telemath-e2b --grad-accum 4
```

AIME and TeleMath use the default `--max-length 4096`, with `--grad-accum 4` on
a 48 GB card; TeleQnA, whose answers are short, uses `--max-length 512`. Each
estimator's training data is released in
[`ymoslem/cre-router-estimator-data`](https://huggingface.co/datasets/ymoslem/cre-router-estimator-data),
one configuration per estimator, and `cre qe-train --dataset
ymoslem/cre-router-estimator-data --dataset-config tm1x_e2b` trains from it.
Efficient ModernBERT training needs `flash-attn`, see
[Pinned environment](#pinned-environment).

### Serving the routings on the test split

Each fitted routing is served as deployed: every model receives exactly the
test questions routed to it, as one batch, and the strong model then receives
its own clusters together with each run's escalations. `cre batches` writes
these batches and the routing spec `cre compose` reads:

```bash
cre fit --stats stats/telemath_stats_1xA100_wholetrain_Nov2026.json --rule cpt50 --output artifacts/tm-cpt50
cre batches --router artifacts/tm-cpt50 --dataset Gemma4-E2B=data/telemath_test.jsonl ... \
    --prefix tm1x --name tpot_cpt50 --out batches/
# serve each Stage 1 batch with cre evaluate --one-batch --runs 5, then score the gated answers
cre qe-score --classifier qe-telemath-e2b --task telemath_nothink \
    --generations <the gated model's Stage 1 *_generations.jsonl> --out scores/e2b.jsonl
cre batches --router artifacts/tm-cpt50 --dataset Gemma4-E2B=data/telemath_test.jsonl ... \
    --prefix tm1x --name tpot_cpt50 --out batches/ --probs scores/e2b.jsonl
# serve each strong batch once with cre evaluate --one-batch --runs 1
cre compose --routing batches/tpot_cpt50_routing.json --captures captures --probs scores/e2b.jsonl
```

`--dataset` names, for every model the routing uses, the test questions as that
model is prompted. Each batch `batches/<tag>.jsonl` is served with
`--results-dir captures/results_<tag>_<model id with / as _>`, so `cre compose`
finds it by its tag. Strong batch `r` holds run `r`'s escalations and is served
once, so each Stage 1 + 2 run pairs one efficient run with its own escalations.

## Released artifacts

Everything is public on the Hugging Face Hub, in the collection
<https://huggingface.co/collections/ymoslem/cre-router>.

| purpose | HF Hub ID |
| --- | --- |
| Every served answer, graded, with its latency | `ymoslem/cre-serving-captures` |
| Accept probabilities and baseline scores on those answers | `ymoslem/cre-decision-scores` |
| The Stage 2 estimators, one folder each | `ymoslem/cre-router-estimators-cv` |
| Each estimator's training data | `ymoslem/cre-router-estimator-data` |
| AIME clustered training questions (1983-2023) | `ymoslem/AIME-clustered` |
| AIME clustered test questions (2024-2026) | `ymoslem/AIME-24-25-26-clustered` |
| TeleQnA clustered questions (k = 2) | `ymoslem/TeleQnA-clustered-k2` |
| TeleMath train / test split | `ymoslem/TeleMath-processed` |

Fetch any split as JSONL with `python data/download.py --dataset <id>`.

## Pinned environment

Package versions are pinned in
[`requirements-paper.txt`](requirements-paper.txt); read its header first, since
it records provenance rather than something to install over a working
environment. The reported numbers were measured on 1 x A100 and 2 x A100 SXM
80 GB under vLLM 0.19.0 and Python 3.11 with 32 concurrent requests, over
5 runs. TPOT is specific to the hardware and the vLLM version and will shift on
other hardware (for example H100 with full W8A8 FP8 support) or newer
releases, which can also change the selected $\lambda^*$. Efficient ModernBERT
training additionally used `flash-attn==2.8.3`.

Install order matters for the Gemma models. Installing the pinned vLLM pulls
transformers 4.57.6, which does **not** recognize the `gemma4` architecture, so
upgrade with `pip install transformers==5.5.3` afterwards (it serves both the
Qwen and Gemma pools; vLLM's `transformers<5` pin is conservative).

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
