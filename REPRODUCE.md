# Reproducing the paper

This document fits every routing the paper reports, at each operating point,
from the per-cluster statistics shipped in [`configs/`](configs), and lists the
commands that regenerate those statistics and the Stage 2 estimators on a GPU.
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

- **Stage 1.** Cluster the training queries (`cre cluster`), measure each
  model per cluster (`cre evaluate`), then fit the routing table and
  $\lambda^*$ (`cre fit`).
- **Stage 2.** Train and evaluate the accept/escalate classifier
  (`cre qe-train`, `cre qe-eval`).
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

Cost is a property of the serving setup, so every config names the
configuration that produced it, and there is no basis-less default. The
`wholetrain_Nov2026` files above are the ones this version of the paper reads.
The `Sep2026` and `Oct2026` files belong to an earlier version, in which each
cluster was served as its own batch, and are kept for reference:

| config | basis |
| --- | --- |
| `*_wholetrain_Nov2026.json` | whole training split as one batch per model, prefix caching off |
| `*_1xA100_Sep2026.json` | 1 x A100 SXM 80 GB at concurrency 32, vLLM 0.19.0, one batch per cluster |
| `*_2xA100_Sep2026.json` | 2 x A100 SXM 80 GB (tensor parallel 2) at concurrency 32, vLLM 0.19.0, one batch per cluster |
| `teleqna_*_1xA100_Oct2026.json` | as `1xA100_Sep2026`, served with prefix caching off |
| `teleqna_*_2xA100_Oct2026.json` | as `2xA100_Sep2026`, served with prefix caching off |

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

Each model serves the whole training split as one batch, five times:

```bash
cre evaluate --one-batch --task telemath --model Qwen/Qwen3-30B-A3B-Thinking-2507-FP8 \
    --dataset data/telemath_train_shuffled.jsonl --runs 5 --save-generations
```

With `--one-batch`, `cre evaluate` serves the file in the row order given, so
shuffle it once with a fixed seed. Every row needs its cluster and `"stage": 1`.
`--save-generations` keeps the full answers the grader and the estimator read.
Each task fixes its own sampling settings, listed in `TASKS` in
[`evaluate.py`](src/cre_router/evaluate.py). `--max-model-len` must cover the
input plus the generation cap, 40,960 tokens for AIME and the thinking TeleMath
tasks.

`cre stats` then builds the statistics file `cre fit` reads from the saved
captures. A pool spec in [`configs/pools/`](configs/pools) names the capture
behind each model:

```bash
cre stats --pool configs/pools/telemath_1xA100_wholetrain_Nov2026.json \
    --captures <captures dir> --out stats/telemath_stats_1xA100_wholetrain_Nov2026.json
```

### Estimators (Stage 2)

Each gated model has its own estimator, a ModernBERT-base classifier trained on
that model's graded answers to the training questions. `cre qe-data` builds its
data from the generations `cre evaluate` saved. In `cre qe-train`, 5-fold
cross-validation, with folds split by question so that no question is in two
folds, chooses the number of epochs, and the final model then trains on every
answer:

```bash
cre qe-data --task telemath --out qe-data/telemath-e2b \
    --train <Gemma4-E2B train *_generations.jsonl> --test <test *_generations.jsonl>
cre qe-train --dataset qe-data/telemath-e2b --train-split train --output-dir qe-telemath-e2b \
    --cv-folds 5 --group-column question --seed 42 \
    --learning-rate 2e-5 --epochs 10 --batch-size 64 --max-length 4096 --grad-accum 4
```

AIME and TeleMath use `--max-length 4096 --grad-accum 4`; TeleQnA, whose answers
are short, uses `--max-length 512 --grad-accum 1`. Efficient ModernBERT training
needs `flash-attn`, see [Pinned environment](#pinned-environment).

## Released artifacts

The clustered datasets are public on the Hugging Face Hub:
<https://huggingface.co/collections/ymoslem/routing>.

| purpose | HF Hub ID |
| --- | --- |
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
@article{moslem2026clusterrouteescalate,
      title={Cluster, Route, Escalate: Latency-Aware LLM Routing and Cascading on Self-Hosted Hardware},
      author={Yasmin Moslem and Magdalena Kacmajor and Vasudevan Nedumpozhimana and Ammar Abbas and Solmaz Panahi and Patricia Buffini and John D. Kelleher},
      year={2026},
      eprint={2606.27457},
      archivePrefix={arXiv},
      primaryClass={cs.PF},
      url={https://arxiv.org/abs/2606.27457},
}
```
