# Two-Tower Retrieval + Ranker

A complete **two-stage recommender** built on a large open dataset: a **two-tower
retrieval** model (user tower, item tower, dot-product scoring, ANN index for
serving) followed by a **DCN-v2 / LambdaMART ranker** that re-ranks the top-K
candidates. The aim is a faithful, miniature version of the production ranking
architecture used at Meta, Pinterest, and Spotify — with reproducible offline
metrics and an online-serving demo.

> **Status:** 🚧 Active build. Repo bootstrap + data pipeline are in place; modeling
> is in progress (see [Roadmap](#roadmap)).

## Why this project

Production recommendation systems are overwhelmingly two-stage: a cheap
**retrieval** model narrows millions of items to a few hundred candidates, then an
expensive **ranking** model orders them. This repo implements that full pipeline
end-to-end so the design choices that matter in industry — negative sampling,
ANN candidate generation, multi-stage evaluation, serving latency — are made
explicit and measured.

## Architecture

```
                    ┌─────────────┐        ┌─────────────┐
   user features ──▶│  User Tower │        │  Item Tower │◀── item features
                    └──────┬──────┘        └──────┬──────┘
                           │   dot product (sim)  │
                           └──────────┬───────────┘
                                      ▼
                        ┌──────────────────────────┐
                        │   FAISS ANN index (top-K) │   ← Stage 1: Retrieval
                        └─────────────┬─────────────┘
                                      ▼  top-K candidates
                        ┌──────────────────────────┐
                        │  DCN-v2 / LambdaMART      │   ← Stage 2: Ranking
                        │  re-ranker                │
                        └─────────────┬─────────────┘
                                      ▼
                            ranked recommendations
                     (served via FastAPI /recommendations/{user_id})
```

### Training objective

The two towers are trained jointly with **in-batch softmax cross-entropy**: each
positive (user, item) pair treats every other item in the batch as a hard negative.
The retrieval score is the **raw (non-normalised) dot product** of user and item
embeddings — not cosine similarity — which is why the FAISS index is built with
`IndexFlatIP` (inner product) rather than a normalized index. This mirrors the
approach in the YouTube DNN and Sampling-Bias-Corrected Two-Tower papers.

### Feature inputs (Phase 1 scope)

| Tower | Features |
|---|---|
| **User** | `uid` embedding · mean-pooled listen-history item embeddings |
| **Item** | `item_id` embedding · (optional) Yambda audio embedding |

### Ranker inputs

Stage 2 receives the top-K candidates from the ANN index plus a feature vector
(retrieval score, user/item embeddings, interaction features) and re-ranks them via
**XGBoost LambdaMART** (default) or **DCN-v2** (cross-network variant). Output is a
ranked list served by FastAPI.

## Dataset

**[Yandex Yambda](https://huggingface.co/datasets/yandex/yambda)** — Yandex Music
interaction logs, released May 2025 as "the world's largest open dataset for
recommender systems." Available in **50M / 500M / 5B** scales (Parquet, Apache 2.0).
This project develops on the **50M** flavor (10K users, 47.6M interactions) and is
parametrized to scale up later.

**Flat schema:** `uid`, `item_id`, `timestamp` (5s bins), `is_organic`, plus
`played_ratio_pct` and `track_length_seconds` for listens. Audio embeddings are
also provided.

### Download

```bash
pip install -r requirements.txt

# Download flat/50m likes + listens into data/raw/ (multi-GB; idempotent)
python -m src.data.download --size 50m --events likes listens

# Build a tiny committed smoke-test sample (no full download needed if data/raw exists)
python -m src.data.load --event likes
```

`data/raw/` is gitignored; a tiny user-sampled subset lives in `data/sample/` so the
pipeline is runnable without the large download.

## Results (retrieval)

Yambda `flat/50m` likes, deduped (first like per user–item) then 5-core:
**33,014 items**. Per-user leave-one-out split (second-to-last like → val,
last → test). Ranking is over the full catalog with train items excluded;
at test time the user's val item is excluded too. All numbers are on the
**test** split, from commit `e169f35`, logged to MLflow (`sqlite:///mlflow.db`).

| Model | MLflow run | Recall@100 | NDCG@10 | MRR@10 |
|---|---|---|---|---|
| Random | (analytic, 100 / n_items) | ≈0.003 | – | – |
| Popularity | `baselines/popularity` | 0.0453 | 0.0051 | 0.0033 |
| ALS, 64 factors (`implicit`, α=40) | `baselines/mf-als-64d` | **0.1205** | 0.0105 | 0.0073 |
| Two-tower v1 (no logQ, wd 1e-6) | `two-tower-64d-popularity` | 0.0713 | 0.0072 | 0.0050 |
| **Two-tower tuned (logQ + wd 1e-5)** | `two-tower-64d-popularity-wd1e-05-logq` | 0.1203 | **0.0119** | **0.0080** |

The tuned two-tower **ties ALS on Recall@100 and is ahead on NDCG@10 (+13%)
and MRR@10 (+10%)**. Both are ID-only dot-product models, so a tie on recall
is expected; features (history, metadata, audio embeddings) are where the
two-tower is supposed to pull ahead.

**Tuning (≈3h time box, one change at a time, picked on val Recall@100):**

| Change vs v1 | val Recall@100 |
|---|---|
| v1 baseline | 0.0849 |
| + logQ correction | 0.1296 |
| + weight decay 1e-5 | 0.1249 |
| + weight decay 1e-4 | 0.0602 |
| + L2 normalize, τ=0.05 | 0.0674 |
| + batch 2048 | 0.0798 |
| **logQ + wd 1e-5, 50 epochs (best epoch 43)** | **0.1480** |

Caveat: the tuned model's val→test drop (0.148 → 0.120) is bigger than
ALS's (0.136 → 0.121). It was selected from ~7 runs on val; ALS was run once
untuned. Treat the test column as the honest comparison.

Reproduce:
```bash
python -m src.data.preprocess --event likes          # dedupe + k-core + LOO split
python -m src.baselines.run_baselines                # popularity + ALS
python -m src.training.train_two_tower               # tuned two-tower (defaults)
python -m src.training.train_two_tower --no-logq --weight-decay 1e-6 --epochs 20   # v1
python -m src.retrieval.build_index                  # FAISS IndexFlatIP
```

Next: an XGBoost LambdaMART ranker on top of retrieval candidates, with
both the ALS and two-tower scores as features. Bar to beat: NDCG@10 0.0119.

## Roadmap

This checklist mirrors the project's phased task plan and doubles as a progress tracker.

### Phase 0 — Setup
- [x] Create GitHub repo
- [x] Write README + project goal
- [x] Dataset download / load scripts
- [x] Set up tooling (PyTorch 2.12, MLflow 3.13, FAISS 1.14, FastAPI 0.136, XGBoost 3.2)
- [ ] Read *Deep Neural Networks for YouTube Recommendations* + *Sampling-Bias-Corrected Neural Two-Tower* papers
- [ ] Skim Eugene Yan — *Patterns for Personalization*

### Phase 1 — Two-Tower Retrieval + Ranker
- [x] Architecture outline + MLflow experiment setup
- [x] Metrics: Recall@K, NDCG@K, MRR@K
- [x] Popularity + matrix-factorization baselines
- [x] Per-user time-ordered leave-one-out split
- [x] Negative sampling (random + popularity-weighted)
- [x] User tower + item tower with in-batch negatives
- [ ] Ablations: embedding dim, negative sampling, history length
- [x] Export item embeddings + build FAISS index
- [ ] Ranker (XGBoost LambdaMART or DCN-v2)
- [ ] Full-pipeline eval (Recall@100, NDCG@10, MRR@10, p95 latency)
- [ ] FastAPI `/recommendations/{user_id}` endpoint
- [ ] Dockerfile + one-command local run
- [ ] Blog post #1: *Two-Stage Recommender from Scratch*

## Repository structure

```
.
├── README.md
├── requirements.txt
├── requirements-lock.txt   # exact pinned versions (pip freeze)
├── configs/
│   ├── data.yaml           # dataset size, events, paths, sample config
│   └── mlflow.yaml         # experiment name + tracking URI
├── src/
│   ├── data/
│   │   ├── download.py     # download Yambda subsets from HF Hub
│   │   └── load.py         # load parquet + build smoke-test sample
│   └── training/
│       └── experiment.py   # MLflow helpers: get_experiment, start_run, log_metrics
├── data/                   # downloads gitignored; data/sample/ committed
└── notebooks/              # EDA (coming soon)
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## License

Code: MIT. The Yambda dataset is licensed by Yandex under Apache 2.0 and is **not**
redistributed here — use the download script to fetch it from the Hugging Face Hub.
