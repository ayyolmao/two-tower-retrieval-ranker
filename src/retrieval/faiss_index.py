"""Exact inner-product FAISS index over a trained two-tower model's item embeddings.

IndexFlatIP is chosen, not IndexFlatL2 or a normalized cosine index, because
it matches the model's native scoring exactly: src/models/two_tower.py's
in_batch_logits and src/training/train_two_tower.py's _score_and_rank both
score with a raw (unnormalized) dot product, never L2-normalizing either
tower's output. Searching this index by anything other than raw inner
product would answer a different question than the one the model was
trained to answer.

"Flat" means no compression, no clustering: every catalog vector is stored
as-is and every query does an exhaustive inner-product comparison against
all of them. This is deliberately NOT an approximate nearest-neighbor (ANN)
index -- at this dataset's catalog size (~34K items, see _score_and_rank's
own comment), exhaustive search is still fast, so there's no accuracy/speed
tradeoff to make yet. An approximate index (IndexIVFFlat, IndexHNSWFlat) is
future work once catalog size makes exhaustive search too slow -- not in
scope here. Because IndexFlatIP is exact, verify_against_brute_force below
isn't testing an approximation's error margin; it's an integration test of
the export -> save -> reload -> search pipeline against the brute-force
ranking src/training/train_two_tower.py already trusts.

This module is deliberately vocab-agnostic: it operates on plain numpy
arrays and generic integer indices (the same contiguous [0, n_items) index
space the model and _score_and_rank use), never touching the item2idx/
idx2item vocab JSON directly. That's src/retrieval/build_index.py's job --
keeps this module reusable and independently testable without a real vocab
file on disk.

Usage
-----
    item_embs = model.all_item_embeddings().cpu().numpy()  # (n_items, D)
    index = build_index(item_embs)
    save_index(index, "artifacts/likes_50m/index.faiss")

    index = load_index("artifacts/likes_50m/index.faiss")
    ranked = search(index, user_embs, k=100)  # list[list[int]], best-first
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import faiss
import numpy as np
import torch

from src.training.train_two_tower import _score_and_rank

# implicit (src/baselines/mf.py, used by the MF baseline) and FAISS each
# bring their own OpenMP thread pool. Loading both in the same process and
# then calling FAISS's multi-threaded index.search() reproducibly segfaults
# in this environment (macOS, faiss-cpu 1.14.2) -- a known category of
# OpenMP-runtime conflict between two independently-compiled libraries.
# Pinning FAISS to a single thread avoids the conflict; irrelevant for
# latency at this catalog's size (~34K items, see _score_and_rank's comment).
faiss.omp_set_num_threads(1)


def build_index(item_embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Build an exact inner-product index over the full item catalog.

    item_embeddings: (n_items, D). Cast to float32 and made C-contiguous
    here rather than left to the caller -- FAISS requires float32 (numpy's
    default float dtype is float64) and silently misbehaves on a
    non-contiguous view. Flat indexes need no separate .train() call
    (index.is_trained is always True for IndexFlat*, unlike IVF-family
    indexes, which do) -- add() alone is sufficient.
    """
    item_embeddings = np.ascontiguousarray(item_embeddings, dtype=np.float32)
    d = item_embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(item_embeddings)
    return index


def save_index(index: faiss.Index, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(path))


def load_index(path: str | Path) -> faiss.Index:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No FAISS index at {path}. Build one first: python -m src.retrieval.build_index"
        )
    return faiss.read_index(str(path))


def search(index: faiss.Index, user_embeddings: np.ndarray, k: int = 100) -> list[list[int]]:
    """Top-k item indices per user, best-first.

    Same list[list[int]] contract as src.training.train_two_tower's
    _score_and_rank, so this is a drop-in replacement for that function's
    brute-force output when feeding src.eval.metrics.evaluate.

    No seen-item exclusion here (contrast with _score_and_rank's -inf
    masking of already-seen items): that's server-time business logic
    belonging to the future FastAPI /recommendations/{user_id} endpoint, not
    this module's scope, which stays a plain, reusable search utility.
    """
    user_embeddings = np.ascontiguousarray(user_embeddings, dtype=np.float32)
    k = min(k, index.ntotal)
    _, indices = index.search(user_embeddings, k)
    return indices.tolist()


def load_idx2item(path: str | Path) -> dict[int, int]:
    """Load the idx2item.json artifact (written by src.retrieval.build_index),
    casting JSON's string keys back to int. JSON object keys are always
    strings, so this cast is required, not defensive."""
    raw = json.loads(Path(path).read_text())
    return {int(k): v for k, v in raw.items()}


def verify_against_brute_force(
    model,
    index: faiss.Index,
    user_ids: list[int],
    device: torch.device,
    k: int = 100,
    n_sample_users: int | None = None,
    seed: int = 42,
) -> dict:
    """Compare FAISS top-k against _score_and_rank's brute-force torch.topk
    ranking, on a sample of real users. Returns a diagnostics dict rather
    than just printing, so both build_index.py and the test suite can assert
    on it precisely.

    Both sides are scored with no seen-item exclusion (seen_by_user={}),
    matching search()'s own no-exclusion contract -- apples to apples.

    Compared as sets, not strict rank order: exact float score ties are
    possible (if rare) between continuously-valued embeddings, and asserting
    strict order equality would make this flaky for no real benefit -- the
    property actually worth verifying is "did the same items come back",
    not "in the exact same tie-broken order".
    """
    sampled_users = list(user_ids)
    if n_sample_users is not None and n_sample_users < len(sampled_users):
        sampled_users = random.Random(seed).sample(sampled_users, n_sample_users)

    bruteforce_ranked = _score_and_rank(model, sampled_users, seen_by_user={}, device=device, n=k)

    model.eval()
    with torch.no_grad():
        uid_t = torch.tensor(sampled_users, dtype=torch.long, device=device)
        user_embs = model.user_tower(uid_t).cpu().numpy()
    model.train()

    faiss_ranked = search(index, user_embs, k=k)

    mismatched_user_ids = [
        uid
        for uid, bf, fs in zip(sampled_users, bruteforce_ranked, faiss_ranked)
        if set(bf) != set(fs)
    ]

    return {
        "n_users_checked": len(sampled_users),
        "n_mismatches": len(mismatched_user_ids),
        "mismatched_user_ids": mismatched_user_ids,
    }


# ---------------------------------------------------------------------------
# Smoke test -- self-contained synthetic data, no real checkpoint required.
# A full pipeline smoke test (real checkpoint -> real index -> real
# verification) lives in src.retrieval.build_index, which itself needs a
# preprocessed dataset (src.data.preprocess) and a trained checkpoint
# (src.training.train_two_tower) to have already run.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile

    rng = np.random.default_rng(42)
    item_embs = rng.standard_normal((20, 8)).astype(np.float32)
    index = build_index(item_embs)
    print(f"Built IndexFlatIP over {index.ntotal} items (d={index.d}).")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "smoke.faiss"
        save_index(index, path)
        reloaded = load_index(path)
        ranked = search(reloaded, item_embs[:2], k=3)
        print(f"Save/load round-trip through {path} OK.")
        print(f"Top-3 for query 0: {ranked[0]}  |  query 1: {ranked[1]}")
