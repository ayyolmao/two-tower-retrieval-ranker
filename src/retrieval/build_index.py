"""Load a trained two-tower checkpoint, export its item embeddings, build a
FAISS index, and verify it against brute-force ranking on real test-split
users.

Only the test split + vocab are loaded here (not train/val) -- unlike
train_two_tower.py/run_baselines.py, this script needs real user IDs to
sample for verify_against_brute_force and the item2idx vocab to build the
idx2item reverse mapping, nothing else, so loading the full (much larger)
train split would be pure waste.

Usage
-----
    python -m src.retrieval.build_index --event likes --size 50m

Prerequisites
-------------
    A checkpoint must already exist. Train one first (checkpointing is on
    by default, saved to artifacts/{event}_{size}/checkpoint.pt):
        python -m src.data.preprocess --event likes
        python -m src.training.train_two_tower --event likes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.baselines.run_baselines import _build_eval_data, _check_split_strategy
from src.data.preprocess import _processed_path, _vocab_path
from src.models.two_tower import TwoTowerModel
from src.retrieval.faiss_index import build_index, save_index, verify_against_brute_force
from src.training.train_two_tower import _artifacts_dir


def _build_idx2item(item2idx: dict[str, int]) -> dict[int, int]:
    """Invert the forward item2idx vocab mapping (raw item id -> contiguous
    idx) into idx2item (contiguous idx -> raw item id), for mapping FAISS's
    integer results back to real item IDs at serving time. Pure function, no
    file I/O, so it's trivially testable without a real vocab file on disk."""
    return {idx: int(raw_id) for raw_id, idx in item2idx.items()}


def run(
    event: str = "likes",
    size: str = "50m",
    fmt: str = "flat",
    root: str | Path = "data/processed",
    checkpoint_path: str | Path | None = None,
    index_path: str | Path | None = None,
    idx2item_path: str | Path | None = None,
    embeddings_path: str | Path | None = None,
    k: int = 100,
    n_sample_users: int | None = 200,
    seed: int = 42,
) -> dict:
    """Export item embeddings from a trained checkpoint, build+save a FAISS
    IndexFlatIP, persist an idx2item reverse mapping, and verify the index
    against brute-force ranking on a sample of real test-split users.

    Returns verify_against_brute_force's diagnostics dict. Raises
    RuntimeError if any sampled user's FAISS results diverge from
    brute-force, so a regression here is CI-catchable, not something to
    eyeball in printed output (mirrors _check_split_strategy's own
    raise-on-integrity-problem pattern).
    """
    artifacts_dir = _artifacts_dir(event, size)
    checkpoint_path = Path(checkpoint_path) if checkpoint_path else artifacts_dir / "checkpoint.pt"
    index_path = Path(index_path) if index_path else artifacts_dir / "index.faiss"
    idx2item_path = Path(idx2item_path) if idx2item_path else artifacts_dir / "idx2item.json"
    embeddings_path = Path(embeddings_path) if embeddings_path else artifacts_dir / "item_embeddings.npy"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No checkpoint at {checkpoint_path}. Train one first: "
            f"python -m src.training.train_two_tower --event {event} --size {size}"
        )

    # Deliberately CPU, not train_two_tower._select_device()'s MPS/CPU choice:
    # FAISS itself is CPU-only and the forward passes here are a handful of
    # embedding lookups, so MPS buys nothing. (An MPS-trained checkpoint
    # reloads onto CPU fine via map_location.)
    device = torch.device("cpu")
    print(f"Loading checkpoint from {checkpoint_path} (device={device}) …")
    ckpt = torch.load(checkpoint_path, map_location=device)

    model = TwoTowerModel(
        n_users=ckpt["n_users"],
        n_items=ckpt["n_items"],
        embedding_dim=ckpt["embedding_dim"],
        normalize=ckpt.get("normalize", False),  # older checkpoints predate this key
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(
        f"  n_users={ckpt['n_users']:,}  n_items={ckpt['n_items']:,}  "
        f"embedding_dim={ckpt['embedding_dim']}"
    )

    print("Exporting item embeddings …")
    with torch.no_grad():
        item_embs = model.all_item_embeddings().cpu().numpy().astype(np.float32)
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, item_embs)
    print(f"  saved {item_embs.shape} to {embeddings_path}")

    print("Building FAISS IndexFlatIP …")
    index = build_index(item_embs)
    save_index(index, index_path)
    print(f"  saved index ({index.ntotal} vectors, d={index.d}) to {index_path}")

    # Fall back to this script's own event/size/fmt if the checkpoint predates
    # these fields being saved -- keeps older checkpoints loadable.
    vocab_event = ckpt.get("event", event)
    vocab_size = ckpt.get("size", size)
    vocab_fmt = ckpt.get("fmt", fmt)

    print(f"Loading {vocab_event}/{vocab_size}/{vocab_fmt} test split + vocab …")
    _check_split_strategy(vocab_event, vocab_size, vocab_fmt, root)
    test_df = pd.read_parquet(_processed_path(vocab_event, "test", vocab_size, vocab_fmt, root))
    vocab = json.loads(_vocab_path(vocab_event, vocab_size, vocab_fmt, root).read_text())

    print("Building idx2item reverse mapping …")
    idx2item = _build_idx2item(vocab["item2idx"])
    idx2item_path.parent.mkdir(parents=True, exist_ok=True)
    idx2item_path.write_text(json.dumps({str(idx_key): v for idx_key, v in idx2item.items()}))
    print(f"  saved {len(idx2item):,} entries to {idx2item_path}")

    print("Verifying FAISS results against brute-force …")
    test_users, _ = _build_eval_data(test_df)
    result = verify_against_brute_force(
        model, index, test_users, device, k=k, n_sample_users=n_sample_users, seed=seed
    )
    if result["n_mismatches"] == 0:
        print(
            f"  FAISS IndexFlatIP results match brute-force exactly on "
            f"{result['n_users_checked']} sampled users."
        )
    else:
        raise RuntimeError(
            f"FAISS results diverged from brute-force for "
            f"{result['n_mismatches']}/{result['n_users_checked']} users: "
            f"{result['mismatched_user_ids']}"
        )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export item embeddings from a trained checkpoint and build a FAISS index."
    )
    parser.add_argument("--event", default="likes")
    parser.add_argument("--size", default="50m")
    parser.add_argument("--type", dest="fmt", default="flat")
    parser.add_argument("--root", default="data/processed")
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--index-path", default=None)
    parser.add_argument("--idx2item-path", default=None)
    parser.add_argument("--embeddings-path", default=None)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--n-sample-users", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run(
        event=args.event,
        size=args.size,
        fmt=args.fmt,
        root=args.root,
        checkpoint_path=args.checkpoint_path,
        index_path=args.index_path,
        idx2item_path=args.idx2item_path,
        embeddings_path=args.embeddings_path,
        k=args.k,
        n_sample_users=args.n_sample_users,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
