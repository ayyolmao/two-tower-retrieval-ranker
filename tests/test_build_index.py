"""Integration-lite test for src/retrieval/build_index.py's orchestration:
checkpoint loading -> embedding export -> FAISS index build -> idx2item
reverse mapping -> brute-force verification, wired together end to end.

An entirely synthetic checkpoint + vocab + test-split parquet is written to
tmp_path -- no real data or trained model needed, consistent with every
other test file in this repo. This is the test that catches path-wiring
bugs (default artifact-path derivation, vocab lookups) that
tests/test_faiss_index.py's pure-function tests can't reach.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
import torch

from src.models.two_tower import TwoTowerModel
from src.retrieval import build_index as build_index_module
from src.retrieval.faiss_index import load_idx2item, load_index


def _write_synthetic_split(root, event="likes", size="50m", fmt="flat", n_users=5, n_items=8):
    """Writes {event}_test.parquet, {event}_vocab.json, {event}_split_meta.json
    under root/fmt/size/, matching src.data.preprocess's output layout."""
    split_dir = root / fmt / size
    split_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.DataFrame(
        {
            "user_idx": list(range(n_users)),
            "item_idx": [i % n_items for i in range(n_users)],
            "timestamp": [1000 + i for i in range(n_users)],
            "is_organic": [1] * n_users,
            "label": [1] * n_users,
        }
    )
    test_df.to_parquet(split_dir / f"{event}_test.parquet", index=False)

    vocab = {
        "user2idx": {str(2000 + i): i for i in range(n_users)},
        "item2idx": {str(1000 + i): i for i in range(n_items)},
        "n_users": n_users,
        "n_items": n_items,
    }
    (split_dir / f"{event}_vocab.json").write_text(json.dumps(vocab))
    (split_dir / f"{event}_split_meta.json").write_text(json.dumps({"strategy": "user_time"}))


def _write_checkpoint(path, event="likes", size="50m", fmt="flat", n_users=5, n_items=8, embedding_dim=4):
    model = TwoTowerModel(n_users=n_users, n_items=n_items, embedding_dim=embedding_dim)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "n_users": n_users,
            "n_items": n_items,
            "embedding_dim": embedding_dim,
            "event": event,
            "size": size,
            "fmt": fmt,
            "seed": 42,
            "test_metrics": {},
        },
        path,
    )


class TestRun:
    def test_produces_expected_artifacts(self, tmp_path):
        root = tmp_path / "data" / "processed"
        _write_synthetic_split(root, n_users=5, n_items=8)

        checkpoint_path = tmp_path / "artifacts" / "checkpoint.pt"
        _write_checkpoint(checkpoint_path, n_users=5, n_items=8, embedding_dim=4)

        out_dir = tmp_path / "out"
        result = build_index_module.run(
            event="likes",
            size="50m",
            fmt="flat",
            root=root,
            checkpoint_path=checkpoint_path,
            index_path=out_dir / "index.faiss",
            idx2item_path=out_dir / "idx2item.json",
            embeddings_path=out_dir / "item_embeddings.npy",
            k=10,
            n_sample_users=5,
            seed=42,
        )

        assert (out_dir / "index.faiss").exists()
        assert (out_dir / "idx2item.json").exists()
        assert (out_dir / "item_embeddings.npy").exists()

        index = load_index(out_dir / "index.faiss")
        assert index.ntotal == 8
        assert index.d == 4

        idx2item = load_idx2item(out_dir / "idx2item.json")
        assert idx2item == {i: 1000 + i for i in range(8)}

        assert result["n_users_checked"] == 5
        assert result["n_mismatches"] == 0

    def test_missing_checkpoint_raises_clear_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="checkpoint"):
            build_index_module.run(
                checkpoint_path=tmp_path / "nope.pt",
                index_path=tmp_path / "index.faiss",
            )
