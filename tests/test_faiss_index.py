"""Unit tests for src/retrieval/faiss_index.py.

Uses the same hand-set embeddings as tests/test_two_tower_eval.py's
_hand_set_model (item0=1.0, item1=0.5, item2=2.0, item3=-0.5, item4=-1.0 dot
product against a [1,0] query -> descending order [2,0,1,3,4]) so the two
test files' expectations are cross-checkable against each other. Pins:
  * build_index produces a real IndexFlatIP over the given catalog
  * search ranks by descending inner product, matching _score_and_rank's
    brute-force order exactly, and returns plain Python ints
  * save/load round-trips preserve search results
  * load_idx2item casts JSON's string keys back to int
  * verify_against_brute_force reports zero mismatches against
    src.training.train_two_tower's own brute-force ranking, both on a small
    hand-set model and at a moderate random-embedding scale
"""

from __future__ import annotations

import json

import faiss
import numpy as np
import pytest
import torch

from src.models.two_tower import TwoTowerModel
from src.retrieval.faiss_index import (
    build_index,
    load_idx2item,
    load_index,
    save_index,
    search,
    verify_against_brute_force,
)


def _hand_set_item_embeddings() -> np.ndarray:
    """5 items, D=2. Dot product against query [1, 0]: item0=1.0, item1=0.5,
    item2=2.0, item3=-0.5, item4=-1.0 -> descending order [2, 0, 1, 3, 4]."""
    return np.array(
        [
            [1.0, 0.0],   # item0 -> 1.0
            [0.5, 0.0],   # item1 -> 0.5
            [2.0, 0.0],   # item2 -> 2.0
            [-0.5, 0.0],  # item3 -> -0.5
            [-1.0, 0.0],  # item4 -> -1.0
        ],
        dtype=np.float32,
    )


class TestBuildIndex:
    def test_returns_flat_ip_index_with_correct_ntotal_and_dim(self):
        embs = _hand_set_item_embeddings()
        index = build_index(embs)
        assert isinstance(index, faiss.IndexFlatIP)
        assert index.ntotal == 5
        assert index.d == 2

    def test_accepts_float64_input_without_error(self):
        # numpy's default float dtype is float64; build_index must cast, not crash.
        embs = _hand_set_item_embeddings().astype(np.float64)
        index = build_index(embs)
        assert index.ntotal == 5


class TestSearch:
    def test_ranks_by_descending_inner_product(self):
        index = build_index(_hand_set_item_embeddings())
        query = np.array([[1.0, 0.0]], dtype=np.float32)
        ranked = search(index, query, k=5)
        assert ranked == [[2, 0, 1, 3, 4]]

    def test_respects_k_cap(self):
        index = build_index(_hand_set_item_embeddings())
        query = np.array([[1.0, 0.0]], dtype=np.float32)
        ranked = search(index, query, k=2)
        assert ranked == [[2, 0]]

    def test_returns_list_of_lists_of_python_ints(self):
        index = build_index(_hand_set_item_embeddings())
        query = np.array([[1.0, 0.0]], dtype=np.float32)
        ranked = search(index, query, k=3)
        assert isinstance(ranked, list)
        assert isinstance(ranked[0], list)
        assert isinstance(ranked[0][0], int)


class TestSaveLoadIndex:
    def test_round_trip_preserves_search_results(self, tmp_path):
        index = build_index(_hand_set_item_embeddings())
        query = np.array([[1.0, 0.0]], dtype=np.float32)
        before = search(index, query, k=5)

        path = tmp_path / "index.faiss"
        save_index(index, path)
        assert path.exists()

        reloaded = load_index(path)
        after = search(reloaded, query, k=5)
        assert before == after

    def test_load_missing_index_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="does_not_exist.faiss"):
            load_index(tmp_path / "does_not_exist.faiss")


class TestLoadIdx2Item:
    def test_json_string_keys_cast_back_to_int(self, tmp_path):
        path = tmp_path / "idx2item.json"
        path.write_text(json.dumps({"0": 1001, "1": 1002}))

        idx2item = load_idx2item(path)

        assert idx2item == {0: 1001, 1: 1002}
        assert all(isinstance(k, int) for k in idx2item)


def _hand_set_model() -> TwoTowerModel:
    """Matches tests/test_two_tower_eval.py's _hand_set_model exactly."""
    model = TwoTowerModel(n_users=1, n_items=5, embedding_dim=2)
    model.user_tower.embedding.weight.data = torch.tensor([[1.0, 0.0]])
    model.item_tower.embedding.weight.data = torch.tensor(
        [
            [1.0, 0.0],
            [0.5, 0.0],
            [2.0, 0.0],
            [-0.5, 0.0],
            [-1.0, 0.0],
        ]
    )
    return model


class TestVerifyAgainstBruteForce:
    def test_exact_match_on_small_synthetic_model(self):
        model = _hand_set_model()
        with torch.no_grad():
            item_embs = model.all_item_embeddings().cpu().numpy()
        index = build_index(item_embs)

        result = verify_against_brute_force(
            model, index, user_ids=[0], device=torch.device("cpu"), k=5
        )

        assert result["n_users_checked"] == 1
        assert result["n_mismatches"] == 0
        assert result["mismatched_user_ids"] == []

    def test_moderate_scale_random_embeddings_match(self):
        torch.manual_seed(0)
        n_users, n_items, embedding_dim = 100, 1000, 32
        model = TwoTowerModel(n_users=n_users, n_items=n_items, embedding_dim=embedding_dim)
        with torch.no_grad():
            item_embs = model.all_item_embeddings().cpu().numpy()
        index = build_index(item_embs)

        result = verify_against_brute_force(
            model,
            index,
            user_ids=list(range(n_users)),
            device=torch.device("cpu"),
            k=50,
            n_sample_users=25,
            seed=42,
        )

        assert result["n_users_checked"] == 25
        assert result["n_mismatches"] == 0
