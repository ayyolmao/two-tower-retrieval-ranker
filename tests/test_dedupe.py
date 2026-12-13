"""Unit tests for the (user, item) dedupe step in preprocessing.

Dedupe exists so the per-user leave-one-out split never holds out a track the
user already interacted with earlier: evaluation filters seen items, so such
a target would be unreachable for every model.
"""

import pandas as pd

from src.data.preprocess import dedupe_interactions, kcore_filter, user_time_split


def _frame(rows):
    """rows: list of (uid, item_id, timestamp)."""
    df = pd.DataFrame(rows, columns=["uid", "item_id", "timestamp"])
    df["is_organic"] = 1
    df["label"] = 1
    return df


def test_keeps_earliest_occurrence_per_user_item():
    # user 1 likes item 10 at t=1 and again at t=5 (re-like after unlike)
    df = _frame([(1, 10, 5), (1, 10, 1), (1, 11, 3)])
    out = dedupe_interactions(df)
    assert len(out) == 2
    assert out.loc[out["item_id"] == 10, "timestamp"].tolist() == [1]


def test_same_item_different_users_is_kept():
    df = _frame([(1, 10, 1), (2, 10, 1)])
    assert len(dedupe_interactions(df)) == 2


def test_no_duplicates_is_a_no_op():
    df = _frame([(1, 10, 1), (1, 11, 2), (2, 10, 3)])
    out = dedupe_interactions(df)
    assert sorted(map(tuple, out[["uid", "item_id", "timestamp"]].values.tolist())) == [
        (1, 10, 1), (1, 11, 2), (2, 10, 3),
    ]


def test_does_not_mutate_input():
    df = _frame([(1, 10, 5), (1, 10, 1)])
    dedupe_interactions(df)
    assert len(df) == 2


def test_tied_timestamps_are_deterministic():
    # Yambda bins time into 5s buckets, so ties happen; stable sort keeps
    # the original row order, so the first row in the input wins.
    df = _frame([(1, 10, 1), (1, 10, 1)])
    df["is_organic"] = [0, 1]
    out = dedupe_interactions(df)
    assert out["is_organic"].tolist() == [0]


def test_after_dedupe_held_out_items_never_repeat_train_or_val():
    # The bug this step fixes: user 1's newest event (t=6) is a re-like of
    # item 10, which is also in their history. Without dedupe it becomes the
    # test target; with dedupe, test/val/train items are disjoint per user.
    rows = [(1, 10, 1), (1, 11, 2), (1, 12, 3), (1, 13, 4), (1, 14, 5), (1, 10, 6)]
    raw_train, raw_val, raw_test = user_time_split(_frame(rows))
    assert raw_test["item_id"].tolist() == [10]  # the bug, reproduced
    assert 10 in set(raw_train["item_id"])

    train, val, test = user_time_split(dedupe_interactions(_frame(rows)))
    train_items, val_items, test_items = (set(s["item_id"]) for s in (train, val, test))
    assert test_items == {14}
    assert val_items == {13}
    assert not (test_items & (train_items | val_items))
    assert not (val_items & train_items)


def test_kcore_after_dedupe_counts_distinct_items():
    # User 1 has 5 events but only 2 distinct items: kept at k=2, dropped at
    # k=3. Without dedupe first, their 5 raw events would pass k=3.
    rows = [(1, 10, t) for t in range(4)] + [(1, 11, 9)]
    rows += [(2, 10, 1), (2, 11, 2), (2, 12, 3), (3, 10, 1), (3, 11, 2), (3, 12, 3)]
    out = kcore_filter(dedupe_interactions(_frame(rows)), k=2)
    out3 = kcore_filter(dedupe_interactions(_frame(rows)), k=3)
    assert 1 in set(out["uid"])
    assert 1 not in set(out3["uid"])
