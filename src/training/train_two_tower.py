"""Train the two-tower retrieval model: in-batch negatives + explicit
negative sampling, sampled-softmax loss, brute-force eval against the
popularity baseline.

Defaults are the tuned settings (logQ correction + weight decay 1e-5,
50 epochs, best epoch picked by val/recall@100). In-batch negatives are
popularity-biased (popular items show up as negatives more often); logQ
(Yi et al. 2019) subtracts log expected sample count from each logit to
undo that. Reproduce the untuned v1 model with:
    --no-logq --weight-decay 1e-6 --epochs 20

Usage
-----
    python -m src.training.train_two_tower
    python -m src.training.train_two_tower --embedding-dim 32 --epochs 10
    python -m src.training.train_two_tower --no-logq --weight-decay 1e-6 --epochs 20   # v1

    A checkpoint is saved to artifacts/{event}_{size}/checkpoint.pt by default
    (pass --no-checkpoint to skip). src/retrieval/build_index.py loads it to
    export item embeddings and build a FAISS index.

Prerequisites
-------------
    data/processed/flat/50m/likes_{train,val,test}.parquet must exist AND
    have been generated with --split-strategy user_time (the default).
    Run python -m src.data.preprocess --event likes first if not.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.baselines.popularity import PopularityBaseline
from src.baselines.run_baselines import (
    _add_holdout_items,
    _build_eval_data,
    _build_seen_items,
    _check_split_strategy,
    _load_splits,
)
from src.data.negative_sampling import PopularityNegativeSampler, RandomNegativeSampler
from src.eval.metrics import evaluate
from src.models.two_tower import TwoTowerModel, sampled_softmax_loss
from src.training.experiment import get_experiment, log_metrics, start_run
from src.training.two_tower_dataset import InteractionDataset


def _score_and_rank(
    model,
    user_ids: list[int],
    seen_by_user: dict[int, frozenset[int]],
    device: torch.device,
    n: int = 100,
    eval_batch_size: int = 512,
) -> list[list[int]]:
    """Brute-force dot-product ranking against the full item catalog.

    Vectorized over the user axis (batched matmul against the full item
    embedding matrix), not a per-item/per-user Python loop. Seen-item
    exclusion is a small per-eval-batch loop over a dict (<= eval_batch_size
    iterations), matching run_baselines.py's dict-based seen_items access.
    No FAISS -- brute force over ~34K items is fine for this task.
    """
    model.eval()
    ranked_lists: list[list[int]] = []
    with torch.no_grad():
        item_embs = model.all_item_embeddings()  # (n_items, D)
        for start in range(0, len(user_ids), eval_batch_size):
            batch_uids = user_ids[start : start + eval_batch_size]
            uid_t = torch.tensor(batch_uids, dtype=torch.long, device=device)
            user_embs = model.user_tower(uid_t)  # (U, D)
            scores = user_embs @ item_embs.T  # (U, n_items)
            for row, uid in enumerate(batch_uids):
                seen = seen_by_user.get(uid, frozenset())
                if seen:
                    idx = torch.tensor(list(seen), dtype=torch.long, device=device)
                    scores[row, idx] = float("-inf")
            k = min(n, scores.shape[1])
            _, top_idx = torch.topk(scores, k=k, dim=1)
            ranked_lists.extend(top_idx.cpu().tolist())
    model.train()
    return ranked_lists


def evaluate_split(
    model,
    user_ids: list[int],
    relevant_sets: list[set[int]],
    seen_by_user: dict[int, frozenset[int]],
    device: torch.device,
    n: int = 100,
) -> dict[str, float]:
    """Mirrors run_baselines.py's _evaluate_model, vectorized scoring
    instead of a per-user model.recommend() loop."""
    ranked_lists = _score_and_rank(model, user_ids, seen_by_user, device, n=n)
    return evaluate(ranked_lists, relevant_sets, ks=(10, 100), metrics=("recall", "ndcg", "mrr"))


def _select_device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _snapshot_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Detached copy of the model's weights, safe from later optimizer steps.

    model.state_dict() alone returns references to the live parameter
    tensors; optimizer.step() updates those in place, so a "saved" best
    state would silently become the final weights.
    """
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _artifacts_dir(event: str, size: str) -> Path:
    """artifacts/{event}_{size}/ -- where checkpoints and, later, FAISS index
    build outputs (src/retrieval/build_index.py) are written. Shared between
    the two modules so the save-side and load-side path conventions can't
    drift apart."""
    return Path("artifacts") / f"{event}_{size}"


def _sample_explicit_negatives(
    neg_sampler: str,
    random_sampler: RandomNegativeSampler | None,
    popularity_sampler: PopularityNegativeSampler | None,
    user_idx_batch,
    n_negatives: int,
    pos_item_idx_batch,
    device: torch.device,
) -> torch.Tensor:
    """(B, K) or (B, 2K) int64 explicit-negative indices, K = n_negatives per
    sampler. 'both' concatenates random + popularity negatives per row."""
    user_np = user_idx_batch.cpu().numpy()
    pos_np = pos_item_idx_batch.cpu().numpy()

    parts = []
    if neg_sampler in ("random", "both"):
        parts.append(random_sampler.sample_batch(user_np, n_negatives, pos_np))
    if neg_sampler in ("popularity", "both"):
        parts.append(popularity_sampler.sample_batch(user_np, n_negatives, pos_np))

    neg_idx_np = np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
    return torch.from_numpy(neg_idx_np).to(device=device, dtype=torch.long)


def _log_q_tables(
    train_df,
    n_items: int,
    batch_size: int,
    neg_sampler: str,
    n_negatives: int,
    popularity_sampler: PopularityNegativeSampler | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-item log expected counts for logQ correction, both (n_items,).

    in-batch: a batch draws batch_size positives from the label==1 train
    rows, so item j's expected count is batch_size * freq_j / n_positives.
    explicit: the sum over active samplers of n_negatives * q_sampler(j)
    (uniform for 'random', the fitted (count+1)^0.75 probs for
    'popularity'). Approximate, since samplers also reject seen items.
    Clamped away from 0 so items that never occur stay finite.
    """
    pos = train_df.loc[train_df["label"] == 1, "item_idx"].to_numpy()
    freq = np.bincount(pos, minlength=n_items).astype(np.float64)
    in_batch = batch_size * freq / max(len(pos), 1)

    explicit = np.zeros(n_items, dtype=np.float64)
    if neg_sampler in ("random", "both"):
        explicit += n_negatives / n_items
    if neg_sampler in ("popularity", "both"):
        explicit += n_negatives * popularity_sampler.probs

    def _log(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.log(np.clip(x, 1e-12, None))).to(device=device, dtype=torch.float32)

    return _log(in_batch), _log(explicit)


def _run_name(
    embedding_dim: int, neg_sampler: str, weight_decay: float, logq: bool,
    normalize: bool, temperature: float, batch_size: int,
) -> str:
    """MLflow child-run name; settings that differ from v1 (wd 1e-6, no logQ,
    no normalize, t=1, batch 512) are appended."""
    name = f"two-tower-{embedding_dim}d-{neg_sampler}"
    if weight_decay != 1e-6:
        name += f"-wd{weight_decay:g}"
    if logq:
        name += "-logq"
    if normalize:
        name += f"-norm-t{temperature:g}"
    elif temperature != 1.0:
        name += f"-t{temperature:g}"
    if batch_size != 512:
        name += f"-b{batch_size}"
    return name


def run(
    event: str = "likes",
    size: str = "50m",
    fmt: str = "flat",
    root: str | Path = "data/processed",
    embedding_dim: int = 64,
    batch_size: int = 512,
    epochs: int = 50,
    lr: float = 1e-3,
    neg_sampler: str = "popularity",
    n_negatives: int = 5,
    eval_every: int = 1,
    seed: int = 42,
    checkpoint_path: str | Path | None = None,
    weight_decay: float = 1e-5,
    logq: bool = True,
    normalize: bool = False,
    temperature: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Train the two-tower model, evaluate on val+test, log to MLflow, and
    print a two-tower-vs-popularity-baseline comparison table.

    checkpoint_path: if given, model.state_dict() (+ enough metadata to
    reconstruct the model and reload the right splits) is torch.save'd here
    after training -- this is what src/retrieval/build_index.py later loads
    to export item embeddings and build a FAISS index. None (the default)
    skips saving, e.g. for fast test-only calls to run().

    Best-epoch selection: after training, the weights from the epoch with the
    highest val/recall@100 are restored before the test eval and checkpoint
    save, so the reported val metrics, test metrics and saved model all come
    from that one epoch (recorded as best_epoch). Ties keep the earlier epoch.

    Tuning knobs (defaults reproduce the original v1 model):
      weight_decay: Adam L2 penalty on both embedding tables.
      logq: Yi et al. 2019 sampling-bias correction (see _log_q_tables).
      normalize / temperature: L2-normalized towers (cosine) with logits
        divided by temperature; temperature also applies without normalize.

    Returns a nested dict: {model_name: {split/metric: value}}.
    """
    torch.manual_seed(seed)
    device = _select_device()

    print(f"Loading {event} splits from {Path(root) / fmt / size} … (device={device})")
    _check_split_strategy(event, size, fmt, root)
    train_df, val_df, test_df, vocab = _load_splits(event, size, fmt, root)
    n_users, n_items = vocab["n_users"], vocab["n_items"]
    print(f"  train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,}")
    print(f"  n_users={n_users:,}  n_items={n_items:,}")

    seen_by_user = _build_seen_items(train_df)
    seen_for_test = _add_holdout_items(seen_by_user, val_df)
    val_users, val_relevant = _build_eval_data(val_df)
    test_users, test_relevant = _build_eval_data(test_df)
    print(f"  eval users: val={len(val_users):,}  test={len(test_users):,}")

    random_sampler = None
    popularity_sampler = None
    if neg_sampler in ("random", "both"):
        random_sampler = RandomNegativeSampler(seed=seed)
        random_sampler.fit(train_df, n_users=n_users, n_items=n_items)
    if neg_sampler in ("popularity", "both"):
        popularity_sampler = PopularityNegativeSampler(seed=seed)
        popularity_sampler.fit(train_df, n_users=n_users, n_items=n_items)

    dataset = InteractionDataset(train_df)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model = TwoTowerModel(
        n_users=n_users, n_items=n_items, embedding_dim=embedding_dim, normalize=normalize
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    item_log_q = neg_item_log_q = None
    if logq:
        item_log_q, neg_item_log_q = _log_q_tables(
            train_df, n_items, batch_size, neg_sampler, n_negatives, popularity_sampler, device
        )

    get_experiment()
    all_results: dict[str, dict[str, float]] = {}

    with start_run("two-tower", tags={"event": event, "size": size}):
        with start_run(
            _run_name(embedding_dim, neg_sampler, weight_decay, logq, normalize, temperature, batch_size),
            nested=True,
            params={
                "embedding_dim": embedding_dim,
                "batch_size": batch_size,
                "learning_rate": lr,
                "epochs": epochs,
                "neg_sampler": neg_sampler,
                "n_negatives": n_negatives,
                "seed": seed,
                "weight_decay": weight_decay,
                "logq": logq,
                "normalize": normalize,
                "temperature": temperature,
            },
        ):
            best_val = float("-inf")
            best_epoch = None
            best_val_metrics = None
            best_state = None
            for epoch in range(epochs):
                step_losses = []
                for user_idx_batch, pos_item_idx_batch in loader:
                    user_idx_batch = user_idx_batch.to(device)
                    pos_item_idx_batch = pos_item_idx_batch.to(device)

                    neg_idx = _sample_explicit_negatives(
                        neg_sampler, random_sampler, popularity_sampler,
                        user_idx_batch, n_negatives, pos_item_idx_batch, device,
                    )

                    user_emb = model.user_tower(user_idx_batch)
                    pos_emb = model.item_tower(pos_item_idx_batch)
                    b, k = neg_idx.shape
                    neg_emb = model.item_tower(neg_idx.reshape(-1)).reshape(b, k, -1)

                    loss = sampled_softmax_loss(
                        user_emb, pos_emb, pos_item_idx_batch, neg_emb,
                        temperature=temperature,
                        in_batch_log_q=item_log_q[pos_item_idx_batch] if logq else None,
                        neg_log_q=neg_item_log_q[neg_idx] if logq else None,
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    step_losses.append(loss.item())

                epoch_loss = fmean(step_losses)
                print(f"  epoch {epoch + 1}/{epochs}  train/loss={epoch_loss:.4f}")
                log_metrics({"train/loss": epoch_loss}, step=epoch)

                if (epoch + 1) % eval_every == 0 or epoch == epochs - 1:
                    val_metrics = evaluate_split(model, val_users, val_relevant, seen_by_user, device)
                    log_metrics({f"val/{k}": v for k, v in val_metrics.items()}, step=epoch)
                    print(f"    val/recall@100={val_metrics['recall@100']:.4f}")
                    if val_metrics["recall@100"] > best_val:
                        best_val = val_metrics["recall@100"]
                        best_epoch = epoch + 1
                        best_val_metrics = val_metrics
                        best_state = _snapshot_state(model)
                        print(f"    ↑ new best (epoch {best_epoch})")

            model.load_state_dict(best_state)
            log_metrics({"best_epoch": best_epoch})
            print(f"Restored best epoch {best_epoch} (val/recall@100={best_val:.4f})")

            test_metrics = evaluate_split(model, test_users, test_relevant, seen_for_test, device)
            log_metrics({f"test/{k}": v for k, v in test_metrics.items()}, step=epochs - 1)

            all_results["two-tower"] = {
                **{f"val/{k}": v for k, v in best_val_metrics.items()},
                **{f"test/{k}": v for k, v in test_metrics.items()},
            }

            if checkpoint_path is not None:
                checkpoint_path = Path(checkpoint_path)
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "n_users": n_users,
                        "n_items": n_items,
                        "embedding_dim": embedding_dim,
                        "event": event,
                        "size": size,
                        "fmt": fmt,
                        "seed": seed,
                        "test_metrics": test_metrics,
                        "best_epoch": best_epoch,
                        "normalize": normalize,
                    },
                    checkpoint_path,
                )
                print(f"Saved checkpoint to {checkpoint_path}")

        # --- Popularity baseline, same splits, for an apples-to-apples comparison ---
        pop = PopularityBaseline()
        pop.fit(train_df)
        pop_val = evaluate(
            [pop.recommend(uid, n=100, seen_items=seen_by_user.get(uid, frozenset())) for uid in val_users],
            val_relevant, ks=(10, 100), metrics=("recall", "ndcg", "mrr"),
        )
        pop_test = evaluate(
            [pop.recommend(uid, n=100, seen_items=seen_for_test.get(uid, frozenset())) for uid in test_users],
            test_relevant, ks=(10, 100), metrics=("recall", "ndcg", "mrr"),
        )
        all_results["popularity"] = {
            **{f"val/{k}": v for k, v in pop_val.items()},
            **{f"test/{k}": v for k, v in pop_test.items()},
        }

    # --- Print comparison table ---
    col_order = [
        "val/recall@100", "val/ndcg@10", "val/mrr@10",
        "test/recall@100", "test/ndcg@10", "test/mrr@10",
    ]
    header = f"{'Model':<20}" + "".join(f"{c:>18}" for c in col_order)
    print("\n" + header)
    print("-" * len(header))
    for model_name, results in all_results.items():
        row = f"{model_name:<20}" + "".join(f"{results.get(c, float('nan')):>18.4f}" for c in col_order)
        print(row)
    print()

    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the two-tower retrieval model.")
    parser.add_argument("--event", default="likes")
    parser.add_argument("--size", default="50m")
    parser.add_argument("--type", dest="fmt", default="flat")
    parser.add_argument("--root", default="data/processed")
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--neg-sampler", choices=["random", "popularity", "both"], default="popularity",
        help="'both' draws --n-negatives from EACH sampler, for an effective K = 2 * n_negatives.",
    )
    parser.add_argument("--n-negatives", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint-path", default=None,
        help="Override the default artifacts/{event}_{size}/checkpoint.pt save location.",
    )
    parser.add_argument(
        "--no-checkpoint", dest="save_checkpoint", action="store_false", default=True,
        help="Skip saving a checkpoint (faster dev runs with no disk I/O side effect).",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument(
        "--logq", action=argparse.BooleanOptionalAction, default=True,
        help="logQ sampling-bias correction (on by default; --no-logq disables).",
    )
    parser.add_argument("--normalize", action="store_true", help="L2-normalize tower outputs (cosine).")
    parser.add_argument("--temperature", type=float, default=1.0, help="Divide logits by this in the loss.")
    args = parser.parse_args()

    checkpoint_path = None
    if args.save_checkpoint:
        checkpoint_path = args.checkpoint_path or (_artifacts_dir(args.event, args.size) / "checkpoint.pt")

    run(
        event=args.event,
        size=args.size,
        fmt=args.fmt,
        root=args.root,
        embedding_dim=args.embedding_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        neg_sampler=args.neg_sampler,
        n_negatives=args.n_negatives,
        eval_every=args.eval_every,
        seed=args.seed,
        checkpoint_path=checkpoint_path,
        weight_decay=args.weight_decay,
        logq=args.logq,
        normalize=args.normalize,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
