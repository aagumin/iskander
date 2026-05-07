#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy>=2.1",
#   "onnx>=1.17",
#   "onnxruntime>=1.18",
#   "pandas>=2.2",
#   "torch>=2.4",
# ]
# ///

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if REPO_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, REPO_ROOT.as_posix())

from devmodels.movielens_two_tower.pipeline import (
    MovieLensVocab,
    TwoTowerModel,
    export_bundle,
)


MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


@dataclass(frozen=True)
class TrainingArtifacts:
    output_dir: Path
    onnx_path: Path
    metadata_path: Path
    vocab_path: Path
    summary_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a simple MovieLens two-tower retrieval model and export it to ONNX."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("devmodels/movielens_two_tower/artifacts"),
        help="Where ONNX and metadata artifacts will be written.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("devmodels/movielens_two_tower/data"),
        help="Where the MovieLens dataset archive will be cached and extracted.",
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--negatives-per-positive", type=int, default=1)
    parser.add_argument("--min-rating", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def download_movielens_small(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive_path = cache_dir / "ml-latest-small.zip"
    extract_root = cache_dir / "ml-latest-small"
    ratings_path = extract_root / "ratings.csv"

    if ratings_path.exists():
        return ratings_path

    if not archive_path.exists():
        urllib.request.urlretrieve(MOVIELENS_URL, archive_path)

    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(cache_dir)

    return ratings_path


def load_positive_pairs(ratings_path: Path, min_rating: float) -> pd.DataFrame:
    ratings = pd.read_csv(ratings_path)
    positives = ratings.loc[ratings["rating"] >= min_rating, ["userId", "movieId"]].copy()
    positives["userId"] = positives["userId"].astype(str)
    positives["movieId"] = positives["movieId"].astype(str)
    return positives.drop_duplicates(ignore_index=True)


def build_vocab(pairs: pd.DataFrame) -> MovieLensVocab:
    users = sorted(pairs["userId"].unique().tolist(), key=int)
    movies = sorted(pairs["movieId"].unique().tolist(), key=int)
    return MovieLensVocab(
        user_to_index={user_id: idx for idx, user_id in enumerate(users)},
        movie_to_index={movie_id: idx for idx, movie_id in enumerate(movies)},
    )


def sample_training_rows(
    pairs: pd.DataFrame,
    vocab: MovieLensVocab,
    negatives_per_positive: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    all_movie_ids = list(vocab.movie_to_index.keys())

    watched_by_user: dict[str, set[str]] = {}
    for row in pairs.itertuples(index=False):
        watched_by_user.setdefault(row.userId, set()).add(row.movieId)

    user_indices: list[int] = []
    movie_indices: list[int] = []
    labels: list[float] = []

    for row in pairs.itertuples(index=False):
        user_idx = vocab.user_to_index[row.userId]
        positive_movie_idx = vocab.movie_to_index[row.movieId]
        user_indices.append(user_idx)
        movie_indices.append(positive_movie_idx)
        labels.append(1.0)

        seen = watched_by_user[row.userId]
        for _ in range(negatives_per_positive):
            negative_movie = rng.choice(all_movie_ids)
            while negative_movie in seen:
                negative_movie = rng.choice(all_movie_ids)
            user_indices.append(user_idx)
            movie_indices.append(vocab.movie_to_index[negative_movie])
            labels.append(0.0)

    return (
        torch.tensor(user_indices, dtype=torch.long),
        torch.tensor(movie_indices, dtype=torch.long),
        torch.tensor(labels, dtype=torch.float32),
    )


def train_model(
    model: TwoTowerModel,
    user_ids: torch.Tensor,
    movie_ids: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    epochs: int,
    learning_rate: float,
) -> list[float]:
    dataset = TensorDataset(user_ids, movie_ids, labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()
    losses: list[float] = []

    model.train()
    for _ in range(epochs):
        running_loss = 0.0
        examples = 0
        for batch_user_ids, batch_movie_ids, batch_labels in loader:
            optimizer.zero_grad()
            logits, _, _ = model(batch_user_ids, batch_movie_ids)
            loss = loss_fn(logits.squeeze(-1), batch_labels)
            loss.backward()
            optimizer.step()

            batch_size_actual = batch_labels.size(0)
            running_loss += loss.item() * batch_size_actual
            examples += batch_size_actual
        losses.append(running_loss / max(1, examples))

    return losses


def verify_onnx_export(
    onnx_path: Path,
    model: TwoTowerModel,
    example_user_ids: torch.Tensor,
    example_movie_ids: torch.Tensor,
) -> dict[str, float]:
    session = ort.InferenceSession(onnx_path.as_posix(), providers=["CPUExecutionProvider"])
    ort_outputs = session.run(
        None,
        {
            "user_id": example_user_ids.cpu().numpy(),
            "movie_id": example_movie_ids.cpu().numpy(),
        },
    )
    with torch.no_grad():
        torch_outputs = model(example_user_ids, example_movie_ids)

    score_diff = float(
        np.max(np.abs(ort_outputs[0] - torch_outputs[0].cpu().numpy()))
    )
    user_diff = float(
        np.max(np.abs(ort_outputs[1] - torch_outputs[1].cpu().numpy()))
    )
    movie_diff = float(
        np.max(np.abs(ort_outputs[2] - torch_outputs[2].cpu().numpy()))
    )
    return {
        "score_max_abs_diff": score_diff,
        "user_embedding_max_abs_diff": user_diff,
        "movie_embedding_max_abs_diff": movie_diff,
    }


def train_and_export(args: argparse.Namespace) -> TrainingArtifacts:
    set_seed(args.seed)

    ratings_path = download_movielens_small(args.cache_dir)
    pairs = load_positive_pairs(ratings_path, min_rating=args.min_rating)
    vocab = build_vocab(pairs)
    user_ids, movie_ids, labels = sample_training_rows(
        pairs=pairs,
        vocab=vocab,
        negatives_per_positive=args.negatives_per_positive,
        seed=args.seed,
    )

    model = TwoTowerModel(
        num_users=len(vocab.user_to_index),
        num_movies=len(vocab.movie_to_index),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
    )
    epoch_losses = train_model(
        model=model,
        user_ids=user_ids,
        movie_ids=movie_ids,
        labels=labels,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
    )

    example_user_ids = user_ids[:16]
    example_movie_ids = movie_ids[:16]
    export_paths = export_bundle(
        model=model,
        vocab=vocab,
        output_dir=args.output_dir,
        example_user_ids=example_user_ids,
        example_movie_ids=example_movie_ids,
    )
    onnx_diffs = verify_onnx_export(
        onnx_path=export_paths.onnx_path,
        model=model.eval(),
        example_user_ids=example_user_ids,
        example_movie_ids=example_movie_ids,
    )

    summary_path = args.output_dir / "training_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "dataset": "ml-latest-small",
                "positive_rows": len(pairs),
                "training_examples": len(labels),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "embedding_dim": args.embedding_dim,
                "hidden_dim": args.hidden_dim,
                "negatives_per_positive": args.negatives_per_positive,
                "epoch_losses": epoch_losses,
                "onnx_verification": onnx_diffs,
            },
            indent=2,
            sort_keys=True,
        )
    )

    return TrainingArtifacts(
        output_dir=args.output_dir,
        onnx_path=export_paths.onnx_path,
        metadata_path=export_paths.metadata_path,
        vocab_path=export_paths.vocab_path,
        summary_path=summary_path,
    )


def main() -> None:
    args = parse_args()
    artifacts = train_and_export(args)
    print(
        json.dumps(
            {
                "output_dir": artifacts.output_dir.as_posix(),
                "onnx_path": artifacts.onnx_path.as_posix(),
                "metadata_path": artifacts.metadata_path.as_posix(),
                "vocab_path": artifacts.vocab_path.as_posix(),
                "summary_path": artifacts.summary_path.as_posix(),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
