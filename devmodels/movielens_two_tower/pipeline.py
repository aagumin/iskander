from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class MovieLensVocab:
    user_to_index: dict[str, int]
    movie_to_index: dict[str, int]

    def to_json(self) -> str:
        return json.dumps(
            {
                "user_to_index": self.user_to_index,
                "movie_to_index": self.movie_to_index,
                "num_users": len(self.user_to_index),
                "num_movies": len(self.movie_to_index),
            },
            indent=2,
            sort_keys=True,
        )


@dataclass(frozen=True)
class ExportPaths:
    onnx_path: Path
    metadata_path: Path
    vocab_path: Path


class TowerEncoder(nn.Module):
    def __init__(self, num_entities: int, embedding_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_entities, embedding_dim)
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, entity_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(entity_ids)
        projected = self.projection(embedded)
        return F.normalize(projected, dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_movies: int,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.user_tower = TowerEncoder(num_users, embedding_dim, hidden_dim)
        self.movie_tower = TowerEncoder(num_movies, embedding_dim, hidden_dim)

    def forward(
        self, user_ids: torch.Tensor, movie_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        user_embedding = self.user_tower(user_ids)
        movie_embedding = self.movie_tower(movie_ids)
        score = (user_embedding * movie_embedding).sum(dim=-1, keepdim=True)
        return score, user_embedding, movie_embedding


def export_bundle(
    model: TwoTowerModel,
    vocab: MovieLensVocab,
    output_dir: Path,
    example_user_ids: torch.Tensor,
    example_movie_ids: torch.Tensor,
) -> ExportPaths:
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = ExportPaths(
        onnx_path=output_dir / "two_tower.onnx",
        metadata_path=output_dir / "metadata.json",
        vocab_path=output_dir / "vocab.json",
    )

    model = model.eval()
    with torch.no_grad():
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="You are using the legacy TorchScript-based ONNX export.*",
                category=DeprecationWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message="The feature will be removed. Please remove usage of this function",
                category=DeprecationWarning,
            )
            torch.onnx.export(
                model,
                (example_user_ids, example_movie_ids),
                paths.onnx_path,
                input_names=["user_id", "movie_id"],
                output_names=["score", "user_embedding", "movie_embedding"],
                dynamic_axes={
                    "user_id": {0: "batch"},
                    "movie_id": {0: "batch"},
                    "score": {0: "batch"},
                    "user_embedding": {0: "batch"},
                    "movie_embedding": {0: "batch"},
                },
                opset_version=17,
                dynamo=False,
            )

    paths.vocab_path.write_text(vocab.to_json())
    paths.metadata_path.write_text(
        json.dumps(
            {
                "model_type": "two_tower",
                "embedding_dim": model.embedding_dim,
                "hidden_dim": model.hidden_dim,
                "num_users": len(vocab.user_to_index),
                "num_movies": len(vocab.movie_to_index),
                "inputs": ["user_id", "movie_id"],
                "outputs": ["score", "user_embedding", "movie_embedding"],
                "artifacts": {
                    "onnx": paths.onnx_path.name,
                    "vocab": paths.vocab_path.name,
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return paths
