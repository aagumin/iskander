import json

import onnx
import torch

from devmodels.movielens_two_tower.pipeline import (
    MovieLensVocab,
    TwoTowerModel,
    export_bundle,
)


def test_export_bundle_writes_expected_artifacts(tmp_path):
    vocab = MovieLensVocab(
        user_to_index={"u1": 0, "u2": 1},
        movie_to_index={"m1": 0, "m2": 1, "m3": 2},
    )
    model = TwoTowerModel(num_users=2, num_movies=3, embedding_dim=8, hidden_dim=16)

    paths = export_bundle(
        model=model,
        vocab=vocab,
        output_dir=tmp_path,
        example_user_ids=torch.tensor([0, 1], dtype=torch.long),
        example_movie_ids=torch.tensor([1, 2], dtype=torch.long),
    )

    assert paths.onnx_path.exists()
    assert paths.metadata_path.exists()
    assert paths.vocab_path.exists()

    metadata = json.loads(paths.metadata_path.read_text())
    assert metadata["model_type"] == "two_tower"
    assert metadata["embedding_dim"] == 8
    assert metadata["inputs"] == ["user_id", "movie_id"]
    assert metadata["outputs"] == ["score", "user_embedding", "movie_embedding"]

    exported = onnx.load(paths.onnx_path)
    input_names = [node.name for node in exported.graph.input]
    output_names = [node.name for node in exported.graph.output]

    assert input_names == ["user_id", "movie_id"]
    assert output_names == ["score", "user_embedding", "movie_embedding"]
