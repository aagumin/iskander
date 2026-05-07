# MovieLens Two-Tower ONNX Example

This folder contains a small retrieval-oriented `two-tower` recommender trained on MovieLens `ml-latest-small` and exported as a single ONNX graph.

## What gets exported

- `two_tower.onnx`: ONNX graph with inputs `user_id`, `movie_id`
- `metadata.json`: model shape and artifact metadata
- `vocab.json`: string ID to embedding index mappings
- `training_summary.json`: training loss and ONNX verification summary

## Inputs and outputs

Inputs:

- `user_id`: `int64[batch]`
- `movie_id`: `int64[batch]`

Outputs:

- `score`: `float32[batch, 1]`
- `user_embedding`: `float32[batch, embedding_dim]`
- `movie_embedding`: `float32[batch, embedding_dim]`

## Train and export

```bash
uv run devmodels/movielens_two_tower/train_two_tower.py
```

Artifacts are written by default to `devmodels/movielens_two_tower/artifacts/`.
