# Python Examples

Python examples are client-side only. Start the Rust Arrow Flight server first:

```bash
uv run devmodels/movielens_two_tower/train_two_tower.py
cargo run --release -p iskander-server --features onnx -- \
  --config examples/movielens-two-tower/config.toml
```

Run the PyArrow Flight client in another terminal:

```bash
uv run examples/python/client_python_arrow_flight.py
```

The client sends and receives Arrow `RecordBatch` data over Flight.

The other files in this directory show intended Arrow batch shapes for embeddings, tabular scoring, and recommendation reranking. They require matching configured models.
