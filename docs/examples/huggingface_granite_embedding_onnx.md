# Hugging Face ONNX Example: Granite Embedding

This example runs a feature-extraction / embedding model from Hugging Face through the Arrow-native ONNX backend.

- Repository: `ibm-granite/granite-embedding-97m-multilingual-r2`
- Model family: Granite Embedding
- Embedding size: 384 dimensions
- Runtime: `ort 2.0.0-rc.12`
- Server backend: `onnx`
- Execution provider: `cpu`

The model is multilingual and intended for text embedding / retrieval-style workloads. Tokenization stays in the Python client. The Rust server receives already-tokenized Arrow tensors and runs ONNX Runtime.

## Arrow Schema

Transformer ONNX inputs are integer token tensors. This example fixes sequence length to 32 tokens in server config.

```text
input:
  input_ids: fixed_size_list<int64>[32]
  attention_mask: fixed_size_list<int64>[32]
  token_type_ids: fixed_size_list<int64>[32]  # only if the ONNX graph requires it

output:
  <model output>: fixed_size_list<float32>[384] or fixed_size_list<float32>[32 * 384]
```

If the ONNX graph returns token embeddings shaped `[batch, sequence, hidden]`, the example client uses the first token and L2-normalizes it. If it returns pooled embeddings shaped `[batch, hidden]`, the client uses them directly.

## Download

All Python commands use `uv`.

```bash
uv run examples/huggingface/granite-embedding-97m-multilingual-r2/download_model.py
```

This writes the ONNX model and tokenizer files under:

```text
models/huggingface/ibm-granite/granite-embedding-97m-multilingual-r2/
```

## Start Server

```bash
cargo run -p iskander-server --features onnx -- --config examples/huggingface/granite-embedding-97m-multilingual-r2/config.toml
```

## Run Client

```bash
uv run examples/huggingface/granite-embedding-97m-multilingual-r2/client.py
```

Or pass your own query/passages:

```bash
uv run examples/huggingface/granite-embedding-97m-multilingual-r2/client.py \
  "query: multilingual vector search" \
  "passage: Embedding models map text to dense vectors." \
  "passage: Tomatoes grow best in warm weather."
```

The client tokenizes text locally, builds Arrow `RecordBatch` input tensors, sends them over Arrow Flight `DoExchange`, receives embedding tensors, normalizes them, and prints similarity scores.

## Notes

This example exercises a more realistic ML serving boundary than the MNIST example:

- preprocessing/tokenization is client-side;
- the server handles typed tensor batches only;
- ONNX Runtime owns compute and hardware execution provider behavior;
- Arrow preserves the data-native batch interface.

For production embedding workloads, add model-specific pooling and normalization as either an ONNX graph export step or a postprocessor worker.
