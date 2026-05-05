# Hugging Face ONNX Example: MNIST-12

This example runs a real ONNX Runtime backend with a model from Hugging Face:

- Repository: `onnxmodelzoo/mnist-12`
- File: `mnist-12.onnx`
- Runtime: `ort 2.0.0-rc.12`
- Server backend: `onnx`
- Execution provider: `cpu`

The model expects one grayscale MNIST image as `float32` tensor shaped `[1, 1, 28, 28]` and returns logits shaped `[1, 10]`.

Arrow representation:

```text
input:
  <model input name>: fixed_size_list<float32>[784]

output:
  <model output name>: fixed_size_list<float32>[10]
```

The ONNX backend flattens the Arrow fixed-size list back into tensor shape `[batch, 1, 28, 28]`.

## Download

All Python commands use `uv`.

```bash
uv run examples/huggingface/mnist-12/download_model.py
```

This writes:

```text
models/huggingface/onnxmodelzoo/mnist-12/mnist-12.onnx
```

## Start Server

```bash
cargo run -p iskander-server --features onnx -- --config examples/huggingface/mnist-12/config.toml
```

## Run Client

Use the generated synthetic digit:

```bash
uv run examples/huggingface/mnist-12/client.py
```

Or pass a local image:

```bash
uv run examples/huggingface/mnist-12/client.py path/to/digit.png
```

The client reads the ONNX graph to discover the real input and output names, builds a `RecordBatch`, sends it over Arrow Flight `DoExchange`, and prints the predicted class plus the logits table.

## Notes

This is a minimal real-model example. It intentionally uses CPU execution provider because it works everywhere. For GPU-backed execution, configure the ONNX backend with providers such as `cuda` or `tensorrt` and build `ort`/ONNX Runtime with the corresponding provider support.
