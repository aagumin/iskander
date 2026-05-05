# /// script
# dependencies = ["numpy>=2", "onnx>=1.17", "pyarrow>=18", "transformers>=4.49"]
# ///

from pathlib import Path
import sys

import numpy as np
import onnx
import pyarrow as pa
import pyarrow.flight as flight
from transformers import AutoTokenizer


MODEL_DIR = Path("models/huggingface/ibm-granite/granite-embedding-97m-multilingual-r2")
MODEL_PATH = MODEL_DIR / "onnx" / "model.onnx"
MODEL_NAME = "granite-embedding-97m"
ENDPOINT = "grpc://127.0.0.1:50051"
MAX_LENGTH = 32


def load_graph() -> onnx.ModelProto:
    if not MODEL_PATH.exists():
        raise SystemExit(
            f"Model is missing: {MODEL_PATH}. Run `uv run examples/huggingface/granite-embedding-97m-multilingual-r2/download_model.py` first."
        )
    return onnx.load(MODEL_PATH)


def input_names(model: onnx.ModelProto) -> list[str]:
    return [item.name for item in model.graph.input]


def output_name(model: onnx.ModelProto) -> str:
    return model.graph.output[0].name


def hidden_size(model: onnx.ModelProto) -> int:
    dims = model.graph.output[0].type.tensor_type.shape.dim
    if dims and dims[-1].dim_value:
        return int(dims[-1].dim_value)
    raise SystemExit("Could not infer embedding hidden size from ONNX output shape")


def tokenize(texts: list[str], names: list[str]) -> dict[str, np.ndarray]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="np",
    )
    result: dict[str, np.ndarray] = {}
    for name in names:
        if name in encoded:
            result[name] = encoded[name].astype(np.int64)
        elif name == "token_type_ids":
            result[name] = np.zeros((len(texts), MAX_LENGTH), dtype=np.int64)
        else:
            raise SystemExit(f"Tokenizer did not produce required ONNX input: {name}")
    return result


def to_record_batch(encoded: dict[str, np.ndarray]) -> pa.RecordBatch:
    arrays = []
    names = []
    for name, values in encoded.items():
        flat = values.reshape(-1).astype(np.int64).tolist()
        arrays.append(pa.FixedSizeListArray.from_arrays(pa.array(flat, type=pa.int64()), MAX_LENGTH))
        names.append(name)
    return pa.RecordBatch.from_arrays(arrays, names=names)


def infer(batch: pa.RecordBatch) -> pa.Table:
    client = flight.FlightClient(ENDPOINT)
    descriptor = flight.FlightDescriptor.for_path(MODEL_NAME)
    writer, reader = client.do_exchange(descriptor)
    writer.begin(batch.schema)
    writer.write_batch(batch)
    writer.done_writing()
    return reader.read_all()


def extract_embeddings(table: pa.Table, name: str, rows: int, hidden: int) -> np.ndarray:
    column = table.column(name).combine_chunks()
    values = column.values.to_numpy(zero_copy_only=False)
    if values.size == rows * hidden:
        embeddings = values.reshape(rows, hidden)
    else:
        embeddings = values.reshape(rows, MAX_LENGTH, hidden)[:, 0, :]
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def main() -> None:
    model = load_graph()
    texts = sys.argv[1:] or [
        "query: how to serve ONNX models with Arrow Flight",
        "passage: Arrow Flight carries columnar batches over gRPC.",
        "passage: A sourdough starter needs flour and water.",
    ]
    encoded = tokenize(texts, input_names(model))
    table = infer(to_record_batch(encoded))
    embeddings = extract_embeddings(table, output_name(model), len(texts), hidden_size(model))

    query = embeddings[0]
    scores = embeddings[1:] @ query
    print("scores:")
    for text, score in sorted(zip(texts[1:], scores), key=lambda item: item[1], reverse=True):
        print(f"{score:.4f}\t{text}")


if __name__ == "__main__":
    main()
