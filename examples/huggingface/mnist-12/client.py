# /// script
# dependencies = ["huggingface_hub>=0.26", "numpy>=2", "onnx>=1.17", "pillow>=11", "pyarrow>=18"]
# ///

from pathlib import Path
import sys

import numpy as np
import onnx
import pyarrow as pa
import pyarrow.flight as flight
from PIL import Image, ImageOps


MODEL_PATH = Path("models/huggingface/onnxmodelzoo/mnist-12/mnist-12.onnx")
MODEL_NAME = "mnist-12"
ENDPOINT = "grpc://127.0.0.1:50051"


def input_name() -> str:
    model = onnx.load(MODEL_PATH)
    return model.graph.input[0].name


def output_name() -> str:
    model = onnx.load(MODEL_PATH)
    return model.graph.output[0].name


def image_to_mnist_vector(path: str | None) -> list[float]:
    if path:
        image = Image.open(path).convert("L")
        image = ImageOps.fit(image, (28, 28))
        array = np.asarray(image, dtype=np.float32) / 255.0
    else:
        array = np.zeros((28, 28), dtype=np.float32)
        array[5:23, 11:17] = 1.0
        array[19:23, 7:21] = 1.0
    return array.reshape(-1).astype(np.float32).tolist()


def infer(vector: list[float]) -> pa.Table:
    name = input_name()
    values = pa.array(vector, type=pa.float32())
    image = pa.FixedSizeListArray.from_arrays(values, 784)
    batch = pa.RecordBatch.from_arrays([image], names=[name])

    client = flight.FlightClient(ENDPOINT)
    descriptor = flight.FlightDescriptor.for_path(MODEL_NAME)
    writer, reader = client.do_exchange(descriptor)
    writer.begin(batch.schema)
    writer.write_batch(batch)
    writer.done_writing()
    return reader.read_all()


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit(
            f"Model is missing: {MODEL_PATH}. Run `uv run examples/huggingface/mnist-12/download_model.py` first."
        )
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    table = infer(image_to_mnist_vector(image_path))
    logits = table.column(output_name()).combine_chunks().values.to_numpy()
    prediction = int(np.argmax(logits))
    print(f"prediction={prediction}")
    print(table)


if __name__ == "__main__":
    main()
