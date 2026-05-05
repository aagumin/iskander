import pyarrow as pa

from client_python_arrow_flight import infer_batch


batch = pa.record_batch(
    [
        pa.array(["doc-1", "doc-2"], type=pa.utf8()),
        pa.array(["hello world", "arrow native inference"], type=pa.utf8()),
    ],
    names=["id", "text"],
)

print(infer_batch("grpc://127.0.0.1:50051", "text-embeddings", batch))
