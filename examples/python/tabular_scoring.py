import pyarrow as pa

from client_python_arrow_flight import infer_batch


batch = pa.record_batch(
    [
        pa.array(["acct-1", "acct-2"], type=pa.utf8()),
        pa.array([0.5, 0.7], type=pa.float32()),
        pa.array([10.0, 20.0], type=pa.float32()),
    ],
    names=["entity_id", "feature_1", "feature_2"],
)

print(infer_batch("grpc://127.0.0.1:50051", "tabular-scoring", batch))
