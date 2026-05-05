import pyarrow as pa

from client_python_arrow_flight import infer_batch


user_features = pa.StructArray.from_arrays(
    [pa.array([0.1, 0.2], type=pa.float32())],
    names=["affinity"],
)
item_features = pa.StructArray.from_arrays(
    [pa.array([9.0, 4.0], type=pa.float32())],
    names=["quality"],
)
batch = pa.record_batch(
    [
        pa.array(["u1", "u1"], type=pa.utf8()),
        pa.array(["i1", "i2"], type=pa.utf8()),
        user_features,
        item_features,
    ],
    names=["user_id", "item_id", "user_features", "item_features"],
)

print(infer_batch("grpc://127.0.0.1:50051", "recommendation-rerank", batch))
