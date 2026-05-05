import pyarrow as pa
import pyarrow.flight as flight


def infer_batch(endpoint: str, model_name: str, batch: pa.RecordBatch) -> pa.Table:
    client = flight.FlightClient(endpoint)
    descriptor = flight.FlightDescriptor.for_path(model_name)
    options = flight.FlightCallOptions()
    writer, reader = client.do_exchange(descriptor, options)
    writer.begin(batch.schema)
    writer.write_batch(batch)
    writer.done_writing()
    return reader.read_all()


if __name__ == "__main__":
    batch = pa.record_batch(
        [
            pa.array(["a", "b"], type=pa.utf8()),
            pa.array([1.0, 2.0], type=pa.float32()),
            pa.array([3.0, 4.0], type=pa.float32()),
        ],
        names=["id", "feature_1", "feature_2"],
    )
    print(infer_batch("grpc://127.0.0.1:50051", "mock-embeddings", batch))
