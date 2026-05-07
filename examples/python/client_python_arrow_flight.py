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
    user_ids = pa.array([42, 100, 7, 305], type=pa.int64())
    movie_ids = pa.array([10, 150, 42, 999], type=pa.int64())
    batch = pa.record_batch(
        [user_ids, movie_ids],
        names=["user_id", "movie_id"],
    )
    print(infer_batch("grpc://127.0.0.1:50051", "movielens-two-tower", batch))
