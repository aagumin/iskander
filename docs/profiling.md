# Server Profiling

Iskander supports two practical profiling layers:

1. JSONL phase profiling on the server (validation vs inference timings per request).
2. CPU sampling (`samply`, `sample` on macOS, `perf` on Linux).

This document uses the current default example model: `devmodels/movielens_two_tower/artifacts/two_tower.onnx`.

## 1) Prepare model and build server

```bash
uv run devmodels/movielens_two_tower/train_two_tower.py
cargo build --release -p iskander-server --features onnx
```

## 2) JSONL phase profiling

Run server with JSONL metrics sink:

```bash
cargo run --release -p iskander-server --features onnx -- \
  --config examples/movielens-two-tower/config.toml \
  --profile-jsonl results/profiles/server-profile.jsonl \
  --profile-flush-every 100
```

`--profile-jsonl` is optional and disabled by default.  
`--profile-flush-every` controls how often buffered events are flushed to disk (1 = flush every request).

Each line in `server-profile.jsonl` is one `inference` event with fields such as:
- `request_id`
- `model_name`, `backend_name`
- `batch_rows`, `batch_columns`, `estimated_batch_bytes`
- `validation_duration_us`, `inference_duration_us`
- `outcome`, `error_kind`

Quick local sanity checks:

```bash
wc -l results/profiles/server-profile.jsonl
tail -n 5 results/profiles/server-profile.jsonl
```

## 3) CPU sampling with samply (recommended)

### macOS / Linux (record server process launched by samply)

Terminal 1:

```bash
samply record --save-only -o results/profiles/iskander-samply.json.gz -- \
  ./target/release/iskander-server \
  --config examples/movielens-two-tower/config.toml
```

Terminal 2 (generate load while server is running):

```bash
uv run python -c '
import pyarrow as pa
import pyarrow.flight as flight
client = flight.FlightClient("grpc://127.0.0.1:50051")
desc = flight.FlightDescriptor.for_path("movielens-two-tower")
user_ids = pa.array([42, 100, 7, 305], type=pa.int64())
movie_ids = pa.array([10, 150, 42, 999], type=pa.int64())
batch = pa.record_batch([user_ids, movie_ids], names=["user_id", "movie_id"])
for _ in range(5000):
    w, r = client.do_exchange(desc)
    w.begin(batch.schema); w.write_batch(batch); w.done_writing()
    r.read_all()
print("done")
'
```

After load finishes, stop Terminal 1 with `Ctrl+C` and open profile:

```bash
samply load results/profiles/iskander-samply.json.gz
```

## 4) Alternative CPU profilers

macOS:

```bash
sample "$(pgrep -n iskander-server)" 30 -file /tmp/iskander-server.sample.txt
```

Linux:

```bash
perf record -F 997 -g -- ./target/release/iskander-server \
  --config examples/movielens-two-tower/config.toml
perf report
```

## 5) What to share for bottleneck analysis

For analysis of narrow places, share:

1. `results/profiles/server-profile.jsonl`
2. `results/profiles/iskander-samply.json.gz` (or screenshot from speedscope view)
3. Exact load command and server command
4. Hardware and OS (for example: Apple M4, macOS version)

## Notes

- Profile in `--release` only.
- JSONL profiling adds lock/file I/O overhead on request path; do not compare profiled and unprofiled throughput directly.
- If you need deeper logs while profiling, set:
  `RUST_LOG=iskander_server=debug,iskander_core=debug`.
