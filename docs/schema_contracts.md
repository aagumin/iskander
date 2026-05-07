# Schema Contracts

Each model exposes a `ModelSchema` with input and output specs. Inputs define name, tensor dtype, shape, and whether the column is required. Outputs describe the batch returned by the backend.

For production ONNX serving, the default path is auto-inference from ONNX Runtime metadata. For tensor-only graphs, Iskander reads `Session::inputs()` and `Session::outputs()`, maps ONNX dtypes to `TensorDType`, drops the leading batch dimension, and uses `fixed_sequence_length` when a dynamic non-batch dimension must become an Arrow `fixed_size_list` width.

When you need a narrower or more stable public Arrow contract than raw ONNX metadata, the CLI/config path can still store the contract next to the model artifact as an Arrow schema manifest:

```toml
model_name = "privacy-filter"
version = "q4f16-s128"

[[inputs]]
name = "input_ids"
dtype = "I64"
shape = [128]
required = true

[[inputs]]
name = "attention_mask"
dtype = "I64"
shape = [128]
required = true

[[outputs]]
name = "logits"
dtype = "F32"
shape = [128, 33]
```

The server loads the manifest through `schema_path` or discovers `<model>.arrow.toml` next to the ONNX file. This manifest is an override for the Arrow-facing API contract. It may be narrower or more stable than raw ONNX metadata, especially for dynamic dimensions that must become fixed-size Arrow list widths.

Any external tool that wants to override the inferred Arrow contract can prepare the same schema as Arrow IPC bytes. The important part is the Arrow field metadata:

```python
import pyarrow as pa

input_schema = pa.schema([
    pa.field("input_ids", pa.list_(pa.int64(), 128), nullable=False),
    pa.field("attention_mask", pa.list_(pa.int64(), 128), nullable=False),
])

output_schema = pa.schema([
    pa.field(
        "logits",
        pa.list_(pa.float32(), 128 * 33),
        nullable=False,
        metadata={b"iskander.tensor.shape": b"[128,33]"},
    ),
])
```

Before passing schemas to Rust, normalize them and store Iskander-specific tensor metadata in the Arrow field metadata:

```text
iskander.tensor.shape = "[4,8]"
iskander.tensor.required = "true"
```

For one-dimensional tensors, `pa.list_(dtype, N)` is enough and the schema metadata can record `iskander.tensor.shape = "[N]"`. For flattened higher-rank tensors, keep the physical Arrow field as `fixed_size_list` and set `iskander.tensor.shape` explicitly. In the example above, Arrow physically carries `context` as `fixed_size_list<float32>[32]`, while Iskander keeps the logical tensor shape `[4,8]` in metadata for validation and backend planning.

Arrow schema generation is fallible. Tensor shapes used for Arrow `fixed_size_list` columns must contain positive fixed dimensions. Dynamic dimensions such as `-1` and invalid widths such as `0` are rejected unless the ONNX loader can replace a dynamic non-batch axis with `fixed_sequence_length`. The server no longer silently creates `fixed_size_list[0]` for invalid shapes.

The validator checks required columns, unknown columns, Arrow dtype compatibility, fixed-size list dimensions, row count, estimated bytes, column count, nested depth, and string/binary byte limits.

Current dtype mapping:

| Tensor dtype | Arrow dtype |
| --- | --- |
| `F32` | `Float32` |
| `F64` | `Float64` |
| `I32` | `Int32` |
| `I64` | `Int64` |
| `U8` | `UInt8` |
| `Bool` | `Boolean` |
| `Utf8` | `Utf8` or `LargeUtf8` |

Embeddings should use `fixed_size_list<float32>[N]`, for example `fixed_size_list<float32>[768]`.

Recommendation workloads can use `struct` columns for `user_features` and `item_features`, but nested depth limits still apply.

Unknown columns are rejected in the MVP. Schema evolution should happen through explicit model versions. Nullable fields are allowed by Arrow schema, while `required` means the column itself must be present.

Clients can discover schemas over Flight:

```text
FlightDescriptor.for_path(model_name, "input")
FlightDescriptor.for_path(model_name, "output")
```

The server returns the corresponding Arrow IPC schema through `get_schema`.
