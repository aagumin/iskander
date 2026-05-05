# Schema Contracts

Each model exposes a `ModelSchema` with input and output specs. Inputs define name, tensor dtype, shape, and whether the column is required. Outputs describe the batch returned by the backend.

For production ONNX serving, prefer storing this contract next to the model artifact as an Arrow schema manifest:

```toml
model_name = "dynamic-mlp"
version = "1"

[[inputs]]
name = "features"
dtype = "F32"
shape = [784]
required = true

[[outputs]]
name = "scores"
dtype = "F32"
shape = [10]
```

The server loads the manifest through `schema_path` or discovers `<model>.arrow.toml` next to the ONNX file. This manifest is the Arrow-facing API contract. It may be narrower or more stable than raw ONNX metadata, especially for dynamic dimensions that must become fixed-size Arrow list widths.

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
