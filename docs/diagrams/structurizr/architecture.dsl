workspace "Iskander" "High-performance Arrow Flight inference ML server" {
    !identifiers hierarchical

    model {
        arrowClient = person "Arrow Client" "PyArrow, Rust, JVM, or another Arrow Flight client that sends and receives RecordBatch data."

        modelArtifacts = softwareSystem "Model Artifacts" "Model files and optional Arrow schema sidecars." {
            onnxFile = container "model.onnx" "ONNX graph loaded by the ONNX backend." "ONNX"
            schemaSidecar = container "schema sidecar" "Optional Arrow/TOML manifest or inline Arrow IPC schema override." "Arrow schema / TOML"
        }

        iskander = softwareSystem "Iskander" "High-performance Arrow Flight inference ML server." {
            server = container "iskander-server" "Arrow Flight transport adapter and runtime orchestration." "Rust, tonic, Arrow Flight" {
                tags "Inbound Adapter"

                flightService = component "InferenceFlightService" "tonic gRPC Arrow Flight service." "Rust"
                flightFrontend = component "Flight Frontend" "Maps Flight descriptors, metadata, streams, and typed errors." "Rust"
                decoder = component "FlightData Decoder" "Decodes Arrow IPC FlightData into RecordBatch values." "arrow-flight, arrow-ipc"
                encoder = component "FlightData Encoder" "Encodes RecordBatch output back into FlightData." "arrow-flight, arrow-ipc"
                jsonlMetrics = component "JSONL MetricsSink" "Optional profiling sink for per-request timing events." "Rust"
            }

            core = container "iskander-core" "Inner hexagon: pure domain contracts, inference services, adapter-facing ports, and a small startup DTO layer currently still housed in core." "Rust crate" {
                tags "Core"

                domain = component "domain" "ModelSchema, Arrow schema contract, SecurityLimits, typed InferenceError, InferenceRequest, and InferenceResponse." "Rust"
                ports = component "ports" "InferenceBackend and MetricsSink traits implemented by adapters." "Rust traits"
                application = component "application" "CompiledSchemaValidator, BackendRegistry, and InferenceEngine steady-state inference services." "Rust"
                startupConfig = component "startup DTOs" "AppConfig, ModelConfig, and ServerConfig currently housed in core for bootstrap/config data shaping." "Rust"
            }

            backends = container "iskander-backends" "Outbound runtime adapters implementing inference and artifact loading." "Rust crate" {
                tags "Outbound Adapter"

                onnxBackend = component "ONNX Backend" "ONNX Runtime adapter. Owns Arrow to ORT input conversion, IoBinding, spawn_blocking, and Arrow output materialization." "Rust, ort"
                onnxPlan = component "ONNX ExecutionPlan" "Precomputed input names, column indexes, dtype checks, fixed-list widths, and output Arrow schema plans." "Rust"
                safetensorsLoader = component "SafeTensors Artifact Loader" "Metadata and tensor artifact loader. Not a compute runtime." "Rust, safetensors"
                torchWorker = component "Torch Worker Backend" "External worker abstraction for Python or C++ PyTorch processes." "Rust stub"
            }

            ortRuntime = container "ONNX Runtime" "Graph execution, execution providers, graph optimization, and device work." "Native library"
        }

        arrowClient -> iskander.server.flightService "DoExchange / GetSchema" "Arrow Flight gRPC"

        iskander.server.flightService -> iskander.server.flightFrontend "Delegates Flight request handling"
        iskander.server.flightFrontend -> iskander.server.decoder "Decode FlightData"
        iskander.server.decoder -> iskander.core.application "RecordBatch for validation and inference orchestration"
        iskander.core.application -> iskander.core.ports "Dispatches through InferenceBackend and MetricsSink ports"
        iskander.core.application -> iskander.server.jsonlMetrics "Records optional profile events"
        iskander.core.startupConfig -> iskander.core.application "Provides bootstrap-loaded configuration data"
        iskander.server.encoder -> arrowClient "FlightData response" "Arrow Flight gRPC"

        iskander.core.application -> iskander.core.domain "Uses domain contracts and typed errors"

        iskander.backends.onnxBackend -> iskander.core.ports "Implements InferenceBackend"
        iskander.backends.safetensorsLoader -> iskander.core.ports "Implements artifact/backend extension points"
        iskander.backends.torchWorker -> iskander.core.ports "Implements InferenceBackend stub"
        iskander.backends.onnxBackend -> iskander.backends.onnxPlan "Uses precomputed execution plan"
        iskander.backends.onnxPlan -> iskander.core.domain "Uses ModelSchema and Arrow schema contract"
        iskander.backends.onnxBackend -> iskander.ortRuntime "Runs session through spawn_blocking and IoBinding"
        modelArtifacts.onnxFile -> iskander.backends.onnxBackend "Loaded by"
        modelArtifacts.schemaSidecar -> iskander.core.domain "Builds ModelSchema"

        iskander.core.ports -> iskander.server.jsonlMetrics "MetricsSink implemented by"
        iskander.core.ports -> iskander.backends.onnxBackend "InferenceBackend implemented by"
    }

    views {
        systemContext iskander "architecture-system-context" {
            include *
            autolayout lr
            description "System context for Iskander as an Arrow-native inference server."
        }

        container iskander "architecture-containers" {
            include *
            autolayout lr
            description "Container view showing inbound adapters, the core hexagon, outbound backends, and external artifacts."
        }

        component iskander.core "architecture-core-hexagon" {
            include *
            autolayout lr
            description "Core component view. Dependencies point inward: adapters -> application -> domain, and adapters implement ports."
        }

        component iskander.server "architecture-server-adapter" {
            include *
            autolayout lr
            description "Rust Arrow Flight inbound adapter components."
        }

        component iskander.backends "architecture-backend-adapters" {
            include *
            autolayout lr
            description "Outbound runtime backend adapters."
        }

        styles {
            element "Person" {
                shape person
                background "#08427B"
                color "#FFFFFF"
            }

            element "Software System" {
                background "#1168BD"
                color "#FFFFFF"
            }

            element "Container" {
                background "#438DD5"
                color "#FFFFFF"
            }

            element "Component" {
                background "#85BBF0"
                color "#000000"
            }

            element "Inbound Adapter" {
                background "#D9EAD3"
                color "#000000"
            }

            element "Core" {
                background "#FFF2CC"
                color "#000000"
            }

            element "Outbound Adapter" {
                background "#F4CCCC"
                color "#000000"
            }
        }

        theme default
    }
}
