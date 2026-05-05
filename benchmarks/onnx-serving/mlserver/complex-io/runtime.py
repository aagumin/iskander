from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from mlserver import MLModel
from mlserver.codecs import NumpyCodec
from mlserver.types import InferenceRequest, InferenceResponse


class OnnxRuntime(MLModel):
    async def load(self) -> bool:
        parameters = self.settings.parameters
        uri = getattr(parameters, "uri", None) if parameters else None
        model_path = Path(uri or "model.onnx")
        if not model_path.is_absolute():
            model_path = Path(__file__).parent / model_path
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(os.getenv("ORT_INTRA_THREADS", "4"))
        options.inter_op_num_threads = int(os.getenv("ORT_INTER_THREADS", "1"))
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.ready = True
        return self.ready

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        inputs = {
            request_input.name: np.asarray(NumpyCodec.decode_input(request_input))
            for request_input in payload.inputs
        }
        output_names = self._requested_output_names(payload)
        values = self._session.run(output_names, inputs)
        outputs = [
            NumpyCodec.encode_output(name, np.asarray(value))
            for name, value in zip(output_names, values)
        ]
        return InferenceResponse(id=payload.id, model_name=self.name, outputs=outputs)

    def _requested_output_names(self, payload: InferenceRequest) -> list[str]:
        if payload.outputs:
            return [output.name for output in payload.outputs]
        return [output.name for output in self._session.get_outputs()]
