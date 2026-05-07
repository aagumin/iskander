from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import onnxruntime as ort
from mlserver import MLModel
from mlserver.codecs import NumpyCodec
from mlserver.types import InferenceRequest, InferenceResponse
from mlserver.utils import get_model_uri


def build_session_options(config: Mapping[str, object] | None) -> ort.SessionOptions:
    values = {} if config is None else dict(config)
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(values.get("intra_op_num_threads", 4))
    options.inter_op_num_threads = int(values.get("inter_op_num_threads", 1))
    options.execution_mode = (
        ort.ExecutionMode.ORT_PARALLEL
        if bool(values.get("parallel_execution", False))
        else ort.ExecutionMode.ORT_SEQUENTIAL
    )
    options.graph_optimization_level = _graph_optimization_level(
        str(values.get("optimization_level", "level3"))
    )
    options.enable_mem_pattern = bool(values.get("memory_pattern", True))
    return options


def _graph_optimization_level(level: str) -> ort.GraphOptimizationLevel:
    normalized = level.lower()
    mapping = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "level1": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "level2": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "level3": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    try:
        return mapping[normalized]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported optimization_level {level!r}. Expected one of: disable, level1, level2, level3."
        ) from exc


class MovieLensTwoTowerRuntime(MLModel):
    async def load(self) -> bool:
        model_uri = await get_model_uri(self._settings)
        parameters = self._settings.parameters
        extra = None if parameters is None else parameters.extra
        self._session = ort.InferenceSession(
            model_uri,
            providers=["CPUExecutionProvider"],
            sess_options=build_session_options(extra),
        )
        self._output_names = [output.name for output in self._session.get_outputs()]
        return True

    async def predict(self, payload: InferenceRequest) -> InferenceResponse:
        inputs = {
            request_input.name: np.asarray(
                self.decode(request_input, default_codec=NumpyCodec),
                dtype=np.int64,
            ).reshape(-1)
            for request_input in payload.inputs
        }
        outputs = self._session.run(self._output_names, inputs)
        return InferenceResponse(
            model_name=self.name,
            outputs=[
                NumpyCodec.encode_output(name=name, payload=value)
                for name, value in zip(self._output_names, outputs)
            ],
        )
