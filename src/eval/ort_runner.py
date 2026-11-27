"""ONNX Runtime CPU inference helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.data.imagenette import to_model_input


def make_session(model_path: Path, threads: int, spinning: bool = True) -> ort.InferenceSession:
    """CPU-only session with a fixed number of threads.

    spinning=False stops idle worker threads from busy-waiting. The accuracy
    stages keep several sessions (one per variant) alive at once; with spinning
    on, their idle threads would fight the active session for CPU cores.
    Latency measurements use one session per process with ORT's default (on).
    """
    so = ort.SessionOptions()
    if not spinning:
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.intra_op_num_threads = threads       # threads used inside one operator
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3               # errors only
    return ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])


def predict_top5(sess: ort.InferenceSession, images_uint8: np.ndarray,
                 batch_size: int) -> np.ndarray:
    """Return the 5 highest-scoring class indices per image, best first: int16 [N,5]."""
    name = sess.get_inputs()[0].name
    out = []
    for i in range(0, len(images_uint8), batch_size):
        logits = sess.run(None, {name: to_model_input(images_uint8[i:i + batch_size])})[0]
        out.append(np.argsort(-logits.astype(np.float32), axis=1, kind="stable")[:, :5])
    return np.concatenate(out).astype(np.int16)
