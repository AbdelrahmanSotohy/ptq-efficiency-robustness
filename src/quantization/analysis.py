"""Building blocks for the INT8 follow-up study (scripts/run_followup.py).

All static builds reuse one calibration per model and method (a JSON range cache),
so different recipes differ only in what they quantize, never in the measured ranges.
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.calibrate import create_calibrator, save_tensors_data
from onnxruntime.quantization.registry import QDQRegistry, QLinearOpsRegistry

from src.quantization.variants import ArrayCalibrationReader

LAYER_OPS = ("Conv", "Gemm")
METHODS = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
           "percentile": CalibrationMethod.Percentile}


# ----------------------------------------------------------------------------- layers
def list_layers(model_path: Path) -> list[dict]:
    """Conv and Gemm nodes in graph order, each with a coarse layer type and its block."""
    graph = onnx.load(str(model_path)).graph
    layers = []
    for node in graph.node:
        if node.op_type not in LAYER_OPS:
            continue
        group = next((a.i for a in node.attribute if a.name == "group"), 1)
        if node.op_type == "Gemm":
            kind = "classifier"
        elif "/fc1/" in node.name or "/fc2/" in node.name:
            kind = "squeeze-excitation"
        elif group > 1:
            kind = "depthwise"
        elif not layers:
            kind = "first conv"
        else:
            kind = "pointwise"
        block = re.search(r"features\.(\d+)", node.name)
        layers.append({"index": len(layers), "layer": node.name, "kind": kind,
                       "block": f"features.{block.group(1)}" if block else "classifier"})
    return layers


def float_unit(model_path: Path, layer: str) -> list[str]:
    """Nodes to exclude so that `layer` runs in FP32 with FP32 inputs and outputs.

    In QDQ format a tensor is quantized whenever its producer or any of its readers
    is quantized, so excluding the layer alone would still quantize its activations.
    For both the layer's input and its output, the producer and every reader are
    excluded too (activation functions, residual additions, other branches).
    """
    graph = onnx.load(str(model_path)).graph
    node = next(n for n in graph.node if n.name == layer)
    producers = {out: n.name for n in graph.node for out in n.output}
    unit = {layer}
    for tensor in (node.input[0], node.output[0]):
        if tensor in producers:
            unit.add(producers[tensor])
        unit.update(n.name for n in graph.node if tensor in n.input)
    return sorted(unit)


def runs_in_float(model_path: Path, layer: str) -> bool:
    """True if `layer` reads and writes unquantized tensors in a built QDQ model."""
    graph = onnx.load(str(model_path)).graph
    node = next(n for n in graph.node if n.name == layer)
    producers = {out: n.op_type for n in graph.node for out in n.output}
    reads_dq = producers.get(node.input[0]) == "DequantizeLinear"
    weight_dq = producers.get(node.input[1]) == "DequantizeLinear"
    writes_q = any(n.op_type == "QuantizeLinear" and node.output[0] in n.input for n in graph.node)
    return not (reads_dq or weight_dq or writes_q)


def count_float_layers(model_path: Path) -> tuple[int, int]:
    """(Conv/Gemm layers with unquantized weights, all Conv/Gemm layers) in a QDQ model."""
    graph = onnx.load(str(model_path)).graph
    producers = {out: n.op_type for n in graph.node for out in n.output}
    layers = [n for n in graph.node if n.op_type in LAYER_OPS]
    n_float = sum(producers.get(n.input[1]) != "DequantizeLinear" for n in layers)
    return n_float, len(layers)


def stem_tensors(model_path: Path) -> dict[str, str]:
    """Output of the first conv, and the input of the second conv (after the activation)."""
    graph = onnx.load(str(model_path)).graph
    convs = [n for n in graph.node if n.op_type == "Conv"]
    return {"first conv output": convs[0].output[0], "second conv input": convs[1].input[0]}


def activation_ranges(model_path: Path, tensors: dict[str, str], images: np.ndarray,
                      batch_size: int) -> list[dict]:
    """Per-tensor and per-channel ranges of intermediate activations on `images`.

    ONNX Runtime quantizes activations with one scale per tensor, so a tensor whose
    full range is far wider than its typical channel leaves those channels only a
    few 8-bit steps.
    """
    import onnxruntime as ort

    from src.data.imagenette import to_model_input

    model = onnx.load(str(model_path))
    for name in tensors.values():
        model.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT,
                                                                     None))
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    names = list(tensors.values())
    batches = [sess.run(names, {"input": to_model_input(images[i:i + batch_size])})
               for i in range(0, len(images), batch_size)]
    rows = []
    for k, label in enumerate(tensors):
        x = np.concatenate([b[k] for b in batches])
        low, high = float(x.min()), float(x.max())
        step = (high - low) / 255
        channel_max = np.abs(x).max(axis=(0, 2, 3))
        dead = channel_max < 1e-3  # channels that are always (almost) zero lose nothing
        live = channel_max[~dead]
        rows.append({"tensor": label, "min": round(low, 2), "max": round(high, 2),
                     "int8_step": round(step, 4), "channels": len(channel_max),
                     "dead_channels": int(dead.sum()),
                     "largest_channel_absmax": round(float(channel_max.max()), 2),
                     "median_channel_absmax": round(float(np.median(live)), 3),
                     "range_over_median_channel": round((high - low) / float(np.median(live)), 1),
                     "live_channels_below_one_step": int((live < step).sum())})
    return rows


# ------------------------------------------------------------------------ calibration
def entropy_calibration(prep_path: Path, calib_images: np.ndarray, cache_path: Path,
                        batch_size: int, num_bins: int, num_quantized_bins: int) -> None:
    """KL-divergence (entropy) calibration with an explicit histogram size.

    quantize_static cannot pass the bin counts to the entropy calibrator, and with
    its defaults (128 bins, 128 quantized bins) the threshold search has a single
    candidate, the full range, so it reproduces MinMax exactly.
    """
    op_types = sorted(set(QLinearOpsRegistry) | set(QDQRegistry))
    with tempfile.TemporaryDirectory(dir=cache_path.parent) as tmp:
        calibrator = create_calibrator(
            prep_path, op_types, augmented_model_path=str(Path(tmp) / "augmented.onnx"),
            calibrate_method=CalibrationMethod.Entropy,
            extra_options={"num_bins": num_bins, "num_quantized_bins": num_quantized_bins})
        # Feed a few batches at a time: the calibrator keeps raw activations until it
        # folds them into its histograms at the end of each collect_data call.
        chunk = 2 * batch_size
        for start in range(0, len(calib_images), chunk):
            calibrator.collect_data(ArrayCalibrationReader(calib_images[start:start + chunk],
                                                           batch_size))
        save_tensors_data(calibrator.compute_data(), cache_path)
        del calibrator


def quantize_from_cache(prep_path: Path, out_path: Path, cache_path: Path, method: str, *,
                        per_channel: bool = True, weight_bits: int = 8, activation_bits: int = 8,
                        nodes_to_quantize: list[str] | None = None,
                        nodes_to_exclude: list[str] | None = None,
                        op_types_to_quantize: list[str] | None = None) -> None:
    """Static QDQ quantization using previously calibrated ranges."""
    weight_type = {8: QuantType.QInt8, 16: QuantType.QInt16}[weight_bits]
    activation_type = {8: QuantType.QUInt8, 16: QuantType.QUInt16}[activation_bits]
    tmp = out_path.with_suffix(".tmp")
    quantize_static(
        str(prep_path), str(tmp), None,
        quant_format=QuantFormat.QDQ,
        per_channel=per_channel,
        weight_type=weight_type,
        activation_type=activation_type,
        calibrate_method=METHODS[method],
        calibration_cache_path=str(cache_path),
        nodes_to_quantize=nodes_to_quantize,
        nodes_to_exclude=nodes_to_exclude,
        op_types_to_quantize=op_types_to_quantize,
        # 16-bit QuantizeLinear needs ONNX Runtime's own operator domain at opset 17
        extra_options={"UseQDQContribOps": 16 in (weight_bits, activation_bits)},
    )
    tmp.replace(out_path)


# ----------------------------------------------------------------------- weight-only
def fake_quantize(w: np.ndarray, per_channel: bool) -> np.ndarray:
    """Symmetric 8-bit round trip (quantize, then dequantize) of a weight tensor.

    Scales are per output channel (axis 0, true for both Conv and the exported Gemm
    weights) or one for the whole tensor.
    """
    axes = tuple(range(1, w.ndim)) if per_channel else None
    max_abs = np.abs(w).max(axis=axes, keepdims=per_channel)
    scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(w.dtype)
    return (np.clip(np.rint(w / scale), -127, 127) * scale).astype(w.dtype)


def quantize_weights_only(fp32_path: Path, out_path: Path, per_channel: bool) -> None:
    """FP32 model whose Conv/Gemm weights carry exactly the error of 8-bit storage.

    Activations stay in floating point, which isolates the effect of weight quantization.
    """
    model = onnx.load(str(fp32_path))
    initializers = {init.name: init for init in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type in LAYER_OPS:
            init = initializers[node.input[1]]
            w = fake_quantize(numpy_helper.to_array(init), per_channel)
            init.CopyFrom(numpy_helper.from_array(w, init.name))
    tmp = out_path.with_suffix(".tmp")
    onnx.save(model, str(tmp))
    tmp.replace(out_path)
