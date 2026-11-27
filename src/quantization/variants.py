"""Compressed ONNX variants of an FP32 ONNX model (post-training, no retraining).

fp32                 baseline export
fp16                 all tensors in float16
int8_dynamic         int8 weights; activation ranges computed per input at run time
int8_static_pt       int8 weights and activations in QDQ format, MinMax calibration,
                     one weight scale per tensor
int8_static_pc       as above with one weight scale per output channel
int8_static_pc_pctl  per-channel with 99.999th-percentile instead of MinMax calibration
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import onnx
from onnxconverter_common import float16
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.data.imagenette import to_model_input

STATIC_VARIANTS = ("int8_static_pt", "int8_static_pc", "int8_static_pc_pctl")


class ArrayCalibrationReader(CalibrationDataReader):
    """Feeds uint8 images to ONNX Runtime's calibrator in batches."""

    def __init__(self, images_uint8: np.ndarray, batch_size: int):
        self.images, self.batch_size, self.pos = images_uint8, batch_size, 0

    def get_next(self):
        if self.pos >= len(self.images):
            return None
        batch = to_model_input(self.images[self.pos:self.pos + self.batch_size])
        self.pos += self.batch_size
        return {"input": batch}


def preprocessed_path(fp32_path: Path) -> Path:
    """Shape-inferred, cleaned-up copy of the model (ONNX Runtime's recommended pre-processing)."""
    prep = fp32_path.with_name(fp32_path.stem.replace("_fp32", "_prep") + ".onnx")
    if not prep.exists():
        try:
            quant_pre_process(str(fp32_path), str(prep))
        except Exception:  # symbolic shape inference fails on some graphs
            quant_pre_process(str(fp32_path), str(prep), skip_symbolic_shape=True)
    return prep


def static_calibration(variant: str, qcfg: dict) -> tuple[CalibrationMethod, dict]:
    """Calibration method and calibration options for a static variant."""
    if variant.endswith("_pctl"):
        # Histogram calibrators keep every activation in memory unless told to
        # fold them into the histogram every few batches.
        return CalibrationMethod.Percentile, {"CalibMaxIntermediateOutputs": 4}
    return CalibrationMethod[qcfg["calibration_method"]], {}


def build_variant(variant: str, fp32_path: Path, out_path: Path, calib_images: np.ndarray | None,
                  qcfg: dict, calibration_cache: Path | None = None) -> None:
    """Write `variant` of the model at `fp32_path` to `out_path`.

    `calibration_cache` (static variants only) stores the calibrated activation
    ranges as JSON so that other builds can reuse exactly the same ranges.
    """
    tmp = out_path.with_suffix(".tmp")  # write-then-rename: no half-written cache files

    if variant == "fp16":
        model = onnx.load(str(fp32_path))
        with warnings.catch_warnings():
            # one warning per tiny weight rounded to float16's smallest value: expected, and noisy
            warnings.filterwarnings("ignore", message=".*will be truncated to.*")
            # keep_io_types: callers keep feeding and receiving float32
            onnx.save(float16.convert_float_to_float16(model, keep_io_types=True), str(tmp))

    elif variant == "int8_dynamic":
        # ONNX Runtime's CPU ConvInteger kernel needs unsigned 8-bit weights.
        quantize_dynamic(str(preprocessed_path(fp32_path)), str(tmp), weight_type=QuantType.QUInt8)

    elif variant in STATIC_VARIANTS:
        method, extra = static_calibration(variant, qcfg)
        reader = ArrayCalibrationReader(calib_images, qcfg["calibration_batch_size"])
        quantize_static(
            str(preprocessed_path(fp32_path)), str(tmp), reader,
            quant_format=QuantFormat.QDQ,
            per_channel="_pc" in variant,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=method,
            extra_options=extra,
            calibration_cache_path=str(calibration_cache) if calibration_cache else None,
        )
    else:
        raise ValueError(f"unknown variant: {variant}")

    tmp.replace(out_path)
