from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from xgo_ai_portfolio.vision.tflite_types import Classification


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "OpenCV is required for Demo B. Install with: pip install -e .[demo-b]"
        ) from exc
    return cv2


def _require_tflite_interpreter():
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore

        return Interpreter
    except ImportError:
        pass

    try:
        import tensorflow as tf  # type: ignore

        return tf.lite.Interpreter
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "TFLite runtime not found. Install one of:\n"
            "- Windows: pip install tensorflow\n"
            "- Raspberry Pi/Linux: pip install tflite-runtime\n"
        ) from exc


def _parse_labels_text(text: str) -> list[str]:
    """
    Parses common label-file formats into a flat list of labels.

    Supported formats include:
    - One label per line: "cat"
    - Indexed labels: "0 cat" or "0,cat"

    Args:
        text (str): Raw label-file content.

    Returns:
        list[str]: A list of labels where index matches the class id.
    """
    labels_by_id: dict[int, str] = {}
    fallback: list[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue

        # Common formats:
        #  - "0 label"
        #  - "0,label"
        if "," in line:
            left, right = line.split(",", 1)
            if left.strip().isdigit():
                labels_by_id[int(left.strip())] = right.strip()
                continue

        parts = re.split(r"\s+", line, maxsplit=1)
        if len(parts) == 2 and parts[0].isdigit():
            labels_by_id[int(parts[0])] = parts[1].strip()
            continue

        fallback.append(line)

    if labels_by_id:
        max_i = max(labels_by_id)
        out = [f"id_{i}" for i in range(max_i + 1)]
        for i, name in labels_by_id.items():
            if 0 <= i < len(out):
                out[i] = name
        return out

    return fallback


def _load_labels_from_model_metadata(model_path: Path) -> list[str]:
    """
    Attempts to read labels embedded in a TFLite model via metadata.

    This is useful for models like EfficientNet/EfficientDet that ship label files
    as "associated files" in model metadata (as used by `tflite_support.task`).

    Args:
        model_path (Path): Path to a `.tflite` model file.

    Returns:
        list[str]: Parsed labels, or an empty list if metadata/labels are unavailable.
    """
    try:
        from tflite_support.metadata import MetadataDisplayer  # type: ignore
    except Exception:
        return []

    try:
        displayer = MetadataDisplayer.with_model_file(str(model_path))
        names = list(displayer.get_associated_file_names())
        if not names:
            return []

        preferred = None
        for n in names:
            ln = n.lower()
            if ln in ("labels.txt", "labelmap.txt", "label_map.txt"):
                preferred = n
                break

        candidate = preferred
        if candidate is None:
            for n in names:
                if n.lower().endswith(".txt"):
                    candidate = n
                    break

        if candidate is None:
            return []

        buf = displayer.get_associated_file_buffer(candidate)
        text = buf.decode("utf-8", errors="ignore")
        return _parse_labels_text(text)
    except Exception:
        return []


def _load_labels(labels_path: Optional[str | Path]) -> list[str]:
    """
    Loads labels from a text file.

    Args:
        labels_path (Optional[str | Path]): Path to labels file.

    Returns:
        list[str]: Parsed labels.
    """
    if labels_path is None:
        return []

    path = Path(labels_path)
    if not path.exists():
        raise FileNotFoundError(f"Labels file not found: {path}")
    return _parse_labels_text(path.read_text(encoding="utf-8"))


def _dequantize(values: np.ndarray, *, scale: float, zero_point: int) -> np.ndarray:
    return (values.astype(np.float32) - float(zero_point)) * float(scale)


@dataclass
class TFLiteClassifierConfig:
    model_path: str | Path
    labels_path: Optional[str | Path] = None
    top_k: int = 3
    score_threshold: float = 0.0
    num_threads: int = 4
    input_mean: float = 127.5
    input_std: float = 127.5


class TFLiteImageClassifier:
    def __init__(self, config: TFLiteClassifierConfig):
        model_path = Path(config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                "Put a .tflite model under models/ and pass --model, e.g.:\n"
                "  xgo-ai tflite-demo --mode classify --model models/your_model.tflite"
            )

        Interpreter = _require_tflite_interpreter()
        self._interpreter = Interpreter(model_path=str(model_path), num_threads=config.num_threads)
        self._interpreter.allocate_tensors()

        self._input_details = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()

        if len(self._input_details) != 1:
            raise ValueError(
                f"Expected 1 input tensor, got {len(self._input_details)} (model: {model_path})"
            )
        if len(self._output_details) < 1:
            raise ValueError(f"Expected >=1 output tensor (model: {model_path})")

        self._labels = _load_labels(config.labels_path)
        if not self._labels and config.labels_path is None:
            self._labels = _load_labels_from_model_metadata(model_path)
        self._top_k = int(config.top_k)
        self._score_threshold = float(config.score_threshold)
        self._input_mean = float(config.input_mean)
        self._input_std = float(config.input_std)

    def classify(self, frame_bgr) -> list[Classification]:
        cv2 = _require_cv2()

        input_info = self._input_details[0]
        input_index = int(input_info["index"])
        _, in_h, in_w, in_c = [int(x) for x in input_info["shape"]]
        if in_c != 3:
            raise ValueError(f"Expected 3 channels, got {in_c}")

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)

        dtype = input_info["dtype"]
        if dtype == np.uint8:
            input_tensor = resized.astype(np.uint8)[None, ...]
        elif dtype == np.float32:
            x = resized.astype(np.float32)
            x = (x - self._input_mean) / (self._input_std if self._input_std != 0 else 1.0)
            input_tensor = x[None, ...]
        else:
            raise ValueError(f"Unsupported input dtype: {dtype}")

        self._interpreter.set_tensor(input_index, input_tensor)
        self._interpreter.invoke()

        out_info = self._output_details[0]
        out = self._interpreter.get_tensor(int(out_info["index"]))
        scores = np.squeeze(out)

        if out_info["dtype"] == np.uint8:
            scale, zero = out_info.get("quantization", (0.0, 0))
            if scale:
                scores = _dequantize(scores, scale=float(scale), zero_point=int(zero))
            else:
                scores = scores.astype(np.float32)
        else:
            scores = scores.astype(np.float32)

        if scores.ndim != 1:
            scores = scores.reshape(-1)

        top_k = min(self._top_k, scores.shape[0])
        idxs = np.argsort(scores)[::-1][:top_k]

        results: list[Classification] = []
        for idx in idxs:
            score = float(scores[int(idx)])
            if score < self._score_threshold:
                continue
            label = self._labels[int(idx)] if int(idx) < len(self._labels) else f"id_{int(idx)}"
            results.append(Classification(index=int(idx), score=score, label=label))

        return results
