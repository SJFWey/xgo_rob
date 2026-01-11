from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from xgo_ai_portfolio.vision.tflite_classifier import (
    _load_labels,
    _load_labels_from_model_metadata,
    _require_cv2,
    _require_tflite_interpreter,
)
from xgo_ai_portfolio.vision.tflite_types import Detection


def _clip_int(v: float, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, int(round(v)))))


def _find_output_indices(outputs: list[dict[str, Any]]) -> tuple[int, int, int, int]:
    """
    Finds indices for common TFLite SSD-style detector outputs.

    Expected outputs:
    - boxes:   [1, N, 4]  (ymin, xmin, ymax, xmax) normalized
    - classes: [1, N]
    - scores:  [1, N]
    - num:     [1]

    Args:
        outputs (list[dict[str, Any]]): Interpreter output details.

    Returns:
        tuple[int, int, int, int]: Indices (box_i, cls_i, score_i, num_i).
    """
    box_i = num_i = -1
    vec2: list[int] = []

    for i, out in enumerate(outputs):
        shape = [int(x) for x in out.get("shape", [])]
        if len(shape) == 3 and shape[-1] == 4 and box_i == -1:
            box_i = i
            continue
        if len(shape) == 1 and shape[0] == 1 and num_i == -1:
            num_i = i
            continue
        if len(shape) == 2 and shape[0] == 1:
            vec2.append(i)

    if box_i == -1 or num_i == -1 or len(vec2) < 2:
        raise ValueError(
            "Unsupported detection model outputs. Expected SSD-style outputs "
            "(boxes/classes/scores/num)."
        )

    # Most common TFLite order (e.g. EfficientDet / SSD MobileNet):
    # boxes, classes, scores, num
    cls_i, score_i = vec2[0], vec2[1]
    return box_i, cls_i, score_i, num_i


def _maybe_swap_classes_scores(
    classes: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Heuristically fixes a common mistake where classes/scores tensors are swapped.

    Many SSD-style detectors expose both classes and scores as float tensors. If we
    guessed indices incorrectly, "scores" may look like class ids (> 1), while
    "classes" looks like probabilities (0..1).

    Args:
        classes (np.ndarray): Raw classes tensor (squeezed).
        scores (np.ndarray): Raw scores tensor (squeezed).

    Returns:
        tuple[np.ndarray, np.ndarray]: (classes, scores), swapped if needed.
    """
    try:
        classes_max = float(np.max(classes))
        scores_max = float(np.max(scores))
    except Exception:
        return classes, scores

    if scores_max > 1.5 and classes_max <= 1.5:
        return scores, classes

    return classes, scores


@dataclass
class TFLiteDetectorConfig:
    model_path: str | Path
    labels_path: Optional[str | Path] = None
    max_results: int = 3
    score_threshold: float = 0.3
    num_threads: int = 4
    input_mean: float = 127.5
    input_std: float = 127.5


class TFLiteObjectDetector:
    def __init__(self, config: TFLiteDetectorConfig):
        model_path = Path(config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                "Put a .tflite model under models/ and pass --model, e.g.:\n"
                "  xgo-ai tflite-demo --mode detect --model models/your_model.tflite"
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

        self._labels = _load_labels(config.labels_path)
        if not self._labels and config.labels_path is None:
            self._labels = _load_labels_from_model_metadata(model_path)
        self._max_results = int(config.max_results)
        self._score_threshold = float(config.score_threshold)
        self._input_mean = float(config.input_mean)
        self._input_std = float(config.input_std)

        self._box_i, self._cls_i, self._score_i, self._num_i = _find_output_indices(
            self._output_details
        )

    def detect(self, frame_bgr) -> list[Detection]:
        cv2 = _require_cv2()

        input_info = self._input_details[0]
        input_index = int(input_info["index"])
        _, in_h, in_w, in_c = [int(x) for x in input_info["shape"]]
        if in_c != 3:
            raise ValueError(f"Expected 3 channels, got {in_c}")

        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])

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

        boxes = np.squeeze(
            self._interpreter.get_tensor(int(self._output_details[self._box_i]["index"]))
        )
        classes = np.squeeze(
            self._interpreter.get_tensor(int(self._output_details[self._cls_i]["index"]))
        )
        scores = np.squeeze(
            self._interpreter.get_tensor(int(self._output_details[self._score_i]["index"]))
        )
        classes, scores = _maybe_swap_classes_scores(classes, scores)
        num = self._interpreter.get_tensor(int(self._output_details[self._num_i]["index"]))
        n = int(np.squeeze(num).item())

        detections: list[Detection] = []
        for i in range(min(n, int(boxes.shape[0]))):
            score = float(scores[i])
            if score < self._score_threshold:
                continue

            # Common SSD format: [ymin, xmin, ymax, xmax] normalized
            ymin, xmin, ymax, xmax = [float(x) for x in boxes[i]]
            x0 = _clip_int(xmin * w, 0, w - 1)
            y0 = _clip_int(ymin * h, 0, h - 1)
            x1 = _clip_int(xmax * w, 0, w - 1)
            y1 = _clip_int(ymax * h, 0, h - 1)

            class_id = int(classes[i])
            label = (
                self._labels[class_id] if 0 <= class_id < len(self._labels) else f"id_{class_id}"
            )
            detections.append(
                Detection(
                    xmin=min(x0, x1),
                    ymin=min(y0, y1),
                    xmax=max(x0, x1),
                    ymax=max(y0, y1),
                    score=score,
                    label=label,
                    class_id=class_id,
                )
            )

        detections.sort(key=lambda d: d.score, reverse=True)
        return detections[: self._max_results]
