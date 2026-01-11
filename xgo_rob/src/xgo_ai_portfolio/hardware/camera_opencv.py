from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class Frame:
    bgr: "object"  # numpy.ndarray


class OpenCVCamera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        try:
            import cv2  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "OpenCV is required for Demo A. Install with: pip install -e .[demo-a]"
            ) from exc

        self._cv2 = cv2
        self._index = index
        self._width = width
        self._height = height
        self._cap = None

    def __enter__(self) -> "OpenCVCamera":
        cap = self._cv2.VideoCapture(self._index)
        cap.set(self._cv2.CAP_PROP_FRAME_WIDTH, float(self._width))
        cap.set(self._cv2.CAP_PROP_FRAME_HEIGHT, float(self._height))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera index {self._index}")
        self._cap = cap
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap = None

    def frames(self) -> Iterator[Frame]:
        if self._cap is None:
            raise RuntimeError("Camera not started; use as a context manager")
        while True:
            ok, frame = self._cap.read()
            if not ok:
                break
            yield Frame(bgr=frame)
