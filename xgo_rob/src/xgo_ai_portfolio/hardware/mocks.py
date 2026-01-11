from __future__ import annotations


class WindowDisplay:
    def __init__(self, title: str = "xgo-ai"):
        try:
            import cv2  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "OpenCV is required for Demo A. Install with: pip install -e .[demo-a]"
            ) from exc

        self._cv2 = cv2
        self._title = title

    def show(self, frame_bgr) -> int:
        self._cv2.imshow(self._title, frame_bgr)
        return int(self._cv2.waitKey(1) & 0xFF)

    def close(self) -> None:
        self._cv2.destroyWindow(self._title)
