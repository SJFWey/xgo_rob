from __future__ import annotations


class MediaPipeFaceDetector:
    """Face detector using MediaPipe Face Detection (bbox + keypoints)."""

    name = "face"

    def __init__(
        self,
        *,
        model_selection: int = 0,
        min_detection_confidence: float = 0.5,
    ):
        try:
            import mediapipe as mp  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "mediapipe is required for Demo A. Install with: pip install -e .[demo-a]"
            ) from exc

        self._mp = mp
        self._face_detection = mp.solutions.face_detection.FaceDetection(
            model_selection=model_selection,
            min_detection_confidence=min_detection_confidence,
        )
        self._draw = mp.solutions.drawing_utils

    def process(self, frame_rgb):
        """Runs face detection on an RGB frame."""
        return self._face_detection.process(frame_rgb)

    def draw(self, frame_bgr, results) -> None:
        """Draws detections on a BGR frame (in-place)."""
        detections = getattr(results, "detections", None)
        if not detections:
            return
        for detection in detections:
            self._draw.draw_detection(frame_bgr, detection)
