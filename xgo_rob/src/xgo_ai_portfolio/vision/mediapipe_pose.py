from __future__ import annotations


class MediaPipePoseDetector:
    """Full body pose landmarks detector."""

    name = "pose"

    def __init__(
        self,
        *,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        try:
            import mediapipe as mp  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "mediapipe is required for Demo A. Install with: pip install -e .[demo-a]"
            ) from exc

        self._mp = mp
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._draw = mp.solutions.drawing_utils
        self._styles = mp.solutions.drawing_styles
        self._connections = mp.solutions.pose.POSE_CONNECTIONS

    def process(self, frame_rgb):
        return self._pose.process(frame_rgb)

    def draw(self, frame_bgr, results) -> None:
        if getattr(results, "pose_landmarks", None) is None:
            return
        self._draw.draw_landmarks(
            frame_bgr,
            results.pose_landmarks,
            self._connections,
            landmark_drawing_spec=self._styles.get_default_pose_landmarks_style(),
        )
