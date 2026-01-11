from __future__ import annotations


class MediaPipeHandsDetector:
    """Hands landmarks detector."""

    name = "hands"

    def __init__(
        self,
        *,
        max_num_hands: int = 2,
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
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._draw = mp.solutions.drawing_utils
        self._styles = mp.solutions.drawing_styles
        self._connections = mp.solutions.hands.HAND_CONNECTIONS

    def process(self, frame_rgb):
        return self._hands.process(frame_rgb)

    def draw(self, frame_bgr, results) -> None:
        if not getattr(results, "multi_hand_landmarks", None):
            return
        for hand_landmarks in results.multi_hand_landmarks:
            self._draw.draw_landmarks(
                frame_bgr,
                hand_landmarks,
                self._connections,
                self._styles.get_default_hand_landmarks_style(),
                self._styles.get_default_hand_connections_style(),
            )
