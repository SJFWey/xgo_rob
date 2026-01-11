from __future__ import annotations

from typing import Iterable, Tuple

from xgo_ai_portfolio.vision.tflite_types import Classification, Detection


def draw_label(frame_bgr, text: str, *, org: Tuple[int, int] = (10, 30)) -> None:
    import cv2  # type: ignore

    cv2.putText(
        frame_bgr,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def draw_fps(frame_bgr, fps: float) -> None:
    draw_label(frame_bgr, f"FPS: {fps:.1f}", org=(10, 30))


def draw_classifications(
    frame_bgr,
    results: Iterable[Classification],
    *,
    org: Tuple[int, int] = (10, 90),
    line_height: int = 24,
) -> None:
    import cv2  # type: ignore

    x0, y0 = org
    for i, r in enumerate(results):
        y = y0 + i * line_height
        text = f"{r.label}: {r.score:.2f}"
        cv2.putText(
            frame_bgr,
            text,
            (x0, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )


def draw_detections(frame_bgr, detections: Iterable[Detection]) -> None:
    import cv2  # type: ignore

    for d in detections:
        cv2.rectangle(frame_bgr, (d.xmin, d.ymin), (d.xmax, d.ymax), (0, 255, 0), 2)
        label = f"{d.label}: {d.score:.2f}"
        # Draw a filled background behind the label for readability
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        x0 = d.xmin
        y0 = max(0, d.ymin - th - baseline - 4)
        cv2.rectangle(frame_bgr, (x0, y0), (x0 + tw + 6, y0 + th + baseline + 6), (0, 0, 0), -1)
        cv2.putText(
            frame_bgr,
            label,
            (x0 + 3, y0 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
