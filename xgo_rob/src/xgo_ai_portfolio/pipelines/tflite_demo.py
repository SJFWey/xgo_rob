from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal, Optional


TFLiteMode = Literal["classify", "detect"]
DisplayName = Literal["window", "lcd"]


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "OpenCV is required for Demo B. Install with: pip install -e .[demo-b]"
        ) from exc
    return cv2


def run_tflite_demo(
    *,
    mode: TFLiteMode,
    model: str,
    labels: Optional[str],
    camera_index: int,
    width: int,
    height: int,
    flip: bool,
    window_title: str,
    display: DisplayName = "window",
    num_threads: int,
    score_threshold: float,
    top_k: int,
    max_results: int,
    input_mean: float,
    input_std: float,
    save: bool,
    save_frames: bool,
    save_every: int,
    max_frames: int = 0,
    mock_button: bool = True,
) -> int:
    """
    Runs Demo B: camera -> TFLite -> overlay -> display (+ optional saving).

    Args:
        mode (TFLiteMode): "classify" or "detect".
        model (str): Path to a `.tflite` model.
        labels (Optional[str]): Optional labels file path.
        camera_index (int): OpenCV camera index.
        width (int): Capture width.
        height (int): Capture height.
        flip (bool): Whether to flip the frame horizontally (selfie mode).
        window_title (str): OpenCV window title (window mode only).
        display (DisplayName): Output target: "window" or "lcd".
        num_threads (int): Interpreter threads.
        score_threshold (float): Score threshold.
        top_k (int): Classification top-k.
        max_results (int): Detection max results.
        input_mean (float): Float models input normalization mean.
        input_std (float): Float models input normalization std.
        save (bool): Write results JSONL under `runs/<ts>/`.
        save_frames (bool): Save JPEG frames under `runs/<ts>/`.
        save_every (int): Save every N frames when `save_frames` is enabled.
        max_frames (int): If > 0, exits after N frames (useful for smoke tests).
        mock_button (bool): Use mock button instead of real hardware.

    Returns:
        int: Process exit code (0 success).
    """
    cv2 = _require_cv2()

    # Setup button for exit
    from xgo_ai_portfolio.hardware.button import MockButton, XGOButton

    button = None
    if not mock_button:
        try:
            button = XGOButton()
        except ImportError:
            button = MockButton()
    else:
        button = MockButton()

    from xgo_ai_portfolio.hardware.camera_opencv import OpenCVCamera
    from xgo_ai_portfolio.logging_utils import create_run_dir
    from xgo_ai_portfolio.vision.overlay import (
        draw_classifications,
        draw_detections,
        draw_fps,
        draw_label,
    )

    run_dir: Optional[Path] = None
    results_fp = None
    if save:
        run_dir = create_run_dir().run_dir
        results_fp = (run_dir / "results.jsonl").open("w", encoding="utf-8")

    if mode == "classify":
        from xgo_ai_portfolio.vision.tflite_classifier import (
            TFLiteClassifierConfig,
            TFLiteImageClassifier,
        )

        engine = TFLiteImageClassifier(
            TFLiteClassifierConfig(
                model_path=model,
                labels_path=labels,
                top_k=top_k,
                score_threshold=score_threshold,
                num_threads=num_threads,
                input_mean=input_mean,
                input_std=input_std,
            )
        )
    elif mode == "detect":
        from xgo_ai_portfolio.vision.tflite_detector import (
            TFLiteDetectorConfig,
            TFLiteObjectDetector,
        )

        engine = TFLiteObjectDetector(
            TFLiteDetectorConfig(
                model_path=model,
                labels_path=labels,
                max_results=max_results,
                score_threshold=score_threshold,
                num_threads=num_threads,
                input_mean=input_mean,
                input_std=input_std,
            )
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if display == "window":
        from xgo_ai_portfolio.hardware.mocks import WindowDisplay

        display_device = WindowDisplay(title=window_title)
    elif display == "lcd":
        from xgo_ai_portfolio.hardware.lcd_xgo import XGOLcdDisplay

        display_device = XGOLcdDisplay()
    else:
        raise ValueError(f"Unknown display: {display}")

    last_t = time.perf_counter()
    fps = 0.0
    frame_i = 0

    try:
        with OpenCVCamera(index=camera_index, width=width, height=height) as cam:
            for frame in cam.frames():
                frame_i += 1
                frame_bgr = frame.bgr
                if flip:
                    frame_bgr = cv2.flip(frame_bgr, 1)

                if mode == "classify":
                    results = engine.classify(frame_bgr)
                    draw_classifications(frame_bgr, results)
                    payload = [r.to_dict() for r in results]
                else:
                    detections = engine.detect(frame_bgr)
                    draw_detections(frame_bgr, detections)
                    payload = [d.to_dict() for d in detections]

                now = time.perf_counter()
                dt = now - last_t
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                last_t = now

                draw_fps(frame_bgr, fps)
                draw_label(frame_bgr, f"Demo B | mode={mode}", org=(10, 60))

                if results_fp is not None:
                    results_fp.write(
                        json.dumps(
                            {
                                "frame": frame_i,
                                "time": time.time(),
                                "mode": mode,
                                "results": payload,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    results_fp.flush()

                if (
                    save_frames
                    and run_dir is not None
                    and save_every > 0
                    and frame_i % save_every == 0
                ):
                    out_path = run_dir / f"frame_{frame_i:06d}.jpg"
                    cv2.imwrite(str(out_path), frame_bgr)

                key = display_device.show(frame_bgr)
                if display == "window" and key in (27, ord("q")):
                    return 0
                if button is not None and button.press_b():
                    return 0
                if max_frames > 0 and frame_i >= max_frames:
                    return 0
    except FileNotFoundError as exc:
        print(str(exc))
        return 2
    finally:
        display_device.close()
        if results_fp is not None:
            results_fp.close()

    return 0
