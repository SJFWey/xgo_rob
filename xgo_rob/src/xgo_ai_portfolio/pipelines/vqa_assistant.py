from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from xgo_ai_portfolio.llm.openai_client import (
    OpenAIClient,
    load_openai_config_from_env,
    play_audio_file,
)
from xgo_ai_portfolio.logging_utils import create_run_dir


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "OpenCV is required to capture an image from the camera. "
            "Install with: pip install -e .[demo-a]"
        ) from exc
    return cv2


def run_vqa_assistant(
    *,
    question: str,
    image: Optional[str],
    camera_index: int,
    width: int,
    height: int,
    flip: bool,
    chat_model: Optional[str],
    base_url: Optional[str],
    enable_tts: bool = True,
    tts_voice: str = "nova",
    display_result: bool = True,
) -> int:
    """
    Runs a simple VQA pipeline: capture/load image -> OpenAI vision -> print answer.

    This pipeline captures an image from the camera (or loads from file),
    sends it to OpenAI's vision model along with a question, and prints
    the answer. Optionally, it can also speak the answer using TTS.

    Args:
        question (str): The question to ask about the image.
        image (Optional[str]): Optional image path (skip camera capture when set).
        camera_index (int): OpenCV camera index (used when image is None).
        width (int): Capture width (used when image is None).
        height (int): Capture height (used when image is None).
        flip (bool): Flip the captured frame horizontally (selfie mode).
        chat_model (Optional[str]): Override chat model.
        base_url (Optional[str]): Optional OpenAI base URL.
        enable_tts (bool): Whether to speak the answer using TTS.
        tts_voice (str): TTS voice to use.
        display_result (bool): Whether to display the captured image (window mode).

    Returns:
        int: Process exit code (0 success).
    """
    run_ctx = create_run_dir()
    events_path = run_ctx.run_dir / "events.jsonl"

    cv2 = None
    frame_bgr = None

    if image is not None:
        image_path = Path(image)
        if not image_path.exists():
            print(f"Image not found: {image_path}")
            return 2
    else:
        cv2 = _require_cv2()
        from xgo_ai_portfolio.hardware.camera_opencv import OpenCVCamera

        print("Capturing image from camera...")
        with OpenCVCamera(index=camera_index, width=width, height=height) as cam:
            for frame in cam.frames():
                frame_bgr = frame.bgr
                break
        if frame_bgr is None:
            print("Failed to read a frame from the camera.")
            return 2

        if flip:
            frame_bgr = cv2.flip(frame_bgr, 1)

        image_path = run_ctx.run_dir / "capture.jpg"
        cv2.imwrite(str(image_path), frame_bgr)
        print(f"Image saved to: {image_path}")

        # Optionally display the captured image
        if display_result and cv2 is not None:
            cv2.imshow("VQA - Captured Image", frame_bgr)
            cv2.waitKey(1000)  # Show for 1 second

    try:
        cfg = load_openai_config_from_env(chat_model=chat_model, base_url=base_url)
    except RuntimeError as exc:
        print(str(exc))
        return 2

    try:
        client = OpenAIClient(cfg)
    except ImportError as exc:
        print(str(exc))
        return 2

    print(f"Question: {question}")
    print("Sending to OpenAI vision model...")

    try:
        answer = client.chat_vision_text(question=question, image_path=image_path)
    except Exception as exc:
        print(f"VQA failed: {exc}")
        return 2

    print(f"\nAnswer: {answer}")

    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {"kind": "vqa", "question": question, "image": str(image_path), "answer": answer},
                ensure_ascii=False,
            )
            + "\n"
        )

    # TTS: speak the answer
    if enable_tts:
        tts_path = run_ctx.run_dir / "answer.mp3"
        print("\nGenerating speech...")
        try:
            client.text_to_speech(text=answer, output_path=tts_path, voice=tts_voice)
            print("Playing answer...")
            play_audio_file(tts_path)
        except Exception as exc:
            print(f"TTS failed: {exc}")

    # Close display window if opened
    if display_result and cv2 is not None:
        cv2.destroyAllWindows()

    print(f"\nRun artifacts: {run_ctx.run_dir}")
    return 0
