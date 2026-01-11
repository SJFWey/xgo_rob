from __future__ import annotations

import argparse


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="xgo-ai")
    sub = parser.add_subparsers(dest="command", required=True)

    cv_preview = sub.add_parser("cv-preview", help="Demo A: MediaPipe preview")
    cv_preview.add_argument(
        "--detector",
        choices=["face", "hands", "pose"],
        default="hands",
        help="Which MediaPipe detector to run.",
    )
    cv_preview.add_argument("--camera-index", type=int, default=0)
    cv_preview.add_argument("--width", type=int, default=640)
    cv_preview.add_argument("--height", type=int, default=480)
    cv_preview.add_argument("--flip", action="store_true", help="Flip horizontally (selfie).")
    cv_preview.add_argument("--window-title", type=str, default="xgo-ai | Demo A")
    cv_preview.add_argument("--display", choices=["window", "lcd"], default="window")
    cv_preview.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="If >0, exit after N frames (useful for smoke tests/headless runs).",
    )
    cv_preview.add_argument(
        "--robot-follow",
        action="store_true",
        help="Enable robot following (face tracking, gesture control, pose following).",
    )
    cv_preview_robot = cv_preview.add_mutually_exclusive_group()
    cv_preview_robot.add_argument(
        "--mock-robot",
        action="store_true",
        help="Use a desktop-safe mock robot (default).",
    )
    cv_preview_robot.add_argument(
        "--real-robot",
        action="store_true",
        help="Use real robot hardware.",
    )
    cv_preview.add_argument(
        "--robot-port",
        type=str,
        default="/dev/ttyAMA0",
        help="Robot serial port (for real robot).",
    )

    tflite_demo = sub.add_parser("tflite-demo", help="Demo B: TFLite classify/detect")
    tflite_demo.add_argument("--mode", choices=["classify", "detect"], default="classify")
    tflite_demo.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Path to a .tflite model. If omitted, uses "
            "models/efficientnet_lite0.tflite (classify) or "
            "models/efficientdet_lite0.tflite (detect)."
        ),
    )
    tflite_demo.add_argument("--labels", type=str, default=None, help="Optional labels file")
    tflite_demo.add_argument("--camera-index", type=int, default=0)
    tflite_demo.add_argument("--width", type=int, default=640)
    tflite_demo.add_argument("--height", type=int, default=480)
    tflite_demo.add_argument("--flip", action="store_true", help="Flip horizontally (selfie).")
    tflite_demo.add_argument("--window-title", type=str, default="xgo-ai | Demo B")
    tflite_demo.add_argument("--display", choices=["window", "lcd"], default="window")
    tflite_demo.add_argument("--num-threads", type=int, default=4)
    tflite_demo.add_argument("--score-threshold", type=float, default=0.3)
    tflite_demo.add_argument("--top-k", type=int, default=3, help="Classification only")
    tflite_demo.add_argument("--max-results", type=int, default=3, help="Detection only")
    tflite_demo.add_argument(
        "--input-mean",
        type=float,
        default=127.5,
        help="Float models: (x - mean) / std. Common values: 127.5",
    )
    tflite_demo.add_argument(
        "--input-std",
        type=float,
        default=127.5,
        help="Float models: (x - mean) / std. Common values: 127.5",
    )
    tflite_demo.add_argument("--save", action="store_true", help="Write runs/<ts>/results.jsonl")
    tflite_demo.add_argument("--save-frames", action="store_true", help="Also save JPEG frames")
    tflite_demo.add_argument("--save-every", type=int, default=10, help="Save every N frames")
    tflite_demo.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="If >0, exit after N frames (useful for smoke tests/headless runs).",
    )
    tflite_demo_button = tflite_demo.add_mutually_exclusive_group()
    tflite_demo_button.add_argument(
        "--mock-button",
        action="store_true",
        help="Use mock button (default, for desktop).",
    )
    tflite_demo_button.add_argument(
        "--real-button",
        action="store_true",
        help="Use real hardware button (Raspberry Pi).",
    )

    voice = sub.add_parser("voice", help="Demo C: OpenAI voice/text command control")
    voice.add_argument(
        "--text",
        type=str,
        default=None,
        help="Skip microphone and use this text as input (useful for desktop testing).",
    )
    voice.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Microphone record duration in seconds (ignored when --text is set).",
    )
    voice.add_argument(
        "--once",
        action="store_true",
        help="Run only one iteration (otherwise prompts to continue).",
    )
    robot_mode = voice.add_mutually_exclusive_group()
    robot_mode.add_argument(
        "--mock-robot",
        action="store_true",
        help="Use a desktop-safe mock robot.",
    )
    robot_mode.add_argument(
        "--real-robot",
        action="store_true",
        help="Attempt to use a real robot adapter (requires robot SDK; not wired yet).",
    )
    voice.add_argument(
        "--port",
        type=str,
        default="/dev/ttyAMA0",
        help="Robot serial port on Raspberry Pi (ignored when --mock-robot).",
    )
    voice.add_argument(
        "--language",
        type=str,
        default="zh",
        help="Prompt language: zh or en.",
    )
    voice.add_argument("--chat-model", type=str, default=None)
    voice.add_argument("--stt-model", type=str, default=None)
    voice.add_argument("--base-url", type=str, default=None)
    voice.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable text-to-speech for responses.",
    )
    voice.add_argument(
        "--tts-voice",
        type=str,
        default="nova",
        help="TTS voice (alloy, echo, fable, onyx, nova, shimmer).",
    )

    vqa = sub.add_parser("vqa", help="Demo C2: OpenAI VQA (image + question)")
    vqa.add_argument("--question", type=str, required=True, help="Question about the image.")
    vqa.add_argument(
        "--image",
        type=str,
        default=None,
        help="Optional local image path (skip camera capture when set).",
    )
    vqa.add_argument("--camera-index", type=int, default=0)
    vqa.add_argument("--width", type=int, default=640)
    vqa.add_argument("--height", type=int, default=480)
    vqa.add_argument("--flip", action="store_true", help="Flip horizontally (selfie).")
    vqa.add_argument("--chat-model", type=str, default=None)
    vqa.add_argument("--base-url", type=str, default=None)
    vqa.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable text-to-speech for the answer.",
    )
    vqa.add_argument(
        "--tts-voice",
        type=str,
        default="nova",
        help="TTS voice (alloy, echo, fable, onyx, nova, shimmer).",
    )
    vqa.add_argument(
        "--no-display",
        action="store_true",
        help="Disable displaying the captured image.",
    )

    doctor = sub.add_parser("doctor", help="Environment checks (deps, env vars)")
    doctor.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero if any check fails (useful for CI).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "cv-preview":
        from xgo_ai_portfolio.pipelines.cv_preview import run_cv_preview

        return run_cv_preview(
            detector=args.detector,
            camera_index=args.camera_index,
            width=args.width,
            height=args.height,
            flip=args.flip,
            window_title=args.window_title,
            display=args.display,
            max_frames=args.max_frames,
            robot_follow=args.robot_follow,
            mock_robot=(not args.real_robot),
            robot_port=args.robot_port,
        )

    if args.command == "tflite-demo":
        from xgo_ai_portfolio.pipelines.tflite_demo import run_tflite_demo

        model = args.model
        if model is None:
            model = (
                "models/efficientnet_lite0.tflite"
                if args.mode == "classify"
                else "models/efficientdet_lite0.tflite"
            )

        return run_tflite_demo(
            mode=args.mode,
            model=model,
            labels=args.labels,
            camera_index=args.camera_index,
            width=args.width,
            height=args.height,
            flip=args.flip,
            window_title=args.window_title,
            display=args.display,
            num_threads=args.num_threads,
            score_threshold=args.score_threshold,
            top_k=args.top_k,
            max_results=args.max_results,
            input_mean=args.input_mean,
            input_std=args.input_std,
            save=args.save,
            save_frames=args.save_frames,
            save_every=args.save_every,
            max_frames=args.max_frames,
            mock_button=(not args.real_button),
        )

    if args.command == "voice":
        from xgo_ai_portfolio.pipelines.voice_assistant import run_voice_assistant

        return run_voice_assistant(
            text=args.text,
            duration_s=args.duration,
            mock_robot=(not args.real_robot),
            port=args.port,
            once=args.once,
            language=args.language,
            chat_model=args.chat_model,
            stt_model=args.stt_model,
            base_url=args.base_url,
            enable_tts=(not args.no_tts),
            tts_voice=args.tts_voice,
        )

    if args.command == "vqa":
        from xgo_ai_portfolio.pipelines.vqa_assistant import run_vqa_assistant

        return run_vqa_assistant(
            question=args.question,
            image=args.image,
            camera_index=args.camera_index,
            width=args.width,
            height=args.height,
            flip=args.flip,
            chat_model=args.chat_model,
            base_url=args.base_url,
            enable_tts=(not args.no_tts),
            tts_voice=args.tts_voice,
            display_result=(not args.no_display),
        )

    if args.command == "doctor":
        from xgo_ai_portfolio.pipelines.doctor import run_doctor

        return run_doctor(strict=args.strict)

    parser.error(f"Unknown command: {args.command}")
    return 2
