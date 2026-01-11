from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from xgo_ai_portfolio.hardware.robot_xgo import MockXGORobot, RobotBase, RobotConfig, XGORobot
from xgo_ai_portfolio.llm.openai_client import (
    OpenAIClient,
    load_openai_config_from_env,
    play_audio_file,
)
from xgo_ai_portfolio.llm.prompts import voice_control_system_prompt
from xgo_ai_portfolio.llm.tool_schema import ToolCommand, command_to_json, parse_tool_command
from xgo_ai_portfolio.logging_utils import create_run_dir


def _write_jsonl(path: Path, obj: Any) -> None:
    """
    Appends one JSON object as a line to a JSONL file.

    Args:
        path (Path): Output `.jsonl` file path.
        obj (Any): JSON-serializable object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _make_robot(*, mock_robot: bool, port: str) -> RobotBase:
    """
    Creates a robot adapter.

    Args:
        mock_robot (bool): If True, use a desktop-safe mock.
        port (str): Serial port for the real robot.

    Returns:
        RobotBase: Robot adapter.
    """
    if mock_robot:
        return MockXGORobot()
    return XGORobot(RobotConfig(port=port))


def run_voice_assistant(
    *,
    text: Optional[str],
    duration_s: float,
    mock_robot: bool,
    port: str,
    once: bool,
    language: str,
    chat_model: Optional[str],
    stt_model: Optional[str],
    base_url: Optional[str],
    enable_tts: bool = True,
    tts_voice: str = "nova",
) -> int:
    """
    Runs Demo C: voice/text -> STT (optional) -> LLM(JSON) -> validate -> robot execute.

    This pipeline processes voice commands or text input, uses OpenAI to parse
    the command into a structured format, validates it, and executes it on the robot.

    Optionally, it can also speak back the response using TTS.

    Args:
        text (Optional[str]): If set, skip microphone and use this text.
        duration_s (float): Microphone record duration in seconds (ignored when text is set).
        mock_robot (bool): Whether to use a desktop-safe mock robot.
        port (str): Robot serial port (Pi), ignored in mock mode.
        once (bool): If True, run a single iteration.
        language (str): Prompt language ("zh" or "en").
        chat_model (Optional[str]): Override chat model.
        stt_model (Optional[str]): Override STT model.
        base_url (Optional[str]): Optional OpenAI base URL.
        enable_tts (bool): Whether to enable text-to-speech for responses.
        tts_voice (str): TTS voice to use.

    Returns:
        int: Process exit code (0 success).
    """

    run_ctx = create_run_dir()
    log_path = run_ctx.run_dir / "events.jsonl"

    robot = _make_robot(mock_robot=mock_robot, port=port)

    try:
        try:
            cfg = load_openai_config_from_env(
                chat_model=chat_model, stt_model=stt_model, base_url=base_url
            )
        except RuntimeError as exc:
            print(str(exc))
            _write_jsonl(log_path, {"kind": "config_error", "error": str(exc)})
            return 2

        try:
            client = OpenAIClient(cfg)
        except ImportError as exc:
            print(str(exc))
            _write_jsonl(log_path, {"kind": "import_error", "error": str(exc)})
            return 2

        system_prompt = voice_control_system_prompt(language=language)

        i = 0
        try:
            while True:
                i += 1

                if text is None:
                    from xgo_ai_portfolio.hardware.audio_sounddevice import record_wav

                    wav_path = run_ctx.run_dir / f"input_{i:03d}.wav"
                    print(f"Recording {duration_s:.1f}s... (output: {wav_path})")
                    record_wav(out_path=wav_path, duration_s=duration_s)
                    try:
                        user_text = client.transcribe_wav_file(wav_path)
                    except Exception as exc:
                        print(f"STT failed: {exc}")
                        _write_jsonl(log_path, {"kind": "stt_error", "error": str(exc)})
                        user_text = ""
                else:
                    user_text = text

                user_text = user_text.strip()
                print(f"Heard/Text: {user_text}")
                _write_jsonl(log_path, {"kind": "user_text", "text": user_text})

                if not user_text:
                    print("Empty input, skipping...")
                    if once or text is not None:
                        break
                    continue

                try:
                    raw = client.chat_json(system_prompt=system_prompt, user_text=user_text)
                    _write_jsonl(log_path, {"kind": "llm_json", "json": raw})
                except Exception as exc:
                    print(f"LLM failed, forcing stop: {exc}")
                    _write_jsonl(log_path, {"kind": "llm_error", "error": str(exc)})
                    raw = {"type": "stop"}

                try:
                    cmd: ToolCommand = parse_tool_command(raw)
                except Exception as exc:
                    print(f"Invalid tool command from LLM, forcing stop: {exc}")
                    cmd = parse_tool_command({"type": "stop"})

                print(f"Command: {command_to_json(cmd)}")
                _write_jsonl(
                    log_path,
                    {"kind": "command", "command": json.loads(command_to_json(cmd))},
                )

                robot.execute(cmd)
                _write_jsonl(
                    log_path,
                    {"kind": "executed", "command": json.loads(command_to_json(cmd))},
                )

                # TTS feedback
                if enable_tts:
                    tts_text = _generate_tts_response(cmd, language)
                    if tts_text:
                        tts_path = run_ctx.run_dir / f"tts_{i:03d}.mp3"
                        try:
                            client.text_to_speech(
                                text=tts_text, output_path=tts_path, voice=tts_voice
                            )
                            play_audio_file(tts_path)
                        except Exception as exc:
                            print(f"TTS failed: {exc}")

                if once or text is not None:
                    break

                try:
                    again = input(
                        "Press Enter to record again, or type 'q' to quit: "
                    ).strip().lower()
                except EOFError:
                    break
                if again in ("q", "quit", "exit"):
                    break
        except KeyboardInterrupt:
            print("\nInterrupted.")

        print(f"Run artifacts: {run_ctx.run_dir}")
        return 0
    finally:
        try:
            robot.close()
        except Exception:
            pass


def _generate_tts_response(cmd: ToolCommand, language: str) -> Optional[str]:
    """
    Generates a TTS response based on the executed command.

    Args:
        cmd (ToolCommand): The executed command.
        language (str): Language for the response.

    Returns:
        Optional[str]: Response text, or None if no response needed.
    """
    from xgo_ai_portfolio.llm.tool_schema import (
        ActionCommand,
        MoveCommand,
        PoseCommand,
        StopCommand,
        TurnCommand,
    )

    if language.lower().startswith("zh"):
        if isinstance(cmd, StopCommand):
            return "好的，停止"
        if isinstance(cmd, MoveCommand):
            dir_map = {"forward": "前进", "backward": "后退", "left": "左移", "right": "右移"}
            return f"好的，{dir_map.get(cmd.direction, cmd.direction)}"
        if isinstance(cmd, TurnCommand):
            dir_map = {"left": "左转", "right": "右转"}
            return f"好的，{dir_map.get(cmd.direction, cmd.direction)}"
        if isinstance(cmd, PoseCommand):
            pose_map = {
                "sit": "坐下",
                "stand": "站立",
                "wave": "挥手",
                "dance": "跳舞",
                "reset": "复位",
            }
            return f"好的，{pose_map.get(cmd.name, cmd.name)}"
        if isinstance(cmd, ActionCommand):
            return f"好的，执行动作 {cmd.id}"
    else:
        if isinstance(cmd, StopCommand):
            return "OK, stopping"
        if isinstance(cmd, MoveCommand):
            return f"OK, moving {cmd.direction}"
        if isinstance(cmd, TurnCommand):
            return f"OK, turning {cmd.direction}"
        if isinstance(cmd, PoseCommand):
            return f"OK, {cmd.name}"
        if isinstance(cmd, ActionCommand):
            return f"OK, executing action {cmd.id}"

    return None
