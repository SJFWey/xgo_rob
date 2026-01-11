from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class OpenAIConfig:
    api_key: str
    base_url: Optional[str] = None
    chat_model: str = "gpt-4o-mini"
    stt_model: str = "gpt-4o-mini-transcribe"


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(override=False)
    except Exception:
        return


def load_openai_config_from_env(
    *,
    chat_model: Optional[str] = None,
    stt_model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> OpenAIConfig:
    _load_dotenv_if_available()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Set it in environment variables (or a local .env)."
        )

    env_base_url = os.getenv("OPENAI_BASE_URL")
    env_chat = os.getenv("OPENAI_MODEL")
    env_stt = os.getenv("OPENAI_STT_MODEL")

    return OpenAIConfig(
        api_key=api_key,
        base_url=(base_url or (env_base_url.strip() if env_base_url else None)),
        chat_model=(chat_model or (env_chat.strip() if env_chat else OpenAIConfig.chat_model)),
        stt_model=(stt_model or (env_stt.strip() if env_stt else OpenAIConfig.stt_model)),
    )


class OpenAIClient:
    def __init__(self, config: OpenAIConfig):
        self._config = config
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "OpenAI SDK is required for Demo C. Install with: pip install -e .[demo-c]"
            ) from exc

        kwargs: Dict[str, Any] = {"api_key": config.api_key}
        if config.base_url:
            kwargs["base_url"] = config.base_url
        self._client = OpenAI(**kwargs)

    @property
    def config(self) -> OpenAIConfig:
        return self._config

    def transcribe_wav_file(self, path: str | Path, *, stt_model: Optional[str] = None) -> str:
        model = stt_model or self._config.stt_model
        p = Path(path)
        with p.open("rb") as f:
            resp = self._client.audio.transcriptions.create(model=model, file=f)
        text = getattr(resp, "text", None)
        if not isinstance(text, str):
            raise RuntimeError("Unexpected transcription response")
        return text

    def chat_json(
        self,
        *,
        system_prompt: str,
        user_text: str,
        chat_model: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        model = chat_model or self._config.chat_model
        resp = self._client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content
        if not content or not isinstance(content, str):
            raise RuntimeError("Empty LLM response")
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"LLM did not return valid JSON: {content[:200]}") from exc

    def chat_vision_text(
        self,
        *,
        question: str,
        image_path: str | Path,
        chat_model: Optional[str] = None,
        max_tokens: int = 300,
    ) -> str:
        """
        Runs a simple VQA request: image + question -> assistant text answer.

        Args:
            question (str): User question about the image.
            image_path (str | Path): Path to a local image file (jpg/png).
            chat_model (Optional[str]): Override chat model.
            max_tokens (int): Max output tokens.

        Returns:
            str: Assistant answer text.
        """
        model = chat_model or self._config.chat_model
        p = Path(image_path)
        data = base64.b64encode(p.read_bytes()).decode("utf-8")

        suffix = p.suffix.lower()
        if suffix in (".jpg", ".jpeg"):
            mime = "image/jpeg"
        elif suffix == ".png":
            mime = "image/png"
        else:
            mime = "application/octet-stream"

        resp = self._client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{data}"},
                        },
                    ],
                }
            ],
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content
        if not content or not isinstance(content, str):
            raise RuntimeError("Empty VQA response")
        return content.strip()

    def chat_text(
        self,
        *,
        system_prompt: str,
        user_text: str,
        chat_model: Optional[str] = None,
        temperature: float = 0.7,
    ) -> str:
        """
        Simple text chat: system_prompt + user_text -> assistant text.

        Args:
            system_prompt (str): System prompt.
            user_text (str): User message.
            chat_model (Optional[str]): Override chat model.
            temperature (float): Sampling temperature.

        Returns:
            str: Assistant response text.
        """
        model = chat_model or self._config.chat_model
        resp = self._client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            temperature=temperature,
        )
        content = resp.choices[0].message.content
        if not content or not isinstance(content, str):
            raise RuntimeError("Empty chat response")
        return content.strip()

    def text_to_speech(
        self,
        *,
        text: str,
        output_path: str | Path,
        voice: str = "nova",
        model: str = "tts-1",
    ) -> Path:
        """
        Converts text to speech using OpenAI TTS.

        Args:
            text (str): Text to convert to speech.
            output_path (str | Path): Path to save the audio file (mp3).
            voice (str): Voice to use (alloy, echo, fable, onyx, nova, shimmer).
            model (str): TTS model (tts-1 or tts-1-hd).

        Returns:
            Path: Path to the saved audio file.
        """
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)

        response = self._client.audio.speech.create(
            model=model,
            voice=voice,
            input=text,
        )
        response.stream_to_file(str(p))
        return p


def play_audio_file(path: str | Path) -> None:
    """
    Plays an audio file using available system tools.

    Tries mplayer (common on Pi), then mpv, then falls back to no-op.

    Args:
        path (str | Path): Path to the audio file.
    """
    import subprocess
    import shutil

    p = Path(path)
    if not p.exists():
        print(f"Audio file not found: {p}")
        return

    # Try mplayer (common on Raspberry Pi)
    if shutil.which("mplayer"):
        subprocess.run(["mplayer", str(p)], capture_output=True)
        return

    # Try mpv
    if shutil.which("mpv"):
        subprocess.run(["mpv", str(p)], capture_output=True)
        return

    # Try aplay for wav files
    if p.suffix.lower() == ".wav" and shutil.which("aplay"):
        subprocess.run(["aplay", str(p)], capture_output=True)
        return

    print(f"No audio player found. Cannot play: {p}")
