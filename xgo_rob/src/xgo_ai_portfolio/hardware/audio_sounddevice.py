from __future__ import annotations

from pathlib import Path


def record_wav(
    *,
    out_path: str | Path,
    duration_s: float,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    """Record microphone audio to a WAV file.

    Requires: sounddevice (and a working PortAudio backend).
    """

    try:
        import sounddevice as sd  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Microphone recording requires sounddevice. Install with: pip install -e .[demo-c-audio]"
        ) from exc

    import wave

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    frames = int(max(0.1, duration_s) * sample_rate)
    audio = sd.rec(frames, samplerate=sample_rate, channels=channels, dtype="int16")
    sd.wait()

    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # int16
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())

    return out
