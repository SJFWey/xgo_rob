from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def _try_import(module_name: str) -> Optional[str]:
    """
    Tries to import a module.

    Args:
        module_name (str): Module name to import.

    Returns:
        Optional[str]: None if import succeeds, otherwise the error string.
    """
    try:
        __import__(module_name)
        return None
    except Exception as exc:
        return str(exc)


def run_doctor(*, strict: bool = False) -> int:
    """
    Runs environment diagnostics for xgo-ai-portfolio.

    This command is safe to run on desktop or Raspberry Pi. It does not access
    hardware devices; it only checks Python/runtime prerequisites.

    Args:
        strict (bool): If True, returns non-zero when any check fails.

    Returns:
        int: Exit code (0 success).
    """
    results: list[CheckResult] = []

    results.append(
        CheckResult(
            name="python",
            ok=sys.version_info >= (3, 9),
            detail=f"{sys.version.split()[0]}",
        )
    )

    err = _try_import("numpy")
    results.append(
        CheckResult(
            name="numpy",
            ok=(err is None),
            detail="ok" if err is None else f"missing ({err})",
        )
    )

    err = _try_import("cv2")
    results.append(
        CheckResult(
            name="opencv-python (cv2)",
            ok=(err is None),
            detail="ok" if err is None else f"missing ({err})",
        )
    )

    err = _try_import("mediapipe")
    results.append(
        CheckResult(
            name="mediapipe",
            ok=(err is None),
            detail="ok" if err is None else f"missing ({err})",
        )
    )

    # TFLite interpreter availability (either tflite-runtime or tensorflow).
    tflite_err = _try_import("tflite_runtime.interpreter")
    tf_err = _try_import("tensorflow")
    if tflite_err is None:
        results.append(CheckResult(name="tflite interpreter", ok=True, detail="tflite-runtime"))
    elif tf_err is None:
        results.append(CheckResult(name="tflite interpreter", ok=True, detail="tensorflow"))
    else:
        results.append(
            CheckResult(
                name="tflite interpreter",
                ok=False,
                detail=f"missing (tflite_runtime: {tflite_err}; tensorflow: {tf_err})",
            )
        )

    err = _try_import("openai")
    results.append(
        CheckResult(
            name="openai",
            ok=(err is None),
            detail="ok" if err is None else f"missing ({err})",
        )
    )

    err = _try_import("sounddevice")
    results.append(
        CheckResult(
            name="sounddevice (microphone)",
            ok=(err is None),
            detail="ok" if err is None else f"missing ({err})",
        )
    )

    err = _try_import("PIL")
    results.append(
        CheckResult(
            name="pillow (PIL, LCD/image)",
            ok=(err is None),
            detail="ok" if err is None else f"missing ({err})",
        )
    )

    api_key_set = bool(os.getenv("OPENAI_API_KEY", "").strip())
    results.append(
        CheckResult(
            name="OPENAI_API_KEY",
            ok=api_key_set,
            detail="set" if api_key_set else "not set",
        )
    )

    err = _try_import("xgolib")
    results.append(
        CheckResult(
            name="xgolib (real robot)",
            ok=(err is None),
            detail="ok" if err is None else f"missing ({err})",
        )
    )

    width = max(len(r.name) for r in results)
    for r in results:
        status = "OK" if r.ok else "FAIL"
        print(f"{r.name.ljust(width)} : {status} - {r.detail}")

    failed = [r for r in results if not r.ok]
    if strict and failed:
        return 2
    return 0

