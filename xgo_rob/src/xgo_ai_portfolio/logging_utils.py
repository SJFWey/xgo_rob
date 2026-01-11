from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class RunContext:
    run_dir: Path


def create_run_dir(base_dir: str | Path = "runs") -> RunContext:
    """
    Creates a unique run directory under `base_dir`.

    Args:
        base_dir (str | Path): Base directory to create timestamped run folders in.

    Returns:
        RunContext: A context object containing the created run directory path.
    """
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = base / stamp
    i = 1
    while run_dir.exists():
        run_dir = base / f"{stamp}_{i:02d}"
        i += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return RunContext(run_dir=run_dir)
