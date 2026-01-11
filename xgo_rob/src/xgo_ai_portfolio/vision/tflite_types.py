from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class Classification:
    index: int
    score: float
    label: str

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "score": float(self.score), "label": self.label}


@dataclass(frozen=True)
class Detection:
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    score: float
    label: str
    class_id: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "xmin": int(self.xmin),
            "ymin": int(self.ymin),
            "xmax": int(self.xmax),
            "ymax": int(self.ymax),
            "score": float(self.score),
            "label": self.label,
            "class_id": None if self.class_id is None else int(self.class_id),
        }
