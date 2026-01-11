from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, Literal, Union


MoveDirection = Literal["forward", "backward", "left", "right"]
TurnDirection = Literal["left", "right"]
PoseName = Literal["sit", "stand", "wave", "dance", "reset"]


@dataclass(frozen=True)
class StopCommand:
    type: Literal["stop"] = "stop"


@dataclass(frozen=True)
class MoveCommand:
    type: Literal["move"]
    direction: MoveDirection
    speed: float
    duration_s: float


@dataclass(frozen=True)
class TurnCommand:
    type: Literal["turn"]
    direction: TurnDirection
    speed: float
    duration_s: float


@dataclass(frozen=True)
class PoseCommand:
    type: Literal["pose"]
    name: PoseName


@dataclass(frozen=True)
class ActionCommand:
    type: Literal["action"]
    id: int


ToolCommand = Union[StopCommand, MoveCommand, TurnCommand, PoseCommand, ActionCommand]


def command_to_json(command: ToolCommand) -> str:
    return json.dumps(asdict(command), ensure_ascii=False)


def _require_dict(obj: Any) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError("Tool command must be a JSON object")
    return obj


def _only_fields(obj: Dict[str, Any], allowed: set[str]) -> None:
    extra = set(obj.keys()) - allowed
    if extra:
        raise ValueError(f"Unexpected fields: {sorted(extra)}")


def _require_str(obj: Dict[str, Any], key: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str):
        raise ValueError(f"Field '{key}' must be a string")
    return val


def _require_float(obj: Dict[str, Any], key: str) -> float:
    val = obj.get(key)
    if isinstance(val, (int, float)):
        return float(val)
    raise ValueError(f"Field '{key}' must be a number")


def _require_int(obj: Dict[str, Any], key: str) -> int:
    val = obj.get(key)
    if isinstance(val, bool):
        raise ValueError(f"Field '{key}' must be an integer")
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float) and float(val).is_integer():
        return int(val)
    raise ValueError(f"Field '{key}' must be an integer")


def _clamp_range(name: str, value: float, *, lo: float, hi: float) -> float:
    if not (lo <= value <= hi):
        raise ValueError(f"Field '{name}' out of range [{lo}, {hi}]: {value}")
    return value


def parse_tool_command(obj: Any) -> ToolCommand:
    """Parse + validate a tool command.

    This is the safety boundary: only whitelisted actions and bounded parameters.
    """

    data = _require_dict(obj)
    cmd_type = _require_str(data, "type")

    if cmd_type == "stop":
        _only_fields(data, {"type"})
        return StopCommand()

    if cmd_type == "move":
        _only_fields(data, {"type", "direction", "speed", "duration_s"})
        direction = _require_str(data, "direction")
        if direction not in ("forward", "backward", "left", "right"):
            raise ValueError("Invalid move direction")
        speed = _clamp_range("speed", _require_float(data, "speed"), lo=0.0, hi=1.0)
        duration_s = _clamp_range("duration_s", _require_float(data, "duration_s"), lo=0.0, hi=3.0)
        return MoveCommand(type="move", direction=direction, speed=speed, duration_s=duration_s)

    if cmd_type == "turn":
        _only_fields(data, {"type", "direction", "speed", "duration_s"})
        direction = _require_str(data, "direction")
        if direction not in ("left", "right"):
            raise ValueError("Invalid turn direction")
        speed = _clamp_range("speed", _require_float(data, "speed"), lo=0.0, hi=1.0)
        duration_s = _clamp_range("duration_s", _require_float(data, "duration_s"), lo=0.0, hi=3.0)
        return TurnCommand(type="turn", direction=direction, speed=speed, duration_s=duration_s)

    if cmd_type == "pose":
        _only_fields(data, {"type", "name"})
        name = _require_str(data, "name")
        if name not in ("sit", "stand", "wave", "dance", "reset"):
            raise ValueError("Invalid pose name")
        return PoseCommand(type="pose", name=name)

    if cmd_type == "action":
        _only_fields(data, {"type", "id"})
        action_id = _require_int(data, "id")
        if not (1 <= action_id <= 24):
            raise ValueError("Invalid action id (allowed: 1-24)")
        return ActionCommand(type="action", id=action_id)

    raise ValueError(f"Unsupported command type: {cmd_type}")


def parse_tool_command_json(text: str) -> ToolCommand:
    return parse_tool_command(json.loads(text))
