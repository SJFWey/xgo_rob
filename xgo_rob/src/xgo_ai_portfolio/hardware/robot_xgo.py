from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

from xgo_ai_portfolio.llm.tool_schema import (
    ActionCommand,
    MoveCommand,
    PoseCommand,
    StopCommand,
    ToolCommand,
    TurnCommand,
)


XGODogType = Literal["L", "M", "R"]  # Lite, Mini, Rider


@dataclass(frozen=True)
class RobotConfig:
    """Robot connection configuration.

    For Raspberry Pi CM4 + XGO, the default serial device is often /dev/ttyAMA0.
    """

    port: str = "/dev/ttyAMA0"
    version: str = "xgolite"
    auto_detect: bool = True  # Auto-detect XGO version from firmware


class RobotBase(ABC):
    """Abstract robot interface used by pipelines."""

    @property
    def dog_type(self) -> Optional[XGODogType]:
        """Returns the detected robot type (L/M/R), or None if unknown."""
        return None

    @abstractmethod
    def execute(self, command: ToolCommand) -> None:
        """
        Executes a validated, whitelisted tool command.

        Args:
            command (ToolCommand): A validated tool command.
        """

    def reset(self) -> None:
        """Resets the robot to default pose."""
        pass

    def attitude(self, axes: List[str], values: List[float]) -> None:
        """
        Sets the robot's attitude (roll/pitch/yaw).

        Used by face tracking demos to make the robot follow the face.

        Args:
            axes (List[str]): List of axes ('r', 'p', 'y' for roll/pitch/yaw).
            values (List[float]): Corresponding values for each axis.
        """
        pass

    def translation(self, axis: str, value: float) -> None:
        """
        Sets translation along an axis.

        Args:
            axis (str): 'x', 'y', or 'z'.
            value (float): Translation value in mm.
        """
        pass

    def action(self, action_id: int) -> None:
        """
        Executes an action group by ID.

        Args:
            action_id (int): Action group ID (1-24 for XGO).
        """
        pass

    def rider_height(self, height: int) -> None:
        """Sets rider height (XGO-RIDER only)."""
        pass

    def rider_turn(self, speed: int) -> None:
        """Sets rider turn speed (XGO-RIDER only)."""
        pass

    def close(self) -> None:
        """Closes any hardware resources held by the robot."""
        return None


class MockXGORobot(RobotBase):
    """Desktop-safe robot mock."""

    def __init__(self, dog_type: XGODogType = "L") -> None:
        self._dog_type = dog_type

    @property
    def dog_type(self) -> Optional[XGODogType]:
        return self._dog_type

    def execute(self, command: ToolCommand) -> None:
        if isinstance(command, StopCommand):
            print("[MOCK ROBOT] stop")
            return
        if isinstance(command, MoveCommand):
            print(
                f"[MOCK ROBOT] move {command.direction} speed={command.speed:.2f} "
                f"duration_s={command.duration_s:.2f}"
            )
            time.sleep(min(command.duration_s, 0.2))
            return
        if isinstance(command, TurnCommand):
            print(
                f"[MOCK ROBOT] turn {command.direction} speed={command.speed:.2f} "
                f"duration_s={command.duration_s:.2f}"
            )
            time.sleep(min(command.duration_s, 0.2))
            return
        if isinstance(command, PoseCommand):
            print(f"[MOCK ROBOT] pose {command.name}")
            time.sleep(0.1)
            return
        if isinstance(command, ActionCommand):
            print(f"[MOCK ROBOT] action id={command.id}")
            time.sleep(0.1)
            return
        raise TypeError(f"Unsupported command: {command}")

    def reset(self) -> None:
        print("[MOCK ROBOT] reset")

    def attitude(self, axes: List[str], values: List[float]) -> None:
        print(f"[MOCK ROBOT] attitude axes={axes} values={values}")

    def translation(self, axis: str, value: float) -> None:
        print(f"[MOCK ROBOT] translation axis={axis} value={value}")

    def action(self, action_id: int) -> None:
        print(f"[MOCK ROBOT] action id={action_id}")
        time.sleep(0.1)

    def rider_height(self, height: int) -> None:
        print(f"[MOCK ROBOT] rider_height={height}")

    def rider_turn(self, speed: int) -> None:
        print(f"[MOCK ROBOT] rider_turn={speed}")


class XGORobot(RobotBase):
    """Best-effort adapter for real XGO robot.

    This repo intentionally avoids vendor SDK copies. If you have an XGO Python SDK
    installed on the Pi, you can extend this adapter to call it.
    """

    def __init__(self, config: RobotConfig):
        """
        Creates a real robot adapter using `xgolib`.

        Args:
            config (RobotConfig): Connection configuration.
        """
        self._config = config
        self._dog_type: Optional[XGODogType] = None
        self._xgo = self._connect()

    @property
    def dog_type(self) -> Optional[XGODogType]:
        return self._dog_type

    def _connect(self):
        """
        Connects to the XGO robot via `xgolib`, with optional auto-detection.

        Returns:
            object: An instance of `xgolib.XGO`.
        """
        try:
            from xgolib import XGO  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "Real robot control requires the vendor SDK `xgolib` on Raspberry Pi.\n"
                "If you're on desktop, run with --mock-robot.\n"
                f"Import error: {exc}"
            ) from exc

        # Create initial connection
        xgo = XGO(port=self._config.port, version=self._config.version)

        # Auto-detect XGO version from firmware
        if self._config.auto_detect:
            try:
                fm = xgo.read_firmware()
                if fm and len(fm) > 0:
                    first_char = fm[0].upper()
                    if first_char == "M":
                        print("Detected XGO-MINI")
                        xgo = XGO(port=self._config.port, version="xgomini")
                        self._dog_type = "M"
                    elif first_char == "L":
                        print("Detected XGO-LITE")
                        self._dog_type = "L"
                    elif first_char == "R":
                        print("Detected XGO-RIDER")
                        xgo = XGO(port=self._config.port, version="xgorider")
                        self._dog_type = "R"
                    else:
                        print(f"Unknown XGO firmware: {fm}, using default version")
                        self._dog_type = "L"
            except Exception as e:
                print(f"Auto-detect failed: {e}, using configured version")

        return xgo

    def _stop_all(self) -> None:
        """Stops translation/turning immediately (best-effort)."""
        try:
            self._xgo.move_x(0)
        except Exception:
            pass
        try:
            self._xgo.move_y(0)
        except Exception:
            pass
        try:
            self._xgo.turn(0)
        except Exception:
            pass

    def execute(self, command: ToolCommand) -> None:  # pragma: no cover
        """
        Executes a tool command on the real robot (blocking for duration commands).

        Notes:
            This intentionally keeps the mapping conservative and bounded:
            - move_x: [-25, 25] mm
            - move_y: [-18, 18] mm
            - turn:   [-150, 150] (angular velocity)

        Args:
            command (ToolCommand): A validated tool command.
        """
        if isinstance(command, StopCommand):
            self._stop_all()
            return

        if isinstance(command, MoveCommand):
            if command.direction in ("forward", "backward"):
                step = int(round(25 * command.speed))
                if command.direction == "backward":
                    step = -step
                self._xgo.move_x(step)
                time.sleep(command.duration_s)
                self._xgo.move_x(0)
                return

            if command.direction in ("left", "right"):
                step = int(round(18 * command.speed))
                if command.direction == "right":
                    step = -step
                self._xgo.move_y(step)
                time.sleep(command.duration_s)
                self._xgo.move_y(0)
                return

            raise ValueError(f"Unsupported move direction: {command.direction}")

        if isinstance(command, TurnCommand):
            # Reference demos treat positive as "left" rotation.
            val = int(round(150 * command.speed))
            if command.direction == "right":
                val = -val
            self._xgo.turn(val)
            time.sleep(command.duration_s)
            self._xgo.turn(0)
            return

        if isinstance(command, PoseCommand):
            if command.name == "reset":
                self._stop_all()
                self._xgo.reset()
                return

            action_map = {
                "stand": 2,
                "sit": 11,
                "wave": 12,
                "dance": 22,
            }
            action_id = action_map.get(command.name)
            if action_id is None:
                raise ValueError(f"Unsupported pose: {command.name}")
            self._xgo.action(int(action_id))
            return

        if isinstance(command, ActionCommand):
            self._xgo.action(int(command.id))
            return

        raise TypeError(f"Unsupported command: {command}")

    def reset(self) -> None:  # pragma: no cover
        """Resets the robot to default pose."""
        try:
            self._xgo.reset()
        except Exception:
            pass

    def attitude(self, axes: List[str], values: List[float]) -> None:  # pragma: no cover
        """
        Sets the robot's attitude (roll/pitch/yaw).

        This is used by face tracking demos to make the robot follow the face.
        Maps to xgo.attitude(['y','p'], [yaw_val, pitch_val]).

        Args:
            axes (List[str]): List of axes ('r', 'p', 'y' for roll/pitch/yaw).
            values (List[float]): Corresponding values for each axis.
        """
        try:
            self._xgo.attitude(axes, values)
        except Exception:
            pass

    def translation(self, axis: str, value: float) -> None:  # pragma: no cover
        """
        Sets translation along an axis.

        Args:
            axis (str): 'x', 'y', or 'z'.
            value (float): Translation value in mm.
        """
        try:
            self._xgo.translation(axis, value)
        except Exception:
            pass

    def action(self, action_id: int) -> None:  # pragma: no cover
        """
        Executes an action group by ID.

        Args:
            action_id (int): Action group ID (1-24 for XGO).
        """
        try:
            self._xgo.action(int(action_id))
        except Exception:
            pass

    def rider_height(self, height: int) -> None:  # pragma: no cover
        """Sets rider height (XGO-RIDER only)."""
        try:
            self._xgo.rider_height(height)
        except Exception:
            pass

    def rider_turn(self, speed: int) -> None:  # pragma: no cover
        """Sets rider turn speed (XGO-RIDER only)."""
        try:
            self._xgo.rider_turn(speed)
        except Exception:
            pass

    def close(self) -> None:  # pragma: no cover
        """
        Resets the robot (best-effort) and releases resources.
        """
        try:
            self._stop_all()
        except Exception:
            pass
        try:
            self._xgo.reset()
        except Exception:
            pass
