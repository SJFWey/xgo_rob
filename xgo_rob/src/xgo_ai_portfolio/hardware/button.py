from __future__ import annotations

from abc import ABC, abstractmethod


class ButtonBase(ABC):
    """Abstract button interface for detecting key presses."""

    @abstractmethod
    def press_a(self) -> bool:
        """Check if button A is pressed."""

    @abstractmethod
    def press_b(self) -> bool:
        """Check if button B is pressed."""

    @abstractmethod
    def press_c(self) -> bool:
        """Check if button C is pressed."""

    @abstractmethod
    def press_d(self) -> bool:
        """Check if button D is pressed."""


class MockButton(ButtonBase):
    """Desktop-safe mock button (never pressed)."""

    def press_a(self) -> bool:
        return False

    def press_b(self) -> bool:
        return False

    def press_c(self) -> bool:
        return False

    def press_d(self) -> bool:
        return False


class XGOButton(ButtonBase):
    """
    Hardware button adapter using the XGO's `key` module.

    On Raspberry Pi with the XGO SDK, the `key` module provides access to
    the physical buttons on the device.
    """

    def __init__(self) -> None:
        try:
            from key import Button  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Hardware buttons require the `key` module from XGO SDK on Raspberry Pi.\n"
                "If you're on desktop, use the mock button instead.\n"
                f"Import error: {exc}"
            ) from exc
        self._button = Button()

    def press_a(self) -> bool:
        return bool(self._button.press_a())

    def press_b(self) -> bool:
        return bool(self._button.press_b())

    def press_c(self) -> bool:
        return bool(self._button.press_c())

    def press_d(self) -> bool:
        return bool(self._button.press_d())


def create_button(*, mock: bool = False) -> ButtonBase:
    """
    Creates a button adapter.

    Args:
        mock (bool): If True, use a desktop-safe mock.

    Returns:
        ButtonBase: Button adapter.
    """
    if mock:
        return MockButton()
    return XGOButton()
