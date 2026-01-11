from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple


# Theme colors from original demos
SPLASH_THEME_COLOR = (15, 21, 46)
BTN_SELECTED = (24, 47, 223)
BTN_UNSELECTED = (20, 30, 53)
TXT_SELECTED = (255, 255, 255)
TXT_UNSELECTED = (76, 86, 127)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_RED = (238, 55, 59)
MIC_PURPLE = (24, 47, 223)


@dataclass(frozen=True)
class LcdSize:
    """LCD size in pixels (width x height)."""

    width: int
    height: int


class XGOLcdDisplay:
    """
    Wrapper around `xgoscreen.LCD_2inch` for showing OpenCV frames and UI elements.

    This is intended for Raspberry Pi setups where demos render to the 2-inch LCD
    instead of a desktop OpenCV window.
    """

    def __init__(self, font_path: Optional[str] = None) -> None:
        try:
            import xgoscreen.LCD_2inch as LCD_2inch  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "LCD output requires `xgoscreen` (vendor library) on Raspberry Pi.\n"
                "If you're on desktop, use --display window.\n"
                f"Import error: {exc}"
            ) from exc

        try:
            from PIL import Image, ImageDraw, ImageFont  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "LCD output requires Pillow. Install with: pip install pillow"
            ) from exc

        self._Image = Image
        self._ImageDraw = ImageDraw
        self._ImageFont = ImageFont
        self._lcd = LCD_2inch.LCD_2inch()
        self._lcd.clear()

        # The vendor LCD uses swapped width/height naming in many examples.
        self._size = LcdSize(width=int(self._lcd.height), height=int(self._lcd.width))

        # Create persistent splash canvas for UI overlays
        self._splash = self._Image.new(
            "RGB", (self._size.width, self._size.height), SPLASH_THEME_COLOR
        )
        self._draw = self._ImageDraw.Draw(self._splash)

        # Load fonts (best-effort)
        self._fonts = self._load_fonts(font_path)

        self._lcd.ShowImage(self._splash)

    def _load_fonts(self, font_path: Optional[str]) -> dict:
        """
        Loads fonts for text rendering.

        Args:
            font_path (Optional[str]): Path to a .ttc/.ttf font file.

        Returns:
            dict: Dictionary of font sizes to PIL ImageFont objects.
        """
        fonts = {}
        font_file = font_path or "/home/pi/model/msyh.ttc"

        for size in [15, 16, 17, 18, 20]:
            try:
                fonts[size] = self._ImageFont.truetype(font_file, size)
            except Exception:
                fonts[size] = self._ImageFont.load_default()

        return fonts

    @property
    def size(self) -> LcdSize:
        """
        Returns the LCD size.

        Returns:
            LcdSize: LCD size in pixels.
        """
        return self._size

    @property
    def splash(self):
        """Returns the splash canvas for direct drawing."""
        return self._splash

    @property
    def draw(self):
        """Returns the ImageDraw object for direct drawing."""
        return self._draw

    def get_font(self, size: int = 17):
        """Returns a font of the specified size."""
        return self._fonts.get(size, self._fonts.get(17))

    def show(self, frame_bgr: Any) -> int:
        """
        Shows a BGR frame on the LCD (best-effort).

        Args:
            frame_bgr (Any): OpenCV BGR frame (`numpy.ndarray`).

        Returns:
            int: Always returns -1 (LCD has no keyboard events).
        """
        rgb = frame_bgr[..., ::-1].copy()
        img = self._Image.fromarray(rgb)
        if (img.width, img.height) != (self._size.width, self._size.height):
            img = img.resize((self._size.width, self._size.height))
        self._lcd.ShowImage(img)
        return -1

    def show_splash(self) -> None:
        """Shows the current splash canvas."""
        self._lcd.ShowImage(self._splash)

    def clear_splash(self, color: Tuple[int, int, int] = SPLASH_THEME_COLOR) -> None:
        """Clears the splash canvas to the specified color."""
        self._draw.rectangle(
            [(0, 0), (self._size.width, self._size.height)], fill=color
        )

    def draw_rect(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        color: Tuple[int, int, int],
        outline: Optional[Tuple[int, int, int]] = None,
        width: int = 1,
    ) -> None:
        """
        Draws a rectangle on the splash canvas.

        Args:
            x (int): Top-left x coordinate.
            y (int): Top-left y coordinate.
            w (int): Right/bottom x coordinate (or width depending on usage).
            h (int): Right/bottom y coordinate (or height depending on usage).
            color (Tuple[int, int, int]): Fill color RGB.
            outline (Optional[Tuple[int, int, int]]): Outline color RGB.
            width (int): Outline width.
        """
        self._draw.rectangle([(x, y), (w, h)], fill=color, outline=outline, width=width)

    def draw_text(
        self,
        x: int,
        y: int,
        text: str,
        color: Tuple[int, int, int] = COLOR_WHITE,
        font_size: int = 17,
    ) -> None:
        """
        Draws text on the splash canvas.

        Args:
            x (int): X coordinate.
            y (int): Y coordinate.
            text (str): Text to draw.
            color (Tuple[int, int, int]): Text color RGB.
            font_size (int): Font size.
        """
        font = self.get_font(font_size)
        self._draw.text((x, y), text, fill=color, font=font)

    def draw_text_box(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        text: str,
        text_color: Tuple[int, int, int] = COLOR_WHITE,
        bg_color: Tuple[int, int, int] = SPLASH_THEME_COLOR,
        outline_color: Optional[Tuple[int, int, int]] = COLOR_WHITE,
        font_size: int = 17,
        outline_width: int = 3,
    ) -> None:
        """
        Draws a text box (rectangle with text inside).

        Args:
            x (int): Top-left x coordinate.
            y (int): Top-left y coordinate.
            w (int): Width of the box.
            h (int): Height of the box.
            text (str): Text to draw inside.
            text_color (Tuple[int, int, int]): Text color RGB.
            bg_color (Tuple[int, int, int]): Background color RGB.
            outline_color (Optional[Tuple[int, int, int]]): Outline color RGB.
            font_size (int): Font size.
            outline_width (int): Outline width.
        """
        self._draw.rectangle(
            [(x, y), (x + w, y + h)],
            fill=bg_color,
            outline=outline_color,
            width=outline_width,
        )
        # Offset text slightly from the box edges
        self.draw_text(x + 15, y + 10, text, color=text_color, font_size=font_size)

    def show_message(
        self,
        message: str,
        color: Tuple[int, int, int] = COLOR_WHITE,
        font_size: int = 20,
    ) -> None:
        """
        Shows a centered message on a fresh splash.

        Args:
            message (str): Message to display.
            color (Tuple[int, int, int]): Text color RGB.
            font_size (int): Font size.
        """
        self.clear_splash()
        # Simple centering (approximate)
        x = 20
        y = self._size.height // 2 - font_size // 2
        self.draw_text(x, y, message, color=color, font_size=font_size)
        self.show_splash()

    def close(self) -> None:
        """Clears the LCD (best-effort)."""
        try:
            self._lcd.clear()
        except Exception:
            return None

