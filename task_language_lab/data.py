"""Synthetic text-line images, with exact integer-grid annotations."""
from dataclasses import dataclass
import random
import string

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .languages import Box, Grid


@dataclass(frozen=True)
class DataConfig:
    grid: Grid = Grid()
    cell_px: int = 6
    max_objects: int = 4
    max_attempts: int = 100
    noise_std: float = 5.0
    min_text_chars: int = 2
    max_text_chars: int = 20

    def __post_init__(self) -> None:
        if min(
            self.cell_px, self.max_attempts, self.min_text_chars
        ) <= 0 or self.max_objects < 0:
            raise ValueError("Invalid data configuration")
        if self.max_text_chars < self.min_text_chars or self.noise_std < 0:
            raise ValueError("Invalid text length or noise")


def intersects(a: Box, b: Box) -> bool:
    return (
        a.x0 < b.x1 and b.x0 < a.x1
        and a.y0 < b.y1 and b.y0 < a.y1
    )


def sample_boxes(config: DataConfig, seed: int) -> list[Box]:
    rng = random.Random(seed)
    grid = config.grid
    target = rng.randint(0, config.max_objects)
    boxes: list[Box] = []
    for _ in range(config.max_attempts):
        if len(boxes) >= target:
            break
        height = rng.randint(1, grid.max_side)
        width = rng.randint(height, grid.width)
        x0 = rng.randint(0, grid.width - width)
        y0 = rng.randint(0, grid.height - height)
        box = Box(x0, y0, x0 + width, y0 + height)
        if not any(intersects(box, other) for other in boxes):
            boxes.append(box)
    return boxes


def render_text(text: str, width: int, height: int) -> Image.Image:
    font = ImageFont.load_default()
    left, top, right, bottom = font.getbbox(text)
    image = Image.new("L", (right - left, bottom - top), 255)
    ImageDraw.Draw(image).text((-left, -top), text, font=font, fill=0)
    return image.resize((width, height), Image.Resampling.BILINEAR)


def generate_sample(
    config: DataConfig, seed: int
) -> tuple[np.ndarray, list[Box]]:
    boxes = sample_boxes(config, seed)
    rng = random.Random(seed)
    noise = np.random.default_rng(seed)
    cell = config.cell_px
    image = Image.new(
        "L", (config.grid.width * cell, config.grid.height * cell), 255
    )
    alphabet = string.ascii_letters + string.digits
    for box in boxes:
        count = min(
            config.max_text_chars,
            max(config.min_text_chars, round(box.width / box.height * 2)),
        )
        text = "".join(rng.choices(alphabet, k=count))
        content = render_text(text, box.width * cell, box.height * cell)
        image.paste(content, (box.x0 * cell, box.y0 * cell))
    pixels = np.asarray(image, dtype=np.float32)
    pixels += noise.normal(0, config.noise_std, pixels.shape)
    pixels = np.clip(pixels / 255.0, 0, 1)
    return pixels.astype(np.float32), boxes
