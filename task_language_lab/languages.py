"""Discrete languages for horizontal text boxes on an integer grid."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable


class Token(IntEnum):
    PAD = 0
    BOS = 1
    EOS = 2
    OPEN = 3
    CLOSE = 4


FIRST_VALUE = len(Token)


@dataclass(frozen=True, order=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@dataclass(frozen=True)
class Grid:
    width: int = 32
    height: int = 24
    max_side: int = 4

    def __post_init__(self) -> None:
        if not 1 <= self.max_side <= min(self.width, self.height):
            raise ValueError("Invalid grid or maximum side")

    def contains(self, box: Box) -> bool:
        return (
            0 <= box.x0 < box.x1 <= self.width
            and 0 <= box.y0 < box.y1 <= self.height
        )

    def supports(self, box: Box) -> bool:
        return (
            self.contains(box)
            and 1 <= box.height <= self.max_side
            and box.width >= box.height
        )


def canonical_order(boxes: Iterable[Box]) -> list[Box]:
    return sorted(boxes, key=lambda b: (b.y0, b.x0, b.y1, b.x1))


def square_trace(box: Box) -> list[Box]:
    """Cover a horizontal rectangle with equal squares.

    The last square overlaps the previous one when needed. Its right edge
    is exactly the object's right edge. No quantization beyond the grid.
    """
    side = box.height
    if side <= 0 or box.width < side:
        raise ValueError("Expected a horizontal rectangle")
    starts = range(box.x0, box.x1 - side + 1, side)
    positions = sorted(set(starts) | {box.x1 - side})
    return [Box(x, box.y0, x + side, box.y1) for x in positions]


def enclosing_box(boxes: list[Box]) -> Box:
    if not boxes:
        raise ValueError("Empty object")
    return Box(
        min(b.x0 for b in boxes),
        min(b.y0 for b in boxes),
        max(b.x1 for b in boxes),
        max(b.y1 for b in boxes),
    )


@dataclass(frozen=True)
class Decoded:
    boxes: tuple[Box, ...]
    valid: bool


class Language(ABC):
    """A tokenizer/interpreter pair; no model or dataset dependencies."""

    def __init__(self, grid: Grid) -> None:
        self.grid = grid

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        pass

    @abstractmethod
    def encode_box(self, box: Box) -> list[int]:
        pass

    @abstractmethod
    def decode_box(self, values: list[int]) -> Box:
        pass

    @abstractmethod
    def allowed_body(self, values: list[int]) -> list[int]:
        """Allowed next tokens once an object has been opened."""

    def encode(self, boxes: Iterable[Box]) -> list[int]:
        tokens = [int(Token.BOS)]
        for box in canonical_order(boxes):
            if not self.grid.supports(box):
                raise ValueError(f"Unsupported box: {box}")
            tokens.extend([Token.OPEN, *self.encode_box(box), Token.CLOSE])
        return [*map(int, tokens), int(Token.EOS)]

    def allowed_next(self, prefix: list[int]) -> list[int]:
        if not prefix or prefix[0] != Token.BOS:
            raise ValueError("Missing BOS")
        if Token.EOS in prefix:
            return [int(Token.PAD)]
        if prefix[-1] in (Token.BOS, Token.CLOSE):
            return [int(Token.OPEN), int(Token.EOS)]
        start = len(prefix) - 1 - prefix[::-1].index(Token.OPEN)
        return self.allowed_body(prefix[start + 1:])

    def decode(self, tokens: Iterable[int]) -> Decoded:
        """Strict syntax and geometry, with completed-object recovery."""
        ids = list(tokens)
        boxes: list[Box] = []
        body: list[int] = []
        opened = False
        if not ids or ids[0] != Token.BOS:
            return Decoded((), False)
        for i, token in enumerate(ids[1:], 1):
            if token == Token.EOS and not opened:
                return Decoded(
                    tuple(boxes), all(t == Token.PAD for t in ids[i + 1:])
                )
            if token == Token.OPEN and not opened:
                opened = True
            elif token == Token.CLOSE and opened:
                try:
                    box = self.decode_box(body)
                    if not self.grid.supports(box):
                        raise ValueError("Invalid geometry")
                except (ValueError, IndexError, KeyError):
                    return Decoded(tuple(boxes), False)
                boxes.append(box)
                body = []
                opened = False
            elif opened and FIRST_VALUE <= token < self.vocab_size:
                body.append(token)
            else:
                return Decoded(tuple(boxes), False)
        return Decoded(tuple(boxes), False)


class CoordinateLanguage(Language):
    """OPEN x0 y0 x1 y1 CLOSE, with shared numerical vocabulary."""

    @property
    def vocab_size(self) -> int:
        return FIRST_VALUE + max(self.grid.width, self.grid.height) + 1

    def encode_box(self, box: Box) -> list[int]:
        return [
            FIRST_VALUE + v for v in (box.x0, box.y0, box.x1, box.y1)
        ]

    def decode_box(self, values: list[int]) -> Box:
        if len(values) != 4:
            raise ValueError("Expected four coordinates")
        return Box(*(v - FIRST_VALUE for v in values))

    def allowed_body(self, values: list[int]) -> list[int]:
        coords = [v - FIRST_VALUE for v in values]
        if len(coords) == 0:
            limits = (0, self.grid.width - 1)
        elif len(coords) == 1:
            limits = (0, self.grid.height - 1)
        elif len(coords) == 2:
            limits = (coords[0] + 1, self.grid.width)
        elif len(coords) == 3:
            limits = (
                coords[1] + 1,
                min(
                    self.grid.height,
                    coords[1] + self.grid.max_side,
                    coords[1] + coords[2] - coords[0],
                ),
            )
        else:
            return [int(Token.CLOSE)]
        return [FIRST_VALUE + v for v in range(limits[0], limits[1] + 1)]


class AbsoluteTraceLanguage(Language):
    """OPEN SQUARE(x,y,side)+ CLOSE, one categorical token per square."""

    def __init__(self, grid: Grid) -> None:
        super().__init__(grid)
        self.squares = tuple(
            Box(x, y, x + side, y + side)
            for side in range(1, grid.max_side + 1)
            for y in range(grid.height - side + 1)
            for x in range(grid.width - side + 1)
        )
        self.ids = {
            square: FIRST_VALUE + i
            for i, square in enumerate(self.squares)
        }

    @property
    def square_end(self) -> int:
        return FIRST_VALUE + len(self.squares)

    @property
    def vocab_size(self) -> int:
        return self.square_end

    def get_square(self, token: int) -> Box:
        if not FIRST_VALUE <= token < self.square_end:
            raise ValueError("Invalid square token")
        return self.squares[token - FIRST_VALUE]

    def encode_box(self, box: Box) -> list[int]:
        return [self.ids[square] for square in square_trace(box)]

    def decode_box(self, values: list[int]) -> Box:
        squares = [self.get_square(v) for v in values]
        validate_trace(squares)
        return enclosing_box(squares)

    def allowed_body(self, values: list[int]) -> list[int]:
        if not values:
            return list(range(FIRST_VALUE, self.square_end))
        last = self.get_square(values[-1])
        max_dx = min(last.width, self.grid.width - last.x1)
        return [int(Token.CLOSE)] + [
            self.ids[shift_right(last, dx)] for dx in range(1, max_dx + 1)
        ]


def shift_right(box: Box, dx: int) -> Box:
    return Box(box.x0 + dx, box.y0, box.x1 + dx, box.y1)


def validate_trace(squares: list[Box]) -> None:
    if not squares:
        raise ValueError("Empty trace")
    for a, b in zip(squares, squares[1:]):
        if not (
            a.width == b.width and a.y0 == b.y0
            and 0 < b.x0 - a.x0 <= a.width
        ):
            raise ValueError("Trace must be horizontal, contiguous, monotone")


class RelativeTraceLanguage(AbsoluteTraceLanguage):
    """OPEN SQUARE(x,y,side) RIGHT(dx)* CLOSE."""

    @property
    def vocab_size(self) -> int:
        return self.square_end + self.grid.max_side

    def encode_box(self, box: Box) -> list[int]:
        squares = square_trace(box)
        shifts = [
            self.square_end + b.x0 - a.x0 - 1
            for a, b in zip(squares, squares[1:])
        ]
        return [self.ids[squares[0]], *shifts]

    def get_trace(self, values: list[int]) -> list[Box]:
        if not values:
            raise ValueError("Empty trace")
        squares = [self.get_square(values[0])]
        for token in values[1:]:
            dx = token - self.square_end + 1
            if not 1 <= dx <= self.grid.max_side:
                raise ValueError("Invalid relative token")
            squares.append(shift_right(squares[-1], dx))
        validate_trace(squares)
        return squares

    def decode_box(self, values: list[int]) -> Box:
        return enclosing_box(self.get_trace(values))

    def allowed_body(self, values: list[int]) -> list[int]:
        if not values:
            return list(range(FIRST_VALUE, self.square_end))
        last = self.get_trace(values)[-1]
        max_dx = min(last.width, self.grid.width - last.x1)
        return [int(Token.CLOSE)] + [
            self.square_end + dx - 1 for dx in range(1, max_dx + 1)
        ]


LANGUAGES = {
    "coordinates": CoordinateLanguage,
    "absolute_trace": AbsoluteTraceLanguage,
    "relative_trace": RelativeTraceLanguage,
}
