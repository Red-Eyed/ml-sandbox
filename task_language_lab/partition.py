"""Executable partition languages with optional run-length instructions."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import groupby


class Operation(Enum):
    NEW = "NEW"
    JOIN = "JOIN"
    HOLD = "HOLD"


@dataclass(frozen=True)
class Instruction:
    operation: Operation
    length: int = 1
    group: int | None = None


Partition = tuple[int | None, ...]


def canonicalize(labels: Iterable[int | None]) -> Partition:
    """Rename groups by first occurrence; None denotes an ungrouped item."""
    groups: dict[int, int] = {}
    return tuple(
        None if label is None else groups.setdefault(label, len(groups))
        for label in labels
    )


def allowed_operations(remaining: int, group_count: int) -> tuple[Operation, ...]:
    """The interpreter's operation mask; completion is implicit."""
    if remaining < 0 or group_count < 0:
        raise ValueError("Invalid interpreter state")
    if remaining == 0:
        return ()
    if group_count == 0:
        return Operation.NEW, Operation.HOLD
    return Operation.NEW, Operation.JOIN, Operation.HOLD


def allowed_lengths(remaining: int, max_run: int) -> range:
    if remaining < 0 or max_run < 1:
        raise ValueError("Invalid run-length bound")
    return range(1, min(remaining, max_run) + 1)


def encode(labels: Iterable[int | None], max_run: int = 1) -> list[Instruction]:
    """Serialize the canonical partition using maximal legal runs."""
    if max_run < 1:
        raise ValueError("max_run must be positive")
    program: list[Instruction] = []
    created = 0
    for group, members in groupby(canonicalize(labels)):
        count = sum(1 for _ in members)
        while count:
            length = min(count, max_run)
            if group is None:
                instruction = Instruction(Operation.HOLD, length)
            elif group == created:
                instruction = Instruction(Operation.NEW, length)
                created += 1
            else:
                instruction = Instruction(Operation.JOIN, length, group)
            program.append(instruction)
            count -= length
    return program


def execute(
    program: Iterable[Instruction], size: int, max_run: int = 1
) -> Partition:
    """Interpret a program or reject it; never return an incomplete partition."""
    if size < 0 or max_run < 1:
        raise ValueError("Invalid interpreter configuration")
    labels: list[int | None] = []
    group_count = 0
    for instruction in program:
        remaining = size - len(labels)
        operation = instruction.operation
        if operation not in allowed_operations(remaining, group_count):
            raise ValueError("Illegal operation at current cursor")
        if (
            type(instruction.length) is not int
            or instruction.length not in allowed_lengths(remaining, max_run)
        ):
            raise ValueError("Illegal run length")
        if operation is Operation.JOIN:
            group = instruction.group
            if type(group) is not int or not 0 <= group < group_count:
                raise ValueError("JOIN target must be an existing group")
        else:
            if instruction.group is not None:
                raise ValueError("Only JOIN accepts an explicit group ID")
            if operation is Operation.NEW:
                group = group_count
                group_count += 1
            else:
                group = None
        labels.extend([group] * instruction.length)
    if len(labels) != size:
        raise ValueError("Program did not consume the complete input")
    return tuple(labels)


def pointer_distances(program: Sequence[Instruction]) -> list[int]:
    """JOIN distances in input items, measured from the NEW cursor."""
    cursor = 0
    starts: list[int] = []
    distances: list[int] = []
    for instruction in program:
        if instruction.operation is Operation.NEW:
            starts.append(cursor)
        elif instruction.operation is Operation.JOIN:
            if instruction.group is None:
                raise ValueError("JOIN is missing a group")
            distances.append(cursor - starts[instruction.group])
        cursor += instruction.length
    return distances
