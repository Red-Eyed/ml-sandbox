"""Detection metrics independent of the decoder architecture."""
from collections.abc import Sequence
from dataclasses import dataclass

from .languages import Box


def iou(a: Box, b: Box) -> float:
    intersection = max(0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(
        0, min(a.y1, b.y1) - max(a.y0, b.y0)
    )
    union = a.width * a.height + b.width * b.height - intersection
    return intersection / union if union > 0 else 0.0


def match_count(
    predictions: Sequence[Box], targets: Sequence[Box], threshold: float
) -> int:
    """Maximum cardinality bipartite matching at a fixed IoU threshold."""
    adjacency = [
        [j for j, target in enumerate(targets) if iou(pred, target) >= threshold]
        for pred in predictions
    ]
    matched: dict[int, int] = {}

    def augment(i: int, visited: set[int]) -> bool:
        for j in adjacency[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in matched or augment(matched[j], visited):
                matched[j] = i
                return True
        return False

    return sum(augment(i, set()) for i in range(len(predictions)))


@dataclass
class DetectionCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(
        self, predictions: Sequence[Box], targets: Sequence[Box], threshold: float
    ) -> None:
        tp = match_count(predictions, targets, threshold)
        self.tp += tp
        self.fp += len(predictions) - tp
        self.fn += len(targets) - tp

    def metrics(self) -> dict[str, float]:
        def ratio(a: int, b: int) -> float:
            return a / b if b else 0.0

        return {
            "precision": ratio(self.tp, self.tp + self.fp),
            "recall": ratio(self.tp, self.tp + self.fn),
            "f1": ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
        }
