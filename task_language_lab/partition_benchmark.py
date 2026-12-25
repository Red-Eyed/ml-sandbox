"""Representation-only ablation for partition languages and traversal order."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random

import numpy as np

from .partition import canonicalize, encode, execute, pointer_distances


@dataclass(frozen=True)
class Config:
    nodes: int = 10_000
    samples: int = 10
    min_group_size: int = 2
    max_group_size: int = 8
    hold_probability: float = 0.05
    shuffle_window: int = 16
    seed: int = 42

    def __post_init__(self) -> None:
        if self.nodes < 1 or self.samples < 1 or self.shuffle_window < 1:
            raise ValueError("Positive counts required")
        if not 1 <= self.min_group_size <= self.max_group_size:
            raise ValueError("Invalid group-size interval")
        if not 0.0 <= self.hold_probability <= 1.0:
            raise ValueError("Invalid hold probability")


def sample_partition(config: Config, rng: random.Random) -> list[int | None]:
    labels: list[int | None] = []
    group = 0
    while len(labels) < config.nodes:
        count = min(
            rng.randint(config.min_group_size, config.max_group_size),
            config.nodes - len(labels),
        )
        labels.extend(
            None if rng.random() < config.hold_probability else group
            for _ in range(count)
        )
        group += 1
    return labels


def traversals(
    labels: list[int | None], window: int, rng: random.Random
) -> dict[str, list[int | None]]:
    local = labels.copy()
    for start in range(0, len(local), window):
        chunk = local[start:start + window]
        rng.shuffle(chunk)
        local[start:start + window] = chunk
    shuffled = labels.copy()
    rng.shuffle(shuffled)
    return {
        "grouped_synthetic": labels,
        "locally_shuffled": local,
        "globally_shuffled": shuffled,
    }


def measure(config: Config, max_runs: list[int]) -> dict:
    if not max_runs or any(run < 1 for run in max_runs):
        raise ValueError("Positive max-run bounds required")
    rng = random.Random(config.seed)
    targets = [
        traversals(sample_partition(config, rng), config.shuffle_window, rng)
        for _ in range(config.samples)
    ]
    results = []
    for order in targets[0]:
        for max_run in max_runs:
            action_counts: list[int] = []
            distances: list[int] = []
            operations: Counter[str] = Counter()
            exact = 0
            for sample in targets:
                labels = sample[order]
                program = encode(labels, max_run)
                exact += execute(program, len(labels), max_run) == canonicalize(
                    labels
                )
                action_counts.append(len(program))
                distances.extend(pointer_distances(program))
                operations.update(step.operation.value for step in program)
            total_nodes = config.nodes * config.samples
            total_actions = sum(action_counts)
            results.append(
                {
                    "order": order,
                    "max_run": max_run,
                    "mean_actions_per_sample": float(np.mean(action_counts)),
                    "p95_actions_per_sample": float(
                        np.percentile(action_counts, 95)
                    ),
                    "nodes_per_action": total_nodes / total_actions,
                    "actions_per_node": total_actions / total_nodes,
                    "exact_roundtrip_rate": exact / config.samples,
                    "operation_counts": dict(operations),
                    "join_distance_p95_nodes": (
                        float(np.percentile(distances, 95))
                        if distances else None
                    ),
                }
            )
    return {
        "status": "representation_only_synthetic_not_a_model_benchmark",
        "config": asdict(config),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", default=10_000, type=int)
    parser.add_argument("--samples", default=10, type=int)
    parser.add_argument("--min-group-size", default=2, type=int)
    parser.add_argument("--max-group-size", default=8, type=int)
    parser.add_argument("--hold-probability", default=0.05, type=float)
    parser.add_argument("--shuffle-window", default=16, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--max-runs", default=[1, 4, 16, 64], nargs="+", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = Config(
        nodes=args.nodes,
        samples=args.samples,
        min_group_size=args.min_group_size,
        max_group_size=args.max_group_size,
        hold_probability=args.hold_probability,
        shuffle_window=args.shuffle_window,
        seed=args.seed,
    )
    output = json.dumps(measure(config, args.max_runs), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
