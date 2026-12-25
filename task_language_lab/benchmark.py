"""Measure representation properties without training a model."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

import numpy as np

from .data import DataConfig, sample_boxes
from .languages import Grid, LANGUAGES, Token, canonical_order
from .metrics import DetectionCounts


def measure(
    config: DataConfig, samples: int, seed: int
) -> dict[str, dict]:
    result = {}
    # Same target samples for all languages.
    targets = [sample_boxes(config, seed + i) for i in range(samples)]
    for name, factory in LANGUAGES.items():
        language = factory(config.grid)
        counts: Counter[int] = Counter()
        lengths = []
        object_lengths = []
        exact = changed = eligible = 0
        corrupted = DetectionCounts()
        rng = random.Random(seed)
        for boxes in targets:
            ids = language.encode(boxes)
            decoded = language.decode(ids)
            exact += decoded.valid and list(decoded.boxes) == canonical_order(boxes)
            lengths.append(len(ids) - 1)  # BOS is given; EOS is predicted.
            counts.update(ids[1:])
            object_lengths.extend(len(language.encode_box(b)) + 2 for b in boxes)
            positions = [
                i for i, token in enumerate(ids)
                if token >= len(Token)
            ]
            if positions:
                eligible += 1
                i = rng.choice(positions)
                allowed = language.allowed_next(ids[:i])
                candidates = [t for t in allowed if t != ids[i] and t >= len(Token)]
                if candidates:
                    ids[i] = rng.choice(candidates)
                    changed += 1
            corrupted.add(language.decode(ids).boxes, boxes, 0.5)
        total = sum(counts.values())
        result[name] = {
            "vocab_size": language.vocab_size,
            "used_prediction_tokens": len(counts),
            "mean_steps_per_image": float(np.mean(lengths)),
            "p95_steps_per_image": float(np.percentile(lengths, 95)),
            "mean_steps_per_object": (
                float(np.mean(object_lengths)) if object_lengths else 0.0
            ),
            "marginal_token_entropy_bits": -sum(
                n / total * math.log2(n / total) for n in counts.values()
            ),
            "exact_roundtrip_rate": exact / samples,
            "images_eligible_for_corruption": eligible,
            "images_actually_corrupted": changed,
            "perturbed_token_f1_at_0.5": corrupted.metrics()["f1"],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--height", type=int, default=24)
    parser.add_argument("--max-side", type=int, default=4)
    parser.add_argument("--max-objects", type=int, default=4)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")
    config = DataConfig(
        grid=Grid(args.width, args.height, args.max_side),
        max_objects=args.max_objects,
    )
    output = json.dumps(measure(config, args.samples, args.seed), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
