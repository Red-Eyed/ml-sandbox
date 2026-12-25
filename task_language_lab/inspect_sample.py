"""Save a synthetic sample and each language's exact oracle tokenization."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import DataConfig, generate_sample
from .languages import Grid, LANGUAGES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--height", type=int, default=24)
    parser.add_argument("--max-side", type=int, default=4)
    parser.add_argument("--cell-px", type=int, default=6)
    parser.add_argument("--max-objects", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=Path("sample"))
    args = parser.parse_args()
    config = DataConfig(
        Grid(args.width, args.height, args.max_side),
        args.cell_px, args.max_objects,
    )
    pixels, boxes = generate_sample(config, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    raster = Image.fromarray(np.rint(pixels * 255).astype(np.uint8))
    raster.save(args.output / "input.png")
    annotated = raster.convert("RGB")
    draw = ImageDraw.Draw(annotated)
    for box in boxes:
        draw.rectangle((
            box.x0 * args.cell_px, box.y0 * args.cell_px,
            box.x1 * args.cell_px - 1, box.y1 * args.cell_px - 1,
        ), outline="green", width=1)
    annotated.save(args.output / "ground_truth.png")
    dialects = {}
    for name, factory in LANGUAGES.items():
        language = factory(config.grid)
        ids = language.encode(boxes)
        decoded = language.decode(ids)
        dialects[name] = {
            "tokens": ids, "valid": decoded.valid,
            "decoded_boxes": [asdict(box) for box in decoded.boxes],
        }
    (args.output / "oracle_tokenizations.json").write_text(
        json.dumps({
            "data_config": asdict(config), "seed": args.seed,
            "boxes": [asdict(box) for box in boxes], "languages": dialects,
        }, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
