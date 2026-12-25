"""Train and evaluate comparable autoregressive text detectors."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

from einops import rearrange
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence

from .data import DataConfig, generate_sample
from .languages import Box, Grid, LANGUAGES, Language, Token
from .metrics import DetectionCounts
from .model import Detector, ModelConfig


class TextDataset(Dataset):
    def __init__(
        self, config: DataConfig, language: Language,
        count: int, seed: int, split: int
    ) -> None:
        self.config = config
        self.language = language
        self.count = count
        self.seed = seed
        self.split = split

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, list[Box]]:
        # Disjoint deterministic splits irrespective of dataset size.
        image, boxes = generate_sample(
            self.config, (self.seed << 32) + 2 * index + self.split
        )
        return (
            rearrange(torch.from_numpy(image), "h w -> 1 h w"),
            torch.tensor(self.language.encode(boxes), dtype=torch.long),
            boxes,
        )


def collate(
    samples: list[tuple[Tensor, Tensor, list[Box]]]
) -> tuple[Tensor, Tensor, list[list[Box]]]:
    images, tokens, boxes = zip(*samples)
    return (
        torch.stack(images),
        pad_sequence(tokens, batch_first=True, padding_value=Token.PAD),
        list(boxes),
    )


def train_epoch(
    model: Detector, loader: DataLoader, optimizer: torch.optim.Optimizer,
    device: torch.device
) -> float:
    model.train()
    total_loss = 0.0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss(ignore_index=Token.PAD, reduction="sum")
    for images, sequence, _ in loader:
        images, sequence = images.to(device), sequence.to(device)
        targets = sequence[:, 1:]
        count = int((targets != Token.PAD).sum().item())
        logits = model(images, sequence[:, :-1])
        loss_sum = criterion(rearrange(logits, "b t v -> b v t"), targets)
        optimizer.zero_grad(set_to_none=True)
        (loss_sum / count).backward()
        optimizer.step()
        total_loss += loss_sum.item()
        total_tokens += count
    return total_loss / total_tokens


@torch.inference_mode()
def generate(
    model: Detector, images: Tensor, language: Language, max_tokens: int,
    constrained: bool
) -> list[list[int]]:
    """Encode image once; redo the decoder prefix (no KV cache yet)."""
    memory = model.encode(images)
    prefixes = [[int(Token.BOS)] for _ in range(len(images))]
    finished = [False] * len(images)
    for _ in range(max_tokens - 1):
        ids = torch.tensor(prefixes, device=images.device, dtype=torch.long)
        logits = model.decode(ids, memory)[:, -1]
        if constrained:
            masked = torch.full_like(logits, float("-inf"))
            for i, prefix in enumerate(prefixes):
                allowed = language.allowed_next(prefix)
                masked[i, allowed] = logits[i, allowed]
            logits = masked
        next_ids = logits.argmax(dim=-1).tolist()
        for i, token in enumerate(next_ids):
            if finished[i]:
                token = int(Token.PAD)
            prefixes[i].append(token)
            finished[i] = finished[i] or token == Token.EOS
        if all(finished):
            break
    return prefixes


def save_example(
    path: Path, pixels: Tensor, targets: list[Box], predictions: tuple[Box, ...],
    cell_px: int
) -> None:
    image = Image.fromarray(
        np.rint(rearrange(pixels.cpu().numpy(), "1 h w -> h w") * 255)
        .astype(np.uint8)
    ).convert("RGB")
    draw = ImageDraw.Draw(image)
    for boxes, color in ((targets, "green"), (predictions, "red")):
        for box in boxes:
            draw.rectangle(
                (
                    box.x0 * cell_px, box.y0 * cell_px,
                    box.x1 * cell_px - 1, box.y1 * cell_px - 1,
                ),
                outline=color, width=1,
            )
    image.save(path)


@torch.inference_mode()
def teacher_forced_metrics(
    model: Detector, loader: DataLoader, device: torch.device
) -> dict[str, float | None]:
    model.eval()
    nll = 0.0
    token_count = image_count = object_count = 0
    criterion = nn.CrossEntropyLoss(ignore_index=Token.PAD, reduction="sum")
    for images, sequences, boxes in loader:
        images, sequences = images.to(device), sequences.to(device)
        targets = sequences[:, 1:]
        logits = model(images, sequences[:, :-1])
        nll += criterion(
            rearrange(logits, "b t v -> b v t"), targets
        ).item()
        token_count += int((targets != Token.PAD).sum().item())
        image_count += len(images)
        object_count += sum(map(len, boxes))
    bits = nll / math.log(2)
    return {
        "bits_per_token": bits / token_count,
        "bits_per_image": bits / image_count,
        "bits_per_object_including_image_eos": (
            bits / object_count if object_count else None
        ),
    }


@torch.inference_mode()
def evaluate(
    model: Detector, loader: DataLoader, language: Language,
    max_tokens: int, device: torch.device, constrained: bool,
    output: Path, cell_px: int, examples: int,
) -> dict:
    model.eval()
    thresholds = (0.5, 0.75, 0.95)
    counts = {t: DetectionCounts() for t in thresholds}
    valid = exact = total = steps = 0
    seconds = 0.0
    for images, sequences, targets in loader:
        images = images.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        predictions = generate(model, images, language, max_tokens, constrained)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds += time.perf_counter() - start
        for pixels, ids, expected, boxes in zip(
            images, predictions, sequences.tolist(), targets
        ):
            decoded = language.decode(ids)
            valid += decoded.valid
            actual_steps = (
                ids.index(Token.EOS) if Token.EOS in ids else len(ids) - 1
            )
            expected_end = expected.index(Token.EOS)
            exact += decoded.valid and (
                ids[:actual_steps + 1] == expected[:expected_end + 1]
            )
            steps += actual_steps
            for threshold, count in counts.items():
                count.add(decoded.boxes, boxes, threshold)
            if total < examples:
                save_example(
                    output / f"example_{total:03d}.png", pixels,
                    boxes, decoded.boxes, cell_px,
                )
                (output / f"example_{total:03d}.json").write_text(
                    json.dumps({
                        "tokens": ids, "valid": decoded.valid,
                        "targets": [asdict(b) for b in boxes],
                        "predictions": [asdict(b) for b in decoded.boxes],
                    }, indent=2) + "\n"
                )
            total += 1
    return {
        "valid_rate": valid / total,
        "exact_sequence_rate": exact / total,
        "mean_generated_steps": steps / total,
        "mean_batch_amortized_ms_per_image": seconds * 1000 / total,
        "detection": {str(t): count.metrics() for t, count in counts.items()},
    }


def run(args: argparse.Namespace, name: str) -> dict:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    grid = Grid(args.width, args.height, args.max_side)
    config = DataConfig(grid, args.cell_px, args.max_objects)
    language = LANGUAGES[name](grid)
    max_tokens = 2 + args.max_objects * max(6, grid.width + 2)
    model_config = ModelConfig(
        d_model=args.d_model, heads=args.heads,
        encoder_layers=args.encoder_layers, decoder_layers=args.decoder_layers,
        max_tokens=max_tokens,
    )
    model = Detector(grid, config.cell_px, language.vocab_size, model_config)
    model.to(device)
    train_data = TextDataset(config, language, args.train_samples, args.seed, 0)
    test_data = TextDataset(config, language, args.val_samples, args.seed, 1)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=args.workers,
    )
    test_loader = DataLoader(
        test_data, batch_size=args.eval_batch_size, collate_fn=collate,
        num_workers=args.workers,
    )
    output = args.output / name
    output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    history = []
    train_start = time.perf_counter()
    for epoch in range(args.epochs):
        loss = train_epoch(model, train_loader, optimizer, device)
        history.append(loss)
        print(f"{name} epoch={epoch + 1} CE={loss:.4f}", flush=True)
    train_seconds = time.perf_counter() - train_start
    result = {
        "language": name,
        "vocab_size": language.vocab_size,
        "parameters": sum(p.numel() for p in model.parameters()),
        "model": asdict(model_config),
        "data": asdict(config),
        "seed": args.seed,
        "train_samples": args.train_samples,
        "val_samples": args.val_samples,
        "train_loss": history,
        "train_seconds": train_seconds,
        "evaluation": {},
    }
    result["teacher_forced_validation"] = teacher_forced_metrics(
        model, test_loader, device
    )
    for constrained in (False, True):
        mode = "constrained" if constrained else "unconstrained"
        folder = output / mode
        folder.mkdir(exist_ok=True)
        result["evaluation"][mode] = evaluate(
            model, test_loader, language, max_tokens, device, constrained,
            folder, config.cell_px, args.examples,
        )
    torch.save({
        "state_dict": model.state_dict(), "language": name,
        "model_config": asdict(model_config), "data_config": asdict(config),
    }, output / "model.pt")
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=["all", *LANGUAGES], default="all")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--height", type=int, default=24)
    parser.add_argument("--max-side", type=int, default=4)
    parser.add_argument("--cell-px", type=int, default=6)
    parser.add_argument("--max-objects", type=int, default=4)
    parser.add_argument("--train-samples", type=int, default=2048)
    parser.add_argument("--val-samples", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--encoder-layers", type=int, default=1)
    parser.add_argument("--decoder-layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--examples", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if min(
        args.train_samples, args.val_samples, args.epochs, args.batch_size,
        args.eval_batch_size, args.d_model, args.heads,
        args.encoder_layers, args.decoder_layers
    ) <= 0 or args.d_model < 2 or args.d_model % args.heads:
        parser.error("Positive settings required; d-model must be divisible by heads")
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    names = list(LANGUAGES) if args.language == "all" else [args.language]
    results = {name: run(args, name) for name in names}
    (args.output / "comparison.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
