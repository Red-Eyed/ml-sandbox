# Task Language Lab

A research repository for designing **task-specific languages for autoregressive
models**. The working hypothesis is that many computer-science problems can be
expressed as generating instructions for a deterministic interpreter, and the
choice of language can materially affect learnability, accuracy, and efficiency.

This is a hypothesis to test, not a claim that AR transformers are universally
optimal. Prefer evidence and falsifiable experiments to architectures for their
own sake.

## First experiment: image-to-text-line detection

Given an actual raster image containing synthetic rendered text, predict the
bounding boxes of all its text lines. No text recognition is required.

Three languages implement precisely the same task, using only discrete IDs:

| Language | Example (symbolic) |
|---|---|
| Coordinates | `BOS OPEN 2 1 9 4 CLOSE EOS` |
| Absolute square trace | `BOS OPEN BOX(2,1,3) BOX(5,1,3) BOX(6,1,3) CLOSE EOS` |
| Relative square trace | `BOS OPEN BOX(2,1,3) RIGHT(3) RIGHT(1) CLOSE EOS` |

Here `BOX(x,y,side)` is a **single categorical token**, not three numbers.
The final overlapping square puts the right boundary at x=9 exactly.
`CLOSE` emits the bounding rectangle enclosing the accumulated squares;
`OPEN` starts a new object. Each object is a horizontal text line in v0.

All dialects have one fixed vocabulary, one softmax, and use token CE with
teacher forcing. The shared architecture is a patch CNN + transformer encoder
+ causal cross-attentive transformer decoder. There is no Hungarian matching,
box head, or IoU loss in neural training.

## Reproduce

Representation-only benchmark (NumPy/Pillow):

```sh
python -m task_language_lab.benchmark --samples 1000 --output results/representation.json
python -m unittest discover -s tests -v
python -m task_language_lab.inspect_sample --output results/example
```

Train three actual detectors with the same configuration (PyTorch/einops):

```sh
python -m task_language_lab.train --language all --device cuda --output runs
```

Small CPU smoke experiment:

```sh
python -m task_language_lab.train --language all --device cpu --width 12 --height 8 --max-side 2 --max-objects 2 --epochs 1 --train-samples 32 --val-samples 8 --d-model 32 --batch-size 4 --output runs/smoke
```

Use `--seed`, `--epochs`, `--train-samples`, `--val-samples`,
`--width`, `--height`, `--cell-px`, and the other CLI flags to control
experiments. Repeat across multiple seeds before interpreting differences.

The [example ground truth](results/example/ground_truth.png) and its
[oracle tokenizations](results/example/oracle_tokenizations.json) are generated
from the same input raster; these are **not neural predictions**.

The trainer creates checkpoints, JSON metrics, and example raster images with
ground-truth boxes in green and predictions in red, plus their emitted token
IDs. Each model is evaluated with and without grammar-constrained decoding.

## Initial evidence (representation only)

Measured on 1,000 synthetic layouts, seed 42, 32 × 24 spatial cells, maximum
square side 4 cells, at most 4 objects per image. BOS is given; object OPEN/CLOSE
are counted in steps per object. EOS counts toward steps per image only.

| Dialect | Vocabulary IDs | Mean steps/object | Marginal entropy (bits/token) | Exact round trip |
|---|---:|---:|---:|---:|
| Coordinates | 38 | 6.00 | 4.61 | 100% |
| Absolute trace | 2,755 | 11.47 | 9.84 | 100% |
| Relative trace | 2,759 | 11.47 | 3.47 | 100% |

Source: [results/representation.json](results/representation.json).
Marginal empirical entropy is **not conditional entropy** or model accuracy.
The relative vocabulary includes the whole absolute starting-square vocabulary;
a separate hierarchical start representation is a future experiment.

The exhaustive round-trip and grammar tests, dataset determinism, and metric
tests passed locally. PyTorch/einops were unavailable in the initial executor,
so end-to-end training has not yet been run or validated here. No trained model
performance is claimed. The optional model smoke test checks forward, backward,
and constrained generation when dependencies are available.

## Research framework

- [Language design principles](docs/language-design.md)
- [Detection experiment protocol](docs/text-detection.md)
- [Roadmap and falsifiable hypotheses](docs/roadmap.md)

## Initial limitations

Horizontal grid-aligned text lines only. Synthetic rendered glyph strings are
not a production OCR dataset. All dialects are lossless on that restricted
domain, not on arbitrary pixel-coordinate or rotated boxes. The tokenizer is
deterministic, but model inference can produce invalid or truncated programs.

The shared decoder currently reruns its full prefix on every step. Latency
numbers include that implementation choice and are not predictions for a
KV-cached deployment. Vocabulary-dependent embedding/head parameter counts are
reported, rather than pretending that parameter counts are identical.

No proprietary data, project-specific code, or credentials are included.
