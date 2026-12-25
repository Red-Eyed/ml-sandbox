# Text detection experiment

## Data

Render random strings from ASCII letters and digits on grayscale images. Each
text crop is resized to its exact integer-grid target rectangle. Rectangles
are nonoverlapping, horizontal, variable-width and variable-height with
width >= height. Empty images are included. The generator attempts placement
a bounded number of times; dense samples may contain fewer lines than requested.
Gaussian noise is added. This is deliberately a toy localization benchmark,
not a realistic text-recognition or scene-text dataset.

The default 32 × 24 grid with 6 px/cell gives 192 × 144 pixel images.
Grid resolution, square side, object count, noise and model configuration
are configurable. Training and validation consume disjoint deterministic seed
streams. All languages receive the same images and geometry.

## Grammar and semantics

Every sequence starts with BOS and ends with EOS; PAD is used after completion.

**Coordinates**
```
document := BOS (OPEN number number number number CLOSE)* EOS
```
Numbers are shared categorical IDs; grammar positions define (x0,y0,x1,y1).
This simple baseline uses the same object delimiters as the traces for
controlled comparison. Also test a minimal fixed-width dialect as a future
baseline (no redundant OPEN).

**Absolute tracing**
```
document := BOS (OPEN square+ CLOSE)* EOS
```
One square token represents a valid (x,y,side) in the spatial grid. Enumerate
all valid placements for side lengths 1..max_side. A trace uses equal squares
with monotonically increasing x; neighboring squares must touch or overlap.
CLOSE takes the axis-aligned enclosing rectangle. The final square may overlap
a previous square to represent the endpoint exactly.

**Relative tracing**
```
document := BOS (OPEN square right_shift* CLOSE)* EOS
```
A RIGHT(dx) token translates the last square by dx cells, with 1 <= dx <= side.
The interpreter rejects a trace outside the supported grid. The constrained
grammar masks invalid shifts and coordinates; the unconstrained parser retains
only complete valid objects before the first error. No invalid partial object
is credited.

For v0, all dialects sort target objects by (top, left, bottom, right). Token
geometry is exact within the supported domain by construction. There is no
claim of expressiveness for arbitrary rotations, overlapping text instances,
or curved and variable-width regions yet.

## Metrics

- Oracle reconstruction exact rate; steps per object and image; vocabulary use.
- The optional perturbation experiment changes one value token per eligible
  image to a grammar-allowed alternative, leaving the suffix unchanged.
  Candidate sets and the altered role differ across languages, so its F1 is
  diagnostic, not a fair corruption robustness ranking.
- Teacher-forced CE on non-padding targets.
- Free-running validity, exact sequence match, detection precision/recall/F1
  at IoU >= 0.50, 0.75, 0.95. Match at each threshold with maximum-cardinality
  unique matching; duplicates are false positives.
- Generated steps and batch-amortized wall time/image (default eval batch=1).
  The image encoder is run only once. KV caching is not yet implemented.
- Model parameter count and training seconds.
- Saved per-image visualization and emitted tokens.

Fixed seed is useful for initial debugging, not statistical evidence.
Compare multiple independent seeds and estimate uncertainty. No claim of
mAP: the initial evaluator uses a greedy sequence without confidence ranking.
