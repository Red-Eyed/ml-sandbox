# Research roadmap

## General research objective

Design and compare executable task languages, not just neural architectures.
A controlled study should pair a serializer and deterministic interpreter with
a shared model and compare alternative instruction sets, orderings and action
granularities using task quality, validity, compute, and wall-clock latency.
Do not assume next-token prediction is optimal on every task.

## Falsifiable hypotheses

1. Square traces reduce conditional uncertainty compared to absolute coordinate
   tokens despite longer sequences. Test NLL per decision role, bits per image,
   free-running F1, and error cases at equal training updates and wall time.
2. Relative traces may improve next-token prediction but propagate geometric
   errors. Test periodic absolute re-anchoring and role-matched perturbation.
3. Spatial primitives may support local cross-attention. Compare global
   cross-attention with attention restricted to prior geometry, including
   a global search path for OPEN/first object.
4. More expressive primitives do not necessarily improve throughput. Compare
   square-plus-shift against scalar coordinates, learned VQ shape vocabularies,
   compound coordinate-pair tokens, and a minimal fixed-width baseline.
5. AR tracing may generalize to unseen object lengths. Train on shorter lines
   and evaluate on longer ones, keeping image distributions controlled.

## Partition language study

6. Run-length instructions reduce decision count relative to unit actions.
   Quantify compression on identical partitions with different orders before
   training; do not assume the shorter program is easier to predict.
7. Canonical spatial traversal can improve compressibility and conditional
   predictability. Compare feature-derived orderings (BFS, Morton, row-major)
   against random and oracle-like grouped orders. Never use labels to order
   model inputs at inference.
8. Factorized operation, group-pointer and run-length heads may provide a
   useful accuracy/latency tradeoff. Compare unit and compound actions with
   the same encoder, data and training budget; record actual model calls,
   conditional loss per original item, free-running partition quality and
   invalid-program rate.
9. Repeat the same partition interpreter and model on parent embeddings to
   construct trees. Test irregular depths, carry-forward, and termination;
   distinguish singleton groups from unchanged elements. Compare recursive
   grouping against flat baselines without introducing artificial tree levels.

## Extensions

- Rotated text, curved text, polygons/masks; compare fit-OBB and union-of-shapes
  interpreter semantics with explicit quantization or error bounds.
- Multiple classes, explicit class tokens and object hierarchy.
- Grammar ablation, deterministic vs random/canonical spatial ordering.
- Relative moves in 2D, scale changes, anchor checkpoints.
- Local attention, encoder memory windowing, and decoder KV caching.
- Non-autoregressive DETR baseline with same encoder.
- Additional domains: document layout/ink-to-DOM with tree edit operations,
  graph construction with graph grammar, pathfinding with direction actions,
  data transformation as programs. Start simple and measure representations
  before committing to a model.

Do not add an untested hypothesis as a verified result. Store configurations,
seeds, metrics and caveats together with each experiment.

