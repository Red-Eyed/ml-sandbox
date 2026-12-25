# Research roadmap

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
