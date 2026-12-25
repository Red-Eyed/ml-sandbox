# Designing languages for learnable decision makers

Let a task have input X and solution Y. A language consists of a fixed alphabet
V, a tokenizer from Y to a token sequence, a grammar, and an interpreter from
sequences to Y (or failure). An AR model learns p(t_i | X, t_<i).
A model may also condition on interpreter state if the experiment explicitly
identifies that extra input.

## Criteria

| Dimension | Question | Measurement |
|---|---|---|
| Expressiveness | Can all feasible solutions be expressed? | Coverage of target domain |
| Fidelity | What is lost by tokenization? | Reconstruction metric in task units |
| Compactness | How many sequential decisions? | Mean/P95/P99 steps, steps per object |
| Vocabulary efficiency | Which symbols are needed? | Vocabulary size, utilization, token frequency |
| Predictability | Is the next decision learnable from X and prefix? | Held-out conditional NLL, per structural role |
| Stability | Does a small change cause gratuitous rewriting? | Normalized edit distance under controlled perturbation |
| Error tolerance | Can a bad token be contained or repaired? | Task metric after length/role-controlled substitutions, deletions, insertions |
| Compositionality | Do primitives generalize to unseen combinations? | Held-out compositions and lengths |
| Validity | Can invalid output be excluded? | Raw and grammar-constrained validity, truncation |
| Observability | Is next action grounded in accessible evidence? | Local versus global attention ablation |
| Runtime | Can this be deployed within budget? | Wall time, memory, FLOPs, output-head cost |

Use multiple metrics rather than prematurely weighting them into a single
score. Seek a Pareto frontier of quality, resource usage and simplicity.
A prediction language is not necessarily better just because it is shorter.

## Representation patterns

- Scalar serialization: a compact numerical vocabulary, longer sequences.
- Compound discrete tokens: spatial primitives, bigger vocabulary.
- Relative actions: cheap local decisions with accumulated-error risk.
- Absolute anchors or checkpoints: re-synchronize state after drift.
- Open/close scope: group a variable number of primitives; interpreter emits
  invariant results.
- Pointer: refer to an input item or previously emitted object. This can require
  dynamic masking or a pointer head; do not confuse it with a fixed token-only
  vocabulary.
- Hierarchical programs: choose a region then refine, split or merge.
- Continuous compound tokens: useful alternative but not a pure fixed-vocabulary
  CE model; keep separate from discrete experiments.

## Language as inductive bias

A task's output space constrains the admissible languages. A deterministic
canonical order reduces ambiguity, but unstable tie-breaking can amplify noise.
A language defines which actions appear adjacent in the decoder, what local
evidence each action requires, and whether deterministic operations (union,
geometric fitting, stack manipulation) belong in the interpreter instead of
being predicted.

For each candidate define grammar, semantics, supported domain, tokenization
and interpreter, and identify information that can be lost. Test the
tokenizer independently before training. Explicitly identify non-unique
representations and whether canonicalization or multiple valid sequences are
used.

## Empirical methodology

1. Verify representability, round-trip fidelity, and syntax enforcement.
2. Profile token counts and vocabulary utilization.
3. Use identical train/validation examples and comparable backbone/decoder
   capacity, optimizer, update budget, and seeds.
4. Report parameter differences due to embedding/head vocabulary sizes.
5. Distinguish realized cross-entropy from conditional entropy. Compare bits
   per object/image, and task metrics, not raw per-token CE alone.
6. Compare teacher-forced loss and free-running evaluation; identify exposure
   bias, early EOS, forbidden transitions, and truncation.
7. Separate constrained decoding effects from what the network learned:
   always include unconstrained evaluation.
8. Report training compute and inference time together, with uncertainty
   across seeds. Use equal wall-time/FLOPs experiments in addition to equal
   updates when sequence costs differ.

A language is successful if it produces an empirically better trade-off for
the intended task and deployment, not simply because it is elegant.
