# Partition programs

## Problem

Given an ordered set of input elements, produce a partition into labeled groups
and individually held elements. A group ID is arbitrary; equivalence is defined
by membership and the held subset. The model sees input features and the program
prefix, while ground-truth group IDs are only used to serialize training targets.

This is a generic primitive for grouping, hierarchical structure induction,
clustering and other applications. No application-specific data is required.

## Grammar and interpreter

```text
program     := instruction*
instruction := NEW(n) | JOIN(g,n) | HOLD(n)
```

The state is the input cursor, the number of created groups and membership lists.
The interpreter begins with cursor 0 and no groups.

- NEW(n) creates the next group ID and assigns the next n elements to it.
- JOIN(g,n) appends the next n elements to an existing group g.
- HOLD(n) consumes n elements but preserves each individually; it does not
  create a group containing them.
- Every instruction advances the cursor by n. Require positive n no greater
  than the remaining input or configured maximum run. JOIN targets must
  already exist. Execution finishes exactly when all elements are consumed;
  incomplete and overlong programs are invalid.

The same grammar with maximum run 1 is the unit-action baseline. It is fully
expressive because any next element may begin a group, join a previously
created group or be held. A larger run bound preserves that expressiveness.
Programs may contain nonconsecutive members in a group.

Canonicalization renames groups by first occurrence in the input order. The
serializer scans maximal adjacent runs of the same canonical group or HOLD.
It splits runs only at the maximum length, emitting NEW on first occurrence
and JOIN thereafter. This yields a deterministic representation for each
partition and order.

A singleton NEW group is distinct from HOLD; applications that disallow unary
parents must enforce additional semantics at finalization. The stand-alone
interpreter performs flat partition construction, not recursive tree building.

## Model interface (not implemented yet)

A candidate encoder-decoder predicts one typed instruction at a time.
Potential factorization:

```text
p(op, group, n | X, history)
= p(op | X, history)
  * p(group | op, X, history)       # JOIN only
  * p(n | op, group, X, history)
```

Use action, dynamic-pointer and run-length distributions with legality masks.
Existing group embeddings may serve as pointer keys. A group pointer requires
scoring alternatives, but should not recreate a full pairwise input-affinity
matrix. Compare the actual compute and memory costs of this implementation.

The cursor gives a known alignment to ordered encoder memory even when an
instruction consumes several nodes. Sliding cross-attention can use the
cursor, not the instruction index. Ensure the decoder has enough evidence
for its predicted run length. A bounded decoder history is a separate
approximation; persistent group state can retain older group information.

This is a logical instruction format, not a claim that each instruction
requires exactly one neural invocation. Measure argument dependencies and
implementation details explicitly. Conditional factorization may require
multiple substeps or a joint head.

Once flat grouping is demonstrated, investigate recurrent composition:
embed each created group, carry held elements forward, execute the same model
again, and record the tree edges. Define termination, singleton handling,
stalls and a validity policy before training. Do not confuse this with a
fixed-depth hierarchy or force a premature merge.

## Representation-only experiment

```sh
python -m task_language_lab.partition_benchmark --nodes 10000 --samples 10 --max-runs 1 4 16 64 --output results/partition_representation.json
```

Generate partitions with contiguous synthetic groups of size 2–8 and a 5%
per-item hold probability. Compare the original grouped synthetic order,
shuffling within fixed windows of 16, and a global shuffle on the same
memberships. All parameters are configurable.

The grouped order uses the synthetic construction and is oracle-like: it is
not a proposed feature-only traversal for real inference. The shuffle
conditions illustrate fragmentation of groups; they do not simulate a real
document distribution.

The benchmark measures exact round-trip rate, mean/P95 instruction count,
elements per instruction, operation frequencies and P95 pointer distance
in original input elements. It does not measure task accuracy, conditional
entropy, trained model latency or neural inference speedup.

Results in [partition_representation.json](../results/partition_representation.json)
show that maximum run 16 achieves 3.66, 1.30 and 1.003 elements/instruction in
the grouped, locally shuffled and globally shuffled conditions respectively,
versus 1.0 for unit actions. Every serialization was exact.

## Next experiments

1. Generate or acquire domain-appropriate labeled partitions and compare
   feature-derived traversals (BFS over candidate graphs, Morton or Hilbert
   order, row-major, random). Keep the oracle-like order as an explicitly
   inadmissible upper-bound diagnostic for compression.
2. Compare unit and compound actions using the same train/validation samples,
   encoder, decoder, iteration budgets and multiple seeds. Report conditional
   NLL in bits per original input element, exact partition recovery, pairwise
   F1, held-element F1, invalid program rate and actual inference calls.
3. Measure latency and memory at different input sizes. RLE reduces expected
   sequential steps only when the model learns useful runs; output-head
   scoring and pointer state can dominate.
4. Test error robustness: wrong run lengths shift the cursor for all following
   decisions. Evaluate bounded runs, checkpoints or resynchronization before
   adding more operations to the language.
5. Extend to deeper trees and compare against non-autoregressive baselines.

Hypotheses and experiments must distinguish representation capacity,
learnability, and deployment efficiency.
