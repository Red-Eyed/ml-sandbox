# Research repository guidance

- Treat language design as an empirical research question. Maintain a clear
  distinction between hypotheses, implementation, representation-only evidence,
  and model-training results.
- Treat the program, serializer, interpreter and neural model as separate
  components. Account for actual model calls separately from instruction count.
- Every dialect needs explicit grammar, a deterministic tokenizer/interpreter,
  domain restrictions, and round-trip/invalid-program tests.
- Keep model, data and training loop independent of individual language rules
  through a small interface. Prefer pure functions, modern Python annotations,
  PEP 8, argparse entrypoints and einops for tensor shape manipulation.
- Prefer comparable metrics in common units: tokens/object, bits/image,
  F1 on the same IoU thresholds, ms/image, and model parameters.
- Run relevant tests before recording results; disclose skipped tests and
  missing dependencies. Never fabricate training outcomes.
- Keep this research self-contained. Do not add private work data, personal
  information, credentials or production project code. Do not publish the repo
  or artifacts without explicit user authorization.

