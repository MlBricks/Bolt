# Local validation (BOLT + BOLT Lite)

- Python compilation: passed.
- Pytest: 8 passed, 5 skipped (CUDA + Triton unavailable). CPU tests use a private reference-only harness, not a public CPU backend.
- Both benchmark variants: exact tested parameter keys and deterministic initialization, reference forward/gradient parity, cached chunk/causality parity, label shifting, greedy generation and serialization.
- Lite: exact common-parameter initialization and D² parameter saving per layer verified; wrong-variant checkpoint loading rejected.
- Actual CUDA/Triton execution, GPU memory and speed remain untested here.
- Release candidate retains version 1.0.0 and the owner-review license placeholder; apply the selected license before publication.

Wheel build passed. SHA-256: `22ad0aef17c62a9993d78ff2b98a92988ba5bc9f6c70f5314ae849cf4f50c808`.
