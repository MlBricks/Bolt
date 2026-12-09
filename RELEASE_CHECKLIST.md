# Release checklist

- Confirm license and package name; coordinate `mlbricks` namespace ownership before installing alongside other MLBricks distributions.
- Run `python -m pytest -q` on CUDA/Triton (all five CUDA test cases should run, not skip). Run `python examples/preflight.py --device cuda:0` and `python examples/preflight.py --device cuda:1` on dual T4, repeating each with `--lite`. Verify target GPU/compiler compatibility, FP16 gradients, memory, cache parity and checkpoint load with actual archived weights.
- Test wheel installation in a clean CUDA environment. Validate PyTorch/Triton version pair, record exact versions. BF16 requires separately tested compatible hardware.
- Review README and prior-paper citation. Add fresh V5 evidence only when measured.
- Owner approves publication. Clone repository, copy source tree (not build artifacts), `git add .`, commit and push via authenticated git. Do not overwrite existing namespace files or repository content without review.
- Build `python -m pip install build twine`; `python -m build`; `python -m twine check dist/*`. Publish only after review and name availability check.
