# Environment files

| File | Use |
|---|---|
| `requirements-benchmark.txt` | Synthetic benchmark, tests, smoke. No third-party packages. |
| `requirements-analysis.txt` | CPU analyses, figures, relaxation audit. |
| `requirements-gpu.txt` | Local Qwen3 / DeepSeek inference. |

The versions are those recorded on the run host.  `torch==2.11.0+cu128` is a
CUDA 12.8 wheel and is not on the default PyPI index; install it from the
PyTorch wheel index.  A different CUDA build may work, but it is not the frozen
environment.

The benchmark release is intentionally dependency-free so that reviewers can
run it in a bare Python container.
