"""Leave the standalone MLX verification programs to their documented CLI entry points.

These modules run at import time and require model paths, generated reference
files, or an output directory. None defines pytest cases.
"""

collect_ignore = [
    "runtime_mlx/test_core.py",
    "runtime_mlx/test_fastpath.py",
    "runtime_mlx/test_tiny.py",
    "runtime_mlx/test_trellis.py",
    "runtime_mlx/test_trellis_gen.py",
]
