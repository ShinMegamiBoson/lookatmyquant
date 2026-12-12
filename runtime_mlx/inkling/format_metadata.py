"""Use the canonical module in a full install. Wheels materialize its source link
as _format_metadata.py for installations containing only the MLX package.
"""
try:
    import runtime_cuda.format_metadata as _formats
except ModuleNotFoundError as exc:
    if exc.name not in {"runtime_cuda", "runtime_cuda.format_metadata"}:
        raise
    from . import _format_metadata as _formats


def __getattr__(name):
    return getattr(_formats, name)
