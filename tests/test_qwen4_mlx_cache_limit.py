"""Split Qwen4 caps MLX's buffer cache so long prefills do not keep gigabytes of freed temporaries."""
from contextlib import ExitStack

import pytest

mx = pytest.importorskip("mlx.core")
from runtime_mlx.qwen4 import model as qwen4


@pytest.mark.parametrize(("arg", "env", "split", "expected"), [
    (None, None, True, 512 << 20),
    (None, None, False, None),
    (None, "0", True, 0),
    (None, "-1", True, None),
    (None, "1024", False, 1024 << 20),
    (256, "1024", True, 256 << 20),
    (-1, None, True, None),
])
def test_limit_selection(monkeypatch, arg, env, split, expected):
    if env is None:
        monkeypatch.delenv("LAMQ_MLX_CACHE_MB", raising=False)
    else:
        monkeypatch.setenv("LAMQ_MLX_CACHE_MB", env)
    assert qwen4._mlx_cache_limit(arg, split) == expected


def test_limit_is_restored_on_close():
    before = mx.set_cache_limit(123 << 20)
    try:
        with ExitStack() as opened:
            opened.callback(mx.set_cache_limit, mx.set_cache_limit(qwen4._mlx_cache_limit(64, True)))
            assert mx.set_cache_limit(64 << 20) == 64 << 20
        assert mx.set_cache_limit(123 << 20) == 123 << 20
    finally:
        mx.set_cache_limit(before)
