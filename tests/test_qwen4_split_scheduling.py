"""Keep split inference lazy on decode and bound pending streamed weights on prefill."""
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from runtime_mlx.qwen4 import model as qwen4


@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("tokens", [1, 5])
def test_streamed_evaluation(monkeypatch, training, tokens):
    ids = np.arange(tokens * 3)[::-1].copy().reshape(tokens, 3)
    layer = SimpleNamespace(
        _training_mode=training,
        gu_slot=[-1 if i % 4 else 0 for i in range(ids.size)],
        gu_s_in=None,
        _active_experts=lambda a: np.unique(a).tolist(),
        _run_one_expert=lambda e, x, xr, n: (x + e, x),
    )
    monkeypatch.setattr(qwen4, "_rot_apply_vec", lambda x, *args, **kwargs: x)
    monkeypatch.setattr(qwen4, "_moe_reduce_c", lambda routed, *args: routed)
    real_eval = mx.eval
    waits = []

    def evaluate(*pending):
        waits.append(len(pending))
        real_eval(*pending)

    monkeypatch.setattr(mx, "eval", evaluate)
    x = mx.arange(tokens).astype(mx.float32).reshape(tokens, 1)
    out = qwen4.PackedQwen4MoEMLX._stream_experts(layer, x, mx.array(ids))
    output = out[0] if training else out
    np.testing.assert_array_equal(np.array(output).reshape(ids.shape), ids + np.arange(tokens)[:, None])
    cold = layer.gu_slot.count(-1)
    if training:
        assert waits == [1] * cold
    elif tokens == 1:
        assert not waits
    else:
        assert sum(waits) == cold and max(waits) <= ids.shape[1] and len(waits) < cold
