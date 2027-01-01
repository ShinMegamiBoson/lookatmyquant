"""Weight-free regression tests for stochastic Inkling DSpark proposal coordinates."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.inkling import model
from runtime_mlx.inkling.drafter import DSparkDrafterMLX
from runtime_mlx.inkling.generate import (
    generate_dspark,
    stream_dspark,
    verify_spec_sample_gpu,
)
from runtime_mlx.inkling.model import PackedLMHead, logits_to_probs, softcap


def _head():
    # The active codec has filtered out vocabulary IDs 1 and 4.
    h = object.__new__(PackedLMHead)
    h._fast = False
    h.cap = None
    h.hidden_size = 6
    h.vocab_size = 8
    h.order_np = np.array([3, 7, 0, 2, 6, 5], dtype=np.int32)
    h.order_mx = mx.array(h.order_np)
    h._vocab_to_ord_np = np.full(8, -1, dtype=np.int32)
    h._vocab_to_ord_np[h.order_np] = np.arange(6)
    h.active_vocab_size = len(h.order_np)
    h.inv_order = mx.array(np.where(h._vocab_to_ord_np < 0, h.active_vocab_size, h._vocab_to_ord_np))
    h._ordered_logits = lambda x: x
    return h


def test_sampler_filters_orders_and_deduplicates():
    h = _head()
    f, mapping = h.get_draft_head_sampler_with_order(temp=0.6, top_k=1, shortlist_ids=[5, -1, 7, 1, 2, 5, 9])
    # Rows 0 and 2 have the highest logits but are not candidates.
    x = mx.array([10.0, 0.0, 9.0, 2.0, 0.0, 4.0])
    tok, col, q = f(x)
    assert mapping.tolist() == [1, 3, 5]
    assert (int(tok), int(col), q.tolist()) == (5, 2, [0.0, 0.0, 1.0])
    default = h.get_draft_head_sampler(temp=0.6, top_k=1)
    tok, col, q = default(x)
    assert (int(tok), int(col), q.size) == (3, 0, 6)
    with pytest.raises(ValueError, match="no active"):
        h.get_draft_head_sampler_with_order(temp=1.0, shortlist_ids=[-1, 1, 4, 8])


@pytest.mark.parametrize("embedded", [True, False])
def test_file_shortlist_cannot_wrap_to_active_tokens(tmp_path, embedded):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "text_config": {"final_logit_softcapping": 30},
        "mtp_config": {
            "hidden_size": 2, "num_hidden_layers": 0, "num_attention_heads": 1, "num_key_value_heads": 1,
            "head_dim": 2, "rms_norm_eps": 1e-6, "rope_theta": 10000, "local_layer_ids": [],
            "sliding_window_size": 4, "block_size": 2, "markov_rank": 1, "target_layer_ids": [0],
        },
    }))
    weights = {key: mx.ones((1,)) for key in (
        "fuse_weight", "mask_embed", "norm.weight", "markov_head.markov_w1.weight",
        "markov_head.rnn_proj.weight", "markov_head.rnn_proj.bias", "markov_head.hidden_out.weight",
        "markov_head.hidden_out.bias", "markov_head.dflare_norm.weight",
    )}
    ids = np.array([2**32 + 5], dtype=np.int64)
    if embedded:
        weights["shortlist_ids"] = mx.array(ids)
    else:
        np.save(tmp_path / "shortlist_freq_32k.npy", ids)
    mtp = tmp_path / "mtp.safetensors"
    mx.save_safetensors(str(mtp), weights)
    drafter = DSparkDrafterMLX(mtp, config)
    with pytest.raises(ValueError, match="no active"):
        generate_dspark(SimpleNamespace(lm_head=_head()), drafter, [0], temp=0.6, sampling_shortlist="empirical")


def test_packed_head_reuses_cache_and_maps_actual_rows():
    h = _head()
    h._fast, h.nb, h.hidden_size, h._draft_cache = True, 2, 2304, {}
    weights = mx.arange(6, dtype=mx.float32)[:, None] * mx.ones((6, 2304))
    h.stage = SimpleNamespace(
        slices=[(0, 3), (3, 6)],
        signs_in=mx.ones((2, 2304)),
        dequant_f16=lambda: weights,
    )
    with patch.object(model, "rht_out_2304_fast", side_effect=lambda x, *args: x):
        for ids in (None, [5, 7, 2, 7], None, [5, 7, 2, 7]):
            f, mapping = h.get_draft_head_sampler_with_order(1.0, top_k=1, max_buckets=1, shortlist_ids=ids)
            tok, col, q = f(mx.ones((2304,)) / 2304)
            assert q.size == 3 and int(col) == 2
            if ids is None:
                assert mapping is None and int(tok) == 0
            else:
                assert mapping.tolist() == [1, 3, 5] and int(tok) == 5
    assert len(h._draft_cache) == 2
    inactive = np.array([5, 7, 2, 7], dtype=np.int64) + 2**32
    with pytest.raises(ValueError, match="no active"):
        h.get_draft_head_sampler_with_order(1.0, shortlist_ids=inactive)


@pytest.mark.parametrize("mapping", [[4, 1, 5], [4, 1, 5, 0, 2, 3], [0, 1, 2], [3]])
@pytest.mark.parametrize("top_k,top_p", [(0, 1.0), (3, 0.85)])
def test_sparse_matches_dense_target_order(mapping, top_k, top_p):
    # Compare both acceptance and the distribution passed to the final categorical.
    # Uniform draws are fixed. The oracle expands proposals only in the test.
    rng = np.random.default_rng(731)
    order = mx.array([8, 5, 3, 4, 0, 6])
    for _ in range(6):
        logits = mx.array(rng.normal(size=(4, 6)).astype("f"))
        q = rng.dirichlet(np.ones(len(mapping)), size=3).astype("f")
        cols = np.array([rng.choice(len(row), p=row) for row in q], dtype=np.int32)
        rows = np.array(mapping)[cols]
        dense = np.zeros((3, 6), dtype="f")
        dense[:, mapping] = q
        u = rng.random(3).astype("f")
        kwargs = {"temp": 0.7, "top_p": top_p, "top_k": top_k}
        p = np.asarray(logits_to_probs(softcap(logits, 3.0), **kwargs))
        matched = 0
        for j, r in enumerate(rows):
            if u[j] * dense[j, r] >= p[j, r]:
                break
            matched += 1
        expected = p[matched] if matched == 3 else np.maximum(p[matched] - dense[matched], 0.0)
        expected = expected / expected.sum()
        with (
            patch.object(mx.random, "uniform", return_value=mx.array(u)),
            patch.object(mx.random, "categorical", side_effect=mx.argmax) as cat,
        ):
            k, tok = verify_spec_sample_gpu(
                logits, order, mx.array(cols), mx.array(q), q_to_target=mx.array(mapping), cap=3.0, **kwargs
            )
            np.testing.assert_allclose(np.exp(np.asarray(cat.call_args.args[0])), expected, atol=2e-6)
            assert int(k) == matched and int(tok) == int(order[int(expected.argmax())])


def test_off_list_rejection_bonus_and_ngram():
    order = mx.array([3, 0, 2, 1])
    # First local column maps to row 3. Force a zero-probability rejection,
    # including at the lower end of the uniform draw interval.
    logits = mx.array([[0.0, 0.0, 9.0, 0.0], [7.0, 1.0, 1.0, 0.0]])
    kw = {"cap": None, "temp": 1.0, "top_k": 1, "q_to_target": mx.array([3, 1])}
    with patch.object(mx.random, "uniform", return_value=mx.zeros((1,))):
        k, tok = verify_spec_sample_gpu(logits, order, mx.array([0]), mx.array([[1.0, 0.0]]), **kw)
        assert (int(k), int(tok)) == (0, 2)
    # N-gram drafts carry target ordinals already, even in a stream using an empirical head.
    k, tok = verify_spec_sample_gpu(logits, order, mx.array([2]), None, **kw)
    assert (int(k), int(tok)) == (1, 3)
    k, tok = verify_spec_sample_gpu(logits[:, ::-1], order, mx.array([1]), mx.array([[0.0, 1.0]]), **kw)
    assert (int(k), int(tok)) == (1, 1)
    with pytest.raises(ValueError, match="per proposal column"):
        verify_spec_sample_gpu(logits, order, mx.array([0]), mx.ones((1, 1)), **kw)


def test_opt_in_and_validation():
    m = SimpleNamespace(lm_head=_head())
    d = SimpleNamespace(block_size=8, target_layer_ids=(0,))
    with pytest.raises(ValueError, match="requires a drafter"):
        generate_dspark(m, d, [0], temp=0.6, sampling_shortlist="empirical")
    for top_p in (0.0, -0.1):
        with pytest.raises(ValueError, match="requires temp"):
            next(stream_dspark(m, d, [0], temp=0.6, top_p=top_p, sampling_shortlist="empirical"))
    with pytest.raises(ValueError, match="sampling_shortlist"):
        next(stream_dspark(m, d, [0], temp=0.6, sampling_shortlist="typo"))


@pytest.mark.parametrize("copy_end,ngram_rounds", [(None, 0), (1, 0), (5, 1)])
def test_stream_uses_mapped_proposals_and_keeps_ordinary_default(copy_end, ngram_rounds):
    # One proposal per block. Only the mapped branch can accept column 1 as target row 5.
    from runtime_mlx.inkling import generate as gen

    h = _head()
    hidden = mx.arange(6, dtype=mx.float32)
    logits = mx.stack([hidden, -hidden])[None, :, :]
    # The generated anchor 3 completes a repeated suffix. Only [5, 3, 5] is fully active.
    prompt = [0] if copy_end is None else [6, 7, 3, 5, 3, copy_end, 6, 7]
    taps = mx.zeros((4, 1))
    cache = SimpleNamespace(seq_len=len(prompt), begin_spec_verify=lambda: None, commit_spec_verify=lambda *args: None)

    def verify(ids, **kwargs):
        return mx.tile(logits, (1, ids.size // 2, 1)), cache, taps

    m = SimpleNamespace(lm_head=h, embed=None, forward_all_ordered_logits=verify)

    def propose(anchor, embed, sample, draft_len):
        tok, col, q = sample(hidden)
        return mx.stack([mx.array(anchor), tok]), col.reshape(1), q[None, :]

    d = SimpleNamespace(
        block_size=2,
        target_layer_ids=(0,),
        shortlist_ids=[5, 7],
        propose_sample_gpu=propose,
        push_context=lambda *a, **kw: None,
        f_rnn=hidden,
        ctx_k=[],
        ctx_v=[],
    )
    with (
        patch.object(gen, "_prefill_prompt", return_value=(logits, cache, taps, 0, 0)),
        patch.object(mx, "device_info", return_value={"max_recommended_working_set_size": 0}),
        patch.object(mx, "set_wired_limit", return_value=0),
    ):
        for option, width in [({}, 6), ({"sampling_shortlist": "empirical"}, 2)]:
            out, stats = generate_dspark(
                m, d, prompt, max_tokens=3, temp=0.6, top_k=1, ngram=copy_end is not None,
                ngram_min_match=3, ngram_max_draft=4, **option,
            )
            assert out == [3, 5, 3]
            assert stats["rounds"] == 1
            assert stats["ngram_rounds"] == ngram_rounds
            assert stats["sampling_shortlist_rows"] == (0 if ngram_rounds else width)
            assert stats["sampling_shortlist"] == option.get("sampling_shortlist", "default")
