"""Streaming serial generation for packed Inkling-2-Mini on CUDA (counterpart of `runtime_mlx/inkling/generate.py`).

One greedy decode step - embedding, 48 layer visits, LM-head argmax, writing the token back and advancing the
position - is captured once in a CUDA graph and replayed per token. The host reads tokens back every `sync_every`
steps (the MLX runtime's one-step `async_eval` pipeline, generalised), so the GPU never waits on Python.
"""
from __future__ import annotations

import statistics
import time
from typing import TYPE_CHECKING, Any, Iterator, Sequence

import torch
from runtime_mlx.runtime import match_prompt, prefill_checkpoints, store_prompt

if TYPE_CHECKING:
    from .model import Inkling2Cache, Inkling2LoopPacked


class GreedyDecodeGraph:
    """A captured greedy decode step bound to one cache. `tok` holds the input token and receives the output."""

    def __init__(self, model: Inkling2LoopPacked, cache: Inkling2Cache, max_steps: int, blocked: Sequence[int] = ()):
        self.model, self.cache, self.blocked = model, cache, frozenset(int(t) for t in blocked)
        self.cols = cols = model.blocked_columns(self.blocked)  # held: the graph reads this memory
        dev = model.device
        self.tok = torch.zeros(1, dtype=torch.long, device=dev)
        self.out = torch.zeros(max_steps + 1, dtype=torch.long, device=dev)
        self.step = torch.zeros(1, dtype=torch.long, device=dev)
        if cache.uses_two_tier_kv:
            # Two-tier K2V1 uses dynamic host LRU + async copy_stream prefetch, so run eagerly.
            self.graph: torch.cuda.CUDAGraph | None = None
            return
        with torch.cuda.device(dev):
            # Compile on the request cache unless warmup would overwrite a live prefix.
            if cache.seq_len == 0 and int(cache.pos.item()) == 0:
                warmup_cache = cache
            else:
                scratch_cap = model.cfg.sliding_window_size + 2 if any(cache.slot_ring) else min(cache.capacity, 256)
                cells = cache.kv_vram_cells
                scratch_vram = min(cells, scratch_cap - 1) if cells is not None and 0 < cells < cache.capacity else None
                warmup_cache = model.make_cache(
                    scratch_cap, prefill_chunk=1, global_kv_mode=cache.global_kv_mode,
                    kv_vram_cells=scratch_vram, shared_loop_kv=cache.shared_loop_kv,
                    global_kv_plan=cache.global_kv_plan_str,
                )
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    model.argmax(model.decode_step(self.tok, warmup_cache), cols)
            torch.cuda.current_stream().wait_stream(s)
            if warmup_cache is cache:
                cache.reset()
            else:
                del warmup_cache
                torch.cuda.empty_cache()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                nxt = model.argmax(model.decode_step(self.tok, cache), cols)
                self.tok.copy_(nxt)
                self.out.index_copy_(0, self.step, nxt)
                self.step.add_(1)

    def replay(self):
        if self.graph is not None:
            self.graph.replay()
            return
        nxt = self.model.argmax(self.model.decode_step(self.tok, self.cache), self.cols)
        self.tok.copy_(nxt)
        self.out.index_copy_(0, self.step, nxt)
        self.step.add_(1)


def prefill_prompt(model, cache, ids, prompt_cache, checkpoint_prefix=None):
    """Restore a shared prefix, leaving the last token for fresh logits."""
    reused = 0
    if prompt_cache is not None and len(ids) > 1:
        key = (f"{model.packed_dir.resolve()}|kv={cache.global_kv_mode}"
               f"|plan={cache.global_kv_plan_str}|shared={cache.shared_loop_kv}|adapter={cache.adapter_id}")
        hit = match_prompt(prompt_cache, ids, key, checkpoint_prefix)
        if hit is not None:
            saved_toks, snap = hit
            cache.restore_from_snapshot(snap)
            reused = len(saved_toks)
        start = reused
        for end in prefill_checkpoints(start, len(ids), checkpoint_prefix):
            model.prefill(ids[start:end], cache)
            store_prompt(prompt_cache, ids, key, end, cache.snapshot_cpu())
            start = end
        return model.prefill(ids[start:], cache), reused
    return model.prefill(ids[reused:], cache), reused


def stream_serial(
    model: Inkling2LoopPacked,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 256,
    eos_ids: Sequence[int] = (200006,),
    cache: Inkling2Cache | None = None,
    graph: GreedyDecodeGraph | None = None,
    sync_every: int = 8,
    blocked: Sequence[int] = (),
    prompt_cache: Any = None,
    checkpoint_prefix: int | None = None,
    stats_out: dict[str, Any] | None = None,
    automaton_profile: str | None = None,
    tokenizer=None,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
    thinking: bool | None = None,
    tools_enabled: bool = False,
) -> Iterator[list[int]]:
    """Greedy single-token generation; yields lists of new token ids. Pass `cache` and `graph` to reuse a capture.
    Tokens in `blocked` are never generated."""
    eos = {int(x) for x in eos_ids}
    blocked = frozenset(int(t) for t in blocked)
    ids = [int(t) for t in prompt_ids]
    need = len(ids) + max_tokens + sync_every
    if cache is None:
        cache = model.make_cache(max(1024, ((need + 255) // 256) * 256))
    else:
        cache.reset()
    if need > cache.capacity:
        raise ValueError(f"prompt + max_tokens needs {need} positions, cache holds {cache.capacity}")
    controller = None
    if automaton_profile not in (None, "off", "stock"):
        from ..automaton_cuda import _CUDAAutomatonController

        if graph is not None:
            raise ValueError("A greedy graph cannot be used with an automaton profile")
        controller = _CUDAAutomatonController(
            automaton_profile, tokenizer, ids, max_tokens, model_family="inkling2",
            temperature=temp, top_p=top_p, top_k=top_k, seed=seed, thinking=thinking, tools_enabled=tools_enabled,
        )
    elif graph is None or graph.cache is not cache or graph.blocked != blocked:
        graph = GreedyDecodeGraph(model, cache, max_tokens + sync_every, blocked)

    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    t0 = time.perf_counter()
    logits, reused = prefill_prompt(model, cache, ids, prompt_cache, checkpoint_prefix)
    if stats_out is not None:
        stats_out["prompt_cached_tokens"] = reused
    if controller is not None:
        def feed(token):
            with torch.no_grad():
                before = cache.seq_len
                hidden = model.decode_step(torch.tensor([token], device=model.device), cache)
                cache.seq_len = before + 1
                return model.logits(hidden)[-1]

        try:
            yield from controller.stream(cache, logits[-1], feed, stop_ids=eos, blocked=blocked)
        finally:
            if stats_out is not None:
                stats_out.update(mode="serial-automaton", prompt_cached_tokens=reused, automaton=controller.telemetry())
        return
    if blocked:
        logits[-1, sorted(blocked)] = float("-inf")
    first = int(logits[-1].argmax())
    t1 = time.perf_counter()
    yield [first]
    emitted, step_ms = 1, []
    if first not in eos and max_tokens > 1:
        graph.tok.fill_(first)
        graph.step.zero_()
        done = False
        read = 0
        ts = time.perf_counter()
        while not done and emitted < max_tokens:
            n = min(sync_every, max_tokens - emitted)
            for _ in range(n):
                graph.replay()
            new = graph.out[read : read + n].tolist()  # syncs
            now = time.perf_counter()
            step_ms += [(now - ts) * 1e3 / n] * n
            ts = now
            read += n
            out = []
            for t in new:
                out.append(t)
                emitted += 1
                if t in eos:
                    done = True
                    break
            yield out
    t2 = time.perf_counter()
    cache.seq_len = int(cache.pos.item())
    if stats_out is not None:
        decode_s = max(t2 - t1, 1e-9)
        stats_out.update({
            "mode": "serial-cuda-graph",
            "prompt_tokens": len(ids),
            "prompt_cached_tokens": reused,
            "generated_tokens": emitted,
            "prompt_s": round(t1 - t0, 4),
            "prefill_tok_s": round(len(ids) / max(t1 - t0, 1e-9), 1),
            "decode_tok_s": round((emitted - 1) / decode_s, 2) if emitted > 1 else 0.0,
            "median_step_ms": round(statistics.median(step_ms), 2) if step_ms else 0.0,
            "peak_gb": round(torch.cuda.max_memory_allocated(model.device) / 1e9, 3),
        })


def generate_serial(model: Inkling2LoopPacked, prompt_ids: Sequence[int], **kw) -> list[int]:
    return [t for chunk in stream_serial(model, prompt_ids, **kw) for t in chunk]
