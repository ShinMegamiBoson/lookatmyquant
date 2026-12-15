"""One-shot, buffered generation with compact recall and a single full-context retry."""

from __future__ import annotations

import gc
import json
import os
import re
import time
from collections.abc import Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
from pathlib import Path

from .bounded_kv_config import parse_bounded_kv_config
from .runtime import (
    GenerationResult,
    Runtime,
    detect_format,
    encode_prompt,
    prompt_query_options,
    resolve_path,
)

COMPACT_MODE = "bounded_recall_pq_8k"


def _text_config(path, device):
    fmt = detect_format(path)
    if fmt not in ("opgraph-packed-1", "lamq"):
        raise ValueError("--retry-full-context requires an opgraph-packed-1 or lamq model")
    qwen_cache = os.getenv("LAMQ_Q35_KV", "").strip().lower()
    if device == "mlx" and fmt == "opgraph-packed-1" and qwen_cache not in ("", "fp16", "none"):
        raise ValueError("LAMQ_Q35_KV compression is incompatible with --retry-full-context")
    cfg = json.loads((path / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    family = text.get("model_type") or cfg.get("model_type")
    if family not in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "gemma4", "gemma4_text"):
        raise ValueError("--retry-full-context requires Qwen3.5 or Gemma 4")
    return text


def _available_bytes(device):
    if device == "mlx":
        import mlx.core as mx

        recommended = mx.device_info()["max_recommended_working_set_size"]
        limit = mx.get_memory_limit() if hasattr(mx, "get_memory_limit") else recommended
        return min(recommended, limit) - mx.get_active_memory()
    import torch

    free, total = torch.cuda.mem_get_info(device)
    limit = int(total * torch.cuda.get_per_process_memory_fraction(device))
    return min(limit, free + torch.cuda.memory_reserved(device)) - torch.cuda.memory_allocated(device)


def _skip_reason(config, device, context, chunk):
    limit = config.get("max_position_embeddings") or config.get("model_max_length")
    if not limit or context > limit:
        return f"context limit ({context} positions required, limit {limit or 'unknown'})"

    # Count only layers owning a cache. Leave workspace for prefill and cache growth.
    layers = config["num_hidden_layers"] - (config.get("num_kv_shared_layers") or 0)
    types = config.get("layer_types")
    heads = config["num_key_value_heads"]
    dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    interval = config.get("full_attention_interval") or 1
    overrides = config.get("per_layer_config") or {}
    window = min(context, (config.get("sliding_window") or context) + chunk)
    cells = 0
    for i in range(layers):
        if types and types[i] == "sliding_attention":
            cells += window * heads * dim
        elif (types and types[i] == "full_attention") or (not types and (i + 1) % interval == 0):
            layer = overrides.get(str(i), {})
            width = layer.get("head_dim") or config.get("global_head_dim") or dim
            count = layer.get("num_key_value_heads") or config.get("num_global_key_value_heads") or heads
            cells += context * count * width
    # MLX packs can have float32 activations. CUDA loads these decoders in bfloat16.
    workspace = max(1536 << 20, 4 * min(context, chunk) * context)
    needed = 2 * cells * (4 if device == "mlx" else 2) + workspace
    available = _available_bytes(device)
    if needed > available:
        return f"insufficient memory (estimated {needed >> 20} MiB required, {available >> 20} MiB available)"
    return None


def _cuda_generate(model, tokenizer, ids, progress, *, temp, **options):
    from runtime_cuda import eos_ids, stream_tokens

    stops = eos_ids(model, tokenizer)
    stats, output = {}, []
    finish = "length"
    with closing(stream_tokens(model, ids, temperature=temp, eos_ids=stops, stats_out=stats, **options)) as tokens:
        for token in tokens:
            progress["generated_tokens"] += 1
            if token in stops:
                finish = "stop"
                break
            output.append(token)
    prefill = stats.get("prefill_seconds")
    return GenerationResult(
        text=tokenizer.decode(output, skip_special_tokens=True), token_ids=output,
        prompt_tokens=len(ids), generation_tokens=len(output), finish_reason=finish,
        prompt_tps=len(ids) / prefill if prefill else 0.0,
        generation_tps=stats.get("decode_tokens_per_second") or 0.0, stats=stats,
    )


def _mlx_generate(rt, ids, progress, **options):
    def chunks():
        with closing(rt.stream_tokens(ids, **options)) as stream:
            for chunk in stream:
                progress["generated_tokens"] += len(chunk.token_ids)
                if chunk.finish_reason == "stop":
                    progress["generated_tokens"] += 1
                yield chunk

    return rt._collect(chunks())


@contextmanager
def _attempt(attempts, mode):
    start = time.perf_counter()
    record = {"mode": mode, "generated_tokens": 0, "finish_reason": "error"}
    attempts.append(record)
    try:
        yield record
    finally:
        record["seconds"] = time.perf_counter() - start


def _close_mlx(rt):
    rt.reset_bounded_session()
    if hasattr(rt.model, "close"):
        rt.model.close()
    # The bounded model owns a cache factory bound to itself. This runtime
    # belongs only to this call, so break its last strong reference now.
    rt.model = None
    gc.collect()


def generate_adaptive(
    model: str | Path,
    prompt: str | Sequence[int],
    *,
    device: str = "mlx",
    max_tokens: int = 256,
    chat: bool = True,
    system: str | None = None,
    thinking: bool = False,
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
    prefill_chunk: int | None = None,
    anchor_query_tokens: int | None = None,
    explicit_query_start: int | None = None,
    revision: str | None = None,
    verify: bool = True,
    adapter=None,
    adapter_q8: bool = False,
) -> GenerationResult:
    """Generate with compact recall on MLX or CUDA, buffering until the answer is selected.

    A length stop at max_tokens retries once with the original encoded prompt and
    ordinary attention. A skipped or failed retry returns the compact answer.
    result.stats["retry_full_context"] records elapsed seconds including loading
    and tokens sampled including stop tokens. The result's generation_tokens
    excludes stop tokens. Pass a token sequence to bypass chat formatting.
    """
    mlx = device == "mlx"
    if not mlx and not re.fullmatch(r"cuda(?::[0-9]+)?", device):
        raise ValueError("device must be mlx, cuda, or cuda:N")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if prefill_chunk is not None and (type(prefill_chunk) is not int or prefill_chunk < -1):
        raise ValueError("prefill_chunk must be -1, 0 or a positive integer")
    if mlx and (top_k or seed is not None or revision is not None):
        raise ValueError("--top-k, --seed and --revision require CUDA with --retry-full-context")
    if not mlx and (adapter_q8 or not verify):
        raise ValueError("--adapter-q8 and --no-verify require MLX")

    # Use the compact path's chunk size for both passes by default. An unchunked
    # CUDA prefill can otherwise exhaust memory even when the full cache fits.
    chunk = parse_bounded_kv_config(COMPACT_MODE).prefill_chunk if prefill_chunk in (None, -1) else prefill_chunk
    sampling = {
        "max_tokens": max_tokens, "temp": temp, "top_p": top_p, "top_k": top_k, "seed": seed,
        "prefill_chunk": chunk, "thinking": thinking,
    }
    started = time.perf_counter()
    attempts = []
    with ExitStack() as stack:
        with _attempt(attempts, COMPACT_MODE) as first:
            if mlx:
                path = resolve_path(model)
                config = _text_config(path, device)
                load_options = {"verify": verify, "adapter": adapter, "adapter_q8": adapter_q8}
                rt = Runtime.load(path, global_kv=COMPACT_MODE, **load_options)
                stack.callback(_close_mlx, rt)
                tokenizer = rt.tokenizer
            else:
                from runtime_cuda import open_model

                loaded, tokenizer = stack.enter_context(open_model(
                    model, device=device, global_kv=COMPACT_MODE, revision=revision, adapter=adapter,
                ))
                if loaded.engine != "lamq_torch" or loaded.device == "cpu":
                    raise ValueError("--retry-full-context on CUDA requires a CUDA LAMQ or opgraph model")
                device = loaded.device
                config = _text_config(loaded.path, device)

            if not mlx and isinstance(prompt, str) and not chat:
                ids = list(tokenizer.encode(prompt, add_special_tokens=False))
            else:
                ids = encode_prompt(tokenizer, prompt, chat=chat, system=system, thinking=thinking)
            query = prompt_query_options(tokenizer, ids, prompt, anchor_query_tokens,
                                         chat=chat, system=system, thinking=thinking)
            if explicit_query_start is not None:
                query["explicit_query_start"] = explicit_query_start
            if mlx:
                selected = _mlx_generate(rt, ids.copy(), first, **sampling, **query)
                rt.reset_bounded_session()
            else:
                try:
                    selected = _cuda_generate(loaded, tokenizer, ids.copy(), first, **sampling, **query)
                finally:
                    if loaded.bounded_session is not None:
                        loaded.bounded_session.close_query_graphs()
                        loaded.reset_bounded_session()
            first.update(finish_reason=selected.finish_reason, prompt_tokens=len(ids))
            for key in ("recall_triggered", "recall_tokens"):
                if key in (selected.stats or {}):
                    first[key] = selected.stats[key]

        capped = selected.finish_reason == "length" and selected.generation_tokens == max_tokens
        report = {"attempts": attempts, "reason": "generation_limit" if capped else selected.finish_reason,
                  "fallback": "not_needed"}
        if capped:
            try:
                # Measure remaining memory with weights resident, after releasing recall.
                reason = _skip_reason(config, device, len(ids) + max_tokens - 1, chunk or len(ids))
                if reason:
                    report.update(fallback="skipped", detail=reason)
                else:
                    with _attempt(attempts, "full") as second:
                        second["prompt_tokens"] = len(ids)
                        if mlx:
                            # Bounded MLX replaces attention and cache factories.
                            stack.close()
                            rt = Runtime.load(path, **load_options)
                            stack.callback(_close_mlx, rt)
                            retry = _mlx_generate(rt, ids.copy(), second, **sampling)
                        else:
                            # CUDA hooks detach after each forward pass. Share only
                            # the target weights, never the bounded session.
                            full = replace(loaded, global_kv=None, bounded_cfg=None, bounded_session=None)
                            retry = _cuda_generate(full, tokenizer, ids.copy(), second, **sampling)
                        second["finish_reason"] = retry.finish_reason
                        selected = retry
                    report.update(fallback="used")
            except Exception as error:  # noqa: BLE001 - the compact result survives any backend failure
                # Exception messages can contain decoded prompt or output text.
                report.update(fallback="failed", detail=type(error).__name__)
    report["seconds"] = time.perf_counter() - started
    report["generated_tokens"] = sum(a["generated_tokens"] for a in attempts)
    selected.stats = {**(selected.stats or {}), "retry_full_context": report}
    return selected
