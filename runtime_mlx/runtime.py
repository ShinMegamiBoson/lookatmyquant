"""High-level Apple Silicon MLX runtime API for LookAtMyQuant models.

Supports all packed formats (`opgraph-packed-1` via `artifact.json`, including
Qwen3.5-4B and Qwen3.8-27B with or without a DSpine drafter, `inkling2-packed`
via `manifest.json` for Inkling-2-Mini 3.9GB–12.8GB with or without a 4-bit
DSpark drafter, `inkling-stacked-mac-v1` for conditional expert streaming,
`turbo4-packed-1` via `manifest.json` for 4-bit speculative
Qwen3.5-4B Turbo4, and `lamq.json` exports such as Gemma 4 E2B) from either a
local directory or a Hugging Face repository ID.

Drop-in `mlx_lm` integration:

    from runtime_mlx import load
    from mlx_lm import generate

    model, tokenizer = load("shinmegamiboson/Qwen3.8-27B-LookAtMyQuant-7.2GB")

Unified runtime with optional speculative decoding and streaming:

    from runtime_mlx import Runtime

    rt = Runtime.load(
        "shinmegamiboson/Qwen3.8-27B-LookAtMyQuant-7.2GB",
        drafter="shinmegamiboson/Qwen3.8-27B-LookAtMyQuant-7.2GB-drafter",
    )
    for chunk in rt.stream("What is 17 times 23? Show the steps.", max_tokens=200):
        print(chunk.text, end="", flush=True)
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .bounded_kv_config import (
    is_bounded_kv_mode,
    parse_bounded_kv_config,
    recall_user_end,
)


def prefill_checkpoints(start, length, checkpoint_prefix, *, turn_end=None):
    """Yield new snapshot positions, keeping at least one token for fresh logits."""
    last = min(length - 1, turn_end) if turn_end is not None else length - 1
    if checkpoint_prefix is not None and start < checkpoint_prefix < last:
        yield checkpoint_prefix
    if start < last:
        yield last


def match_prompt(cache, ids, key, checkpoint_prefix):
    # The disk-backed cache prunes ancestors on store. Give shared headers
    # their own namespace so extending a conversation never drops its header.
    hit = cache.match(ids, model_key=key)
    if checkpoint_prefix is not None and (hit is None or len(hit[0]) < checkpoint_prefix):
        header = cache.match(ids, model_key=key + "|header")
        if header is not None and (hit is None or len(header[0]) > len(hit[0])):
            return header
    return hit


def store_prompt(cache, ids, key, end, state, *, header=None):
    """`header` defaults to any snapshot before the last token; pass it when a turn-end snapshot also ends earlier."""
    header = end < len(ids) - 1 if header is None else header
    cache.store(ids[:end], state, model_key=key + "|header" if header else key)


@dataclass(eq=False)
class _PromptEntry:
    tokens: list[int]
    state: Any
    nbytes: int
    shared: bool


class StatePromptCache:
    """Model-local, byte-bounded snapshots for runtimes with mutable decode state."""

    def __init__(self, max_entries=2, max_bytes=1 << 30):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.clear()

    def clear(self):
        self._owner = None
        self._entries: list[_PromptEntry] = []
        self.nbytes = 0

    def __len__(self):
        return len(self._entries)

    def match(self, ids, owner):
        if self._owner != owner:
            self.clear()
            self._owner = owner
        best = None
        for entry in self._entries:
            tokens = entry.tokens
            if (len(tokens) < len(ids) and (best is None or len(tokens) > len(best.tokens))
                    and ids[:len(tokens)] == tokens):
                best = entry
        if best is None:
            return 0, None
        self._entries.remove(best)
        self._entries.append(best)
        return len(best.tokens), best.state

    def store(self, tokens, nbytes, capture, *, shared=False):
        # Evict before copying. Replacing an extension should leave room for
        # the header even after several consecutive turns on one conversation.
        if self.max_entries <= 0 or nbytes > self.max_bytes:
            return
        for i in reversed(range(len(self._entries))):
            prefix = self._entries[i].tokens
            if self._entries[i].shared and len(tokens) != len(prefix):
                continue
            if tokens[:len(prefix)] == prefix:
                self.nbytes -= self._entries.pop(i).nbytes
        while len(self) >= self.max_entries or self.nbytes + nbytes > self.max_bytes:
            self.nbytes -= self._entries.pop(0).nbytes
        self._entries.append(_PromptEntry(list(tokens), capture(), nbytes, shared))
        self.nbytes += nbytes


class Turbo4PromptCache(StatePromptCache):
    """Turbo4 target and optional one-token-shifted drafter state."""

    def __init__(self, max_entries=2, max_bytes=1 << 30, *, tokenizer=None):
        super().__init__(max_entries, max_bytes)
        self.tokenizer = tokenizer

    def resume(self, engine, ids, sync_mtp):
        variant = getattr(engine, "mtp_variant", None) if sync_mtp else None
        owner = (engine, getattr(engine, "_adapter_revision", None), sync_mtp, variant)
        start, state = self.match(ids, owner)
        if start:
            engine._restore_prompt(state, start, ids[start])
        return start

    @staticmethod
    def chunks(ids, step, start, cache, checkpoint_prefix):
        length = len(ids)
        stops = ()
        if cache is not None:
            # Turbo4's chat template removes the assistant thinking opener
            # when replaying a previous answer. Save through the end of the
            # actual turn. Raw IDs have no template and retain the last-token split.
            turn_end = recall_user_end(ids, cache.tokenizer) + 1 if cache.tokenizer is not None else None
            stops = prefill_checkpoints(start, length, checkpoint_prefix, turn_end=turn_end)
        for limit in (*stops, length):
            while start < limit:
                end = min(start + step, limit)
                yield start, end, end == limit and limit < length
                start = end


@dataclass
class Chunk:
    """One incremental piece of generated output."""

    text: str
    token_ids: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    generation_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    tokens_per_check: float | None = None
    stats: dict[str, Any] | None = None


@dataclass
class GenerationResult:
    """Complete output and timing summary from a single generation call."""

    text: str
    token_ids: list[int]
    prompt_tokens: int
    generation_tokens: int
    prompt_tps: float
    generation_tps: float
    finish_reason: str | None
    tokens_per_check: float | None = None
    stats: dict[str, Any] | None = None


def resolve_path(path_or_repo: str | Path) -> Path:
    """Return a local directory for a filesystem path or Hugging Face repo ID."""
    path = Path(path_or_repo).expanduser()
    if path.exists():
        return path
    from deepseek_v41.bundle import CATALOG
    if str(path_or_repo) in CATALOG or str(path_or_repo) in CATALOG.values():
        from runtime_cuda.downloads import resolve_path as verified_path
        return verified_path(path_or_repo)
    spec = str(path_or_repo)
    if spec.count("/") == 1 and not spec.startswith((".", "/", "~")):
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo_id=spec, ignore_patterns=["README.md", ".gitattributes"]))
    raise FileNotFoundError(f"model path does not exist: {path_or_repo}")


def detect_format(path: str | Path) -> str:
    """Identify the quantization layout inside a local model directory."""
    directory = Path(path)
    if (directory / "artifact.json").exists():
        return "opgraph-packed-1"
    if (directory / "manifest.json").exists():
        manifest = json.loads((directory / "manifest.json").read_text())
        mfmt = str(manifest.get("format", ""))
        from .gemma4 import FORMAT as G4_FORMAT
        from .mistral5 import FORMATS as NANO_FORMATS
        if mfmt == G4_FORMAT and "experts" in manifest:
            return mfmt
        if mfmt in NANO_FORMATS and "variants" not in manifest:
            return mfmt
        from deepseek_v41.codecs import FORMAT
        if mfmt == FORMAT:
            return FORMAT
        if mfmt.startswith("inkling-stacked"):
            return "inkling-stacked-mac-v1"
        if mfmt.startswith("inkling2-packed"):
            return "inkling2-packed"
        if mfmt.startswith("turbo4-packed"):
            return "turbo4-packed-1"
        if mfmt.startswith("qwen4-packed"):
            return "qwen4-packed-1"
        if mfmt in ("qwen4-vision-1", "qwen4-mtp-1", "qwen4-drafter-nvfp4r-1"):
            return mfmt
    if (directory / "split.json").is_file():
        from runtime_cuda.inspection import INKLING_SPLITS

        split = json.loads((directory / "split.json").read_text())
        if split.get("format") in INKLING_SPLITS:
            return "inkling2-packed"
    if (directory / "lamq.json").exists():
        return "lamq"
    raise FileNotFoundError(
        "no artifact.json, manifest.json (inkling2-packed, inkling-stacked-mac-v1, turbo4-packed-1, "
        f"or qwen4-packed-1), split.json (inkling2-split), or lamq.json found in {directory}"
    )


def inspect_model(path_or_repo: str | Path) -> dict[str, Any]:
    """Read model metadata without loading weights into GPU memory."""
    from runtime_cuda.inspection import inspect_pack

    info = inspect_pack(path_or_repo)
    if info is not None:
        # Keep the Python dispatch family stable. manifest_format names the exact layout.
        if info["format"].startswith("qwen4-packed"):
            return {**info, "format": "qwen4-packed-1"}
        return info
    directory = resolve_path(path_or_repo)
    fmt = detect_format(directory)
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    text_cfg = config.get("text_config", config)
    info: dict[str, Any] = {
        "path": str(directory),
        "format": fmt,
        "architectures": config.get("architectures"),
        "model_type": text_cfg.get("model_type") or config.get("model_type"),
        "hidden_size": text_cfg.get("hidden_size"),
        "num_hidden_layers": text_cfg.get("num_hidden_layers"),
        "vocab_size": text_cfg.get("vocab_size"),
    }
    if fmt == "opgraph-packed-1":
        manifest = json.loads((directory / "artifact.json").read_text())
        matrices = manifest.get("matrices", {})
        info["packed_bytes"] = manifest.get("blob_bytes")
        info["matrices"] = len(matrices)
        info["separate_lm_head"] = any(
            name.endswith("lm_head.weight") for name in matrices
        )
    elif fmt == "turbo4-packed-1":
        manifest = json.loads((directory / "manifest.json").read_text())
        info["manifest_format"] = manifest.get("format")
        info["base_model"] = manifest.get("base_model")
        info["bits_per_weight"] = manifest.get("bits_per_weight")
        info["packed_bytes"] = sum(
            f.stat().st_size
            for f in directory.iterdir()
            if f.is_file() and f.name != "README.md"
        )
        info["mtp_drafters"] = sorted(manifest.get("mtp_drafters", {}).keys())
        info["default_mtp_mlx"] = manifest.get("default_mtp_mlx")
        info["default_mtp_cuda"] = manifest.get("default_mtp_cuda")
        info["default_mode_mlx"] = manifest.get("default_mode_mlx")
        info["default_mode_cuda"] = manifest.get("default_mode_cuda")
        info["separate_lm_head"] = True
    else:
        meta = json.loads((directory / "lamq.json").read_text())
        weights = directory / "model.safetensors"
        info["packed_bytes"] = weights.stat().st_size if weights.exists() else None
        info["matrices"] = len(meta.get("matrices", {}))
        info["separate_lm_head"] = text_cfg.get("tie_word_embeddings") is False
    return info


def _with_adapter(pair, adapter, adapter_q8):
    if adapter is not None:
        model, _ = pair
        try:
            from .lora import attach_adapter

            attach_adapter(model, adapter, quantize_q8=adapter_q8)
        except BaseException:
            if hasattr(model, "close"):
                model.close()
            raise
    return pair


def _check_load_format(fmt, global_kv):
    from .gemma4 import FORMAT as G4_FORMAT
    from .mistral5 import FORMATS as NANO_FORMATS
    if fmt == G4_FORMAT:
        raise ValueError("Use runtime_mlx.gemma4.G4RuntimeMLX or the Gemma 4 CLI")
    if fmt in NANO_FORMATS:
        raise ValueError("Mistral 5 Nano requires runtime_mlx.mistral5.load_tier() or the Nano CLI")
    if is_bounded_kv_mode(global_kv) and fmt not in ("opgraph-packed-1", "lamq"):
        raise ValueError("bounded and bounded_recall require opgraph-packed-1 (Qwen3.5) or lamq (Gemma 4) on MLX")


def load(
    path_or_repo: str | Path,
    *,
    verify: bool = True,
    kind: str | None = None,
    fuse: bool | None = None,
    fastpath: bool = True,
    codec: str = "full",
    global_kv: str | None = None,
    router_mode: str | None = None,
    ple_ram_mb: float | None = None,
    ple_table: str | Path | None = None,
    memory_preset: str | None = None,
    cache_mb: float | None = None,
    hot_fraction: float | None = None,
    head_topk: int | None = None,
    prefetch: bool = True,
    cpu_cache_mb: float | None = None,
    cpu_cold_compute: bool = False,
    adapter: str | Path | Sequence[str | Path] | None = None,
    adapter_q8: bool = False,
):
    """Load a LookAtMyQuant model and tokenizer compatible with `mlx_lm`."""
    directory = resolve_path(path_or_repo)
    fmt = detect_format(directory)
    _check_load_format(fmt, global_kv)
    bounded = parse_bounded_kv_config(global_kv)
    from runtime_cuda.inkling.stacked.presets import validate_stacked_options

    validate_stacked_options(
        fmt == "inkling-stacked-mac-v1", mlx=True, memory_preset=memory_preset, cache_mb=cache_mb,
        hot_fraction=hot_fraction, cpu_cache_mb=cpu_cache_mb, cpu_cold_compute=cpu_cold_compute,
        head_topk=head_topk, prefetch=prefetch,
    )
    if fmt in ("qwen4-mtp-1", "qwen4-drafter-nvfp4r-1"):
        raise ValueError("Pass the packed Qwen4 text model as the model and its drafter with --drafter")
    if fmt == "qwen4-vision-1":
        raise ValueError("Pass the packed Qwen4 text model as the model and the vision bundle with --vision")
    if fmt == "opgraph-packed-1":
        from . import fast_q35

        pair = fast_q35.load(directory, kind=kind, verify=verify, fuse=fuse,
                             kv_mode=None if bounded else global_kv)
    elif fmt == "inkling-stacked-mac-v1":
        from .inkling.stacked import load_inkling_stacked
        from .inkling_codec import resolve_codec

        if adapter is not None or adapter_q8:
            raise ValueError("--adapter is unavailable for stacked Inkling")
        if resolve_codec(codec) != "full":
            raise ValueError("--codec latin is unavailable for stacked Inkling")
        if router_mode is not None or ple_ram_mb is not None or ple_table is not None:
            raise ValueError("--router-mode, --ple-ram-mb and --ple-table require a Qwen4 model")
        pair = load_inkling_stacked(
            directory, memory_preset=memory_preset, cache_mb=cache_mb, hot_fraction=hot_fraction,
            head_topk=head_topk, prefetch=prefetch, global_kv_mode=global_kv,
        )
    elif fmt == "inkling2-packed":
        from .inkling import load_inkling

        pair = load_inkling(directory, codec=codec, global_kv_mode=global_kv)
    elif fmt == "turbo4-packed-1":
        from .turbo4 import load_turbo4

        pair = load_turbo4(directory, verify=verify)
    elif fmt == "qwen4-packed-1":
        from .qwen4 import load_qwen4

        pair = load_qwen4(
            directory,
            kv_mode=global_kv if global_kv is not None else os.environ.get("LAMQ_GLOBAL_KV", "bf16"),
            router_mode=router_mode,
            ple_ram_mb=None if ple_ram_mb is None else float(ple_ram_mb),
            ple_table=ple_table,
        )
    else:
        from . import model as lamq_model

        if global_kv and not bounded:
            raise ValueError(f"Unsupported --global-kv {global_kv!r} for lamq. Use a bounded mode or omit the flag.")
        pair = lamq_model.load(directory)
        # Gemma's fused decoder bypasses the projections replaced by LoRA.
        if fastpath and adapter is None:
            model, _ = pair
            tm = getattr(getattr(model, "language_model", model), "model", None)
            layers = getattr(tm, "layers", None)
            if layers and hasattr(layers[0], "per_layer_input_gate"):
                from . import fastpath as lamq_fastpath

                lamq_fastpath.install(model)
    if fmt in ("lamq", "opgraph-packed-1"):
        # mlx-lm's standalone tokenizer loader misses extra end-of-turn IDs in the pack.
        tokenizer = pair[1]
        if hasattr(tokenizer, "eos_token_ids"):
            tokenizer.eos_token_ids = _eos_ids(tokenizer, directory)
    if bounded:
        from .bounded_recall import install_bounded_kv_mlx

        install_bounded_kv_mlx(pair[0], bounded)
    return _with_adapter(pair, adapter, adapter_q8)


def _sync_drafter_adapters(block):
    """Keep opgraph's block verifier on the same projections as single-token decoding."""
    import mlx.core as mx

    from .block_q35 import BlockStage

    class AdapterStage(BlockStage):
        def __call__(self, x, T, stride=None, off0=0, off1=None):
            y = super().__call__(x, T, stride, off0, off1)
            if self.s._lora_pair is None:
                return y
            # The down projection reads two slices of the fused gate/up output.
            rows = x.reshape(T, stride or self.n)
            up = None if off1 is None else rows[:, off1:off1 + self.n]
            return self.s.correct(rows[:, off0:off0 + self.n], y, up)

    def gate_weight(layer):
        if not hasattr(layer, "_factors"):
            return layer.weight
        weight = layer.linear.weight
        for a, b, scale in layer._factors:
            weight = weight + scale * (b.T @ a.T)
        return weight

    # Attention uses stage.block, while the verifier calls its saved stages directly.
    replacements = {}
    for i, stage in enumerate(block.stages):
        if type(stage) is BlockStage and stage.s._lora_pair is not None:
            updated = AdapterStage(stage.s)
            stage.s.block = block.stages[i] = replacements[stage] = updated
    if replacements and hasattr(block, "_copy_wide_geometry"):
        del block._copy_wide_geometry
    for rec in block.recs:
        for key in ("m_in", "m_down", "s_in", "s_out"):
            if rec.get(key) in replacements:
                rec[key] = replacements[rec[key]]
        if rec["linear"]:
            # Dense delta gates are cached as a single matrix in the verifier.
            gates = rec["g"].w_ab
            if not rec["g"].ok:
                m = rec["m"]
                gates = mx.concatenate([gate_weight(m.in_proj_a), gate_weight(m.in_proj_b)])
            rec["w_ab"] = gates.reshape(-1)


def _automaton_model_family(model, fmt: str | None, model_path: Path | None) -> str:
    if fmt == "qwen4-packed-1":
        return "qwen4"
    if fmt == "inkling2-packed":
        return "inkling2"
    model_type = getattr(model, "model_type", None) or getattr(getattr(model, "args", None), "model_type", "")
    if not model_type and model_path and (model_path / "config.json").exists():
        cfg = json.loads((model_path / "config.json").read_text())
        model_type = cfg.get("text_config", cfg).get("model_type") or cfg.get("model_type", "")
    from .automaton_common import qwen_family

    return qwen_family(model_type or ("qwen35" if fmt == "opgraph-packed-1" else ""))


def _eos_ids(tokenizer, directory: Path | None = None) -> set[int]:
    out: set[int] = set()
    ids = getattr(tokenizer, "eos_token_ids", None)
    if isinstance(ids, int):
        out.add(int(ids))
    elif ids:
        out.update(int(x) for x in ids)
    single = getattr(tokenizer, "eos_token_id", None)
    if isinstance(single, int):
        out.add(int(single))
    elif single:
        out.update(int(x) for x in single)
    if directory is not None:
        for name in ("config.json", "generation_config.json"):
            path = directory / name
            if path.is_file():
                config = json.loads(path.read_text())
                ids = config.get("text_config", config).get("eos_token_id")
                out.update([ids] if isinstance(ids, int) else ids or [])
    return out


def _mlx_sampler(temp, top_p, top_k, seed):
    from mlx_lm.sample_utils import make_sampler

    if seed is not None:
        import mlx.core as mx

        mx.random.seed(seed & ((1 << 64) - 1))
    if top_p == 0:
        temp = 0.0
    sampler = make_sampler(temp=temp, top_p=top_p, top_k=top_k)
    if not top_k and not 0 < top_p < 1:
        return sampler

    def sample(logits):
        if 0 < top_p < 1:
            # mlx-lm's nucleus cutoff expects log probabilities, including
            # for adapters that pass the model's unnormalized logits.
            import mlx.core as mx

            logits = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        # mlx-lm rejects k >= vocabulary size. That case keeps every token.
        if top_k >= logits.shape[-1]:
            return make_sampler(temp=temp, top_p=top_p)(logits)
        return sampler(logits)

    return sample


def _unwrap_ids(encoded) -> list[int]:
    if isinstance(encoded, dict) and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    return [int(x) for x in encoded]


def encode_messages(
    tokenizer,
    messages: Sequence[dict[str, str]],
    *,
    thinking: bool = False,
    add_generation_prompt: bool = True,
) -> list[int]:
    """Format chat messages with the tokenizer's chat template into token IDs."""
    tpl = getattr(tokenizer, "chat_template", "") or ""
    if "reasoning_effort" in tpl:
        off_eff = "off" if ("'off'" in tpl and "'none'" not in tpl) else "none"
        encoded = tokenizer.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort="low" if thinking else off_eff,
        )
    else:
        try:
            encoded = tokenizer.apply_chat_template(
                list(messages),
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=thinking,
            )
        except TypeError:
            encoded = tokenizer.apply_chat_template(
                list(messages),
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            )
    if isinstance(encoded, str):
        encoded = tokenizer.encode(encoded)
    return _unwrap_ids(encoded)


def chat_query_start(tokenizer, messages, ids, thinking=False, *, encode_probe=None, allow_single=False):
    """Locate the content of the last user turn using the same template with an empty message."""
    if len(messages) < (1 if allow_single else 2) or messages[-1]["role"] != "user" or not messages[-1].get("content"):
        return None
    empty = [*messages[:-1], {"role": "user", "content": ""}]
    probe = encode_probe(empty) if encode_probe else encode_messages(tokenizer, empty, thinking=thinking)
    start = next((i for i, (a, b) in enumerate(zip(probe, ids)) if a != b), min(len(probe), len(ids)))
    if start == len(ids):
        return None
    start = min(start, recall_user_end(ids, tokenizer) - 1)
    return start if start > 0 else None


def opening_query_options(tokenizer, ids, count, *, messages=None, thinking=False, encode_probe=None):
    """Convert a user-content token count to an absolute, exclusive boundary."""
    if type(count) is not int or count <= 0:
        raise ValueError("The opening question must contain a positive number of tokens")
    skip = 0
    if messages:
        skip = chat_query_start(
            tokenizer, messages, ids, thinking, encode_probe=encode_probe, allow_single=True
        ) or 0
    if skip + count >= recall_user_end(ids, tokenizer):
        raise ValueError("The opening question must leave a document before the end of the user turn")
    return {"explicit_query_end": skip + count, "query_prefix_skip": skip}


def prompt_query_options(tokenizer, ids, prompt, count, *, chat, system, thinking):
    if count is None:
        return {}
    messages = []
    if chat and isinstance(prompt, str) and getattr(tokenizer, "chat_template", None):
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
    return opening_query_options(tokenizer, ids, count, messages=messages, thinking=thinking)


def encode_prompt(
    tokenizer,
    prompt: str | Sequence[int],
    *,
    chat: bool = True,
    system: str | None = None,
    thinking: bool = False,
) -> list[int]:
    """Encode a raw string, chat prompt, or pre-tokenized ID list."""
    if not isinstance(prompt, str):
        return _unwrap_ids(prompt)
    if chat and getattr(tokenizer, "chat_template", None):
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return encode_messages(tokenizer, messages, thinking=thinking)
    return _unwrap_ids(tokenizer.encode(prompt))


class _IncrementalDecoder:
    """Decode emitted token IDs incrementally using mlx_lm's detokenizer when available."""

    def __init__(self, tokenizer, *, stable_text=False):
        self._stable_text = stable_text
        self._tokenizer = tokenizer
        self._detok = getattr(tokenizer, "detokenizer", None)
        self._tokens: list[int] = []
        self._printed = ""
        if self._detok is not None:
            self._detok.reset()

    def push(self, token_ids: Sequence[int]) -> str:
        if not token_ids:
            return ""
        if self._detok is not None:
            parts = []
            for tid in token_ids:
                self._detok.add_token(int(tid))
                seg = self._detok.last_segment
                if seg:
                    parts.append(seg)
            return "".join(parts)
        self._tokens.extend(int(t) for t in token_ids)
        full = self._decode_text()
        if self._stable_text:
            # A byte-level token can end halfway through a UTF-8 character.
            full = full.rstrip("\ufffd")
        delta = full[len(self._printed) :]
        self._printed = full
        return delta

    def _decode_text(self):
        if self._stable_text and hasattr(self._tokenizer, "clean_up_tokenization_spaces"):
            return self._tokenizer.decode(self._tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return self._tokenizer.decode(self._tokens, skip_special_tokens=True)

    def finalize(self) -> str:
        if self._detok is not None:
            self._detok.finalize()
            return self._detok.last_segment or ""
        if self._stable_text and self._tokens:
            return self._decode_text()[len(self._printed):]
        return ""


class Runtime:
    """Stateful LookAtMyQuant inference runtime for plain or speculative generation."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        block=None,
        drafter=None,
        model_path: Path | None = None,
        drafter_path: Path | None = None,
        format_name: str | None = None,
        vision: str | Path | None = None,
        vision_mode: str = "auto",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.block = block
        self.drafter = drafter
        self.model_path = model_path
        self.drafter_path = drafter_path
        self.format = format_name
        self._bounded_cfg = getattr(model, "_bounded_cfg", None)
        self._bounded_session = None
        self.vision = None
        if format_name == "qwen4-packed-1":
            from .vision_common import VisionProjector
            self.vision = VisionProjector(model, vision, vision_mode, "mlx")

    @property
    def vision_stats(self):
        return self.vision.vision_stats if self.vision is not None else {}

    @classmethod
    def load(
        cls,
        model: str | Path,
        *,
        drafter: str | Path | bool | None = None,
        verify: bool = True,
        kind: str | None = None,
        fuse: bool | None = None,
        fastpath: bool = True,
        drafter_dtype: str = "float16",
        drafter_bits: int | None = None,
        drafter_int8: bool = True,
        select: bool = False,
        full_vocab: bool = False,
        codec: str = "full",
        global_kv: str | None = None,
        router_mode: str | None = None,
        ple_ram_mb: float | None = None,
        ple_table: str | Path | None = None,
        memory_preset: str | None = None,
        cache_mb: float | None = None,
        hot_fraction: float | None = None,
        head_topk: int | None = None,
        prefetch: bool = True,
        cpu_cache_mb: float | None = None,
        cpu_cold_compute: bool = False,
        vision: str | Path | None = None,
        vision_mode: str = "auto",
        adapter: str | Path | Sequence[str | Path] | None = None,
        adapter_q8: bool = False,
    ) -> Runtime:
        """Load a quantized model and optional drafter. Qwen4 resolves its vision bundle on first image by default."""
        model_path = resolve_path(model)
        fmt = detect_format(model_path)
        _check_load_format(fmt, global_kv)
        from runtime_cuda.qwen4.codec import (
            QWEN4_MTP_REPO,
            load_qwen4_companion,
            qwen4_drafter_source,
        )

        stacked = {
            "memory_preset": memory_preset, "cache_mb": cache_mb, "hot_fraction": hot_fraction,
            "cpu_cache_mb": cpu_cache_mb, "cpu_cold_compute": cpu_cold_compute, "head_topk": head_topk,
            "prefetch": prefetch,
        }
        if drafter in ("mtp", QWEN4_MTP_REPO) and fmt != "qwen4-packed-1":
            raise ValueError("Native Qwen4 MTP requires a packed Qwen4 text model")
        if fmt != "qwen4-packed-1" and (vision not in (None, "auto") or vision_mode != "auto"):
            raise ValueError("Vision requires a Qwen4 packed text model")
        if fmt == "turbo4-packed-1":
            from runtime_cuda.inkling.stacked.presets import validate_stacked_options

            validate_stacked_options(False, mlx=True, **stacked)
            from .turbo4 import load_turbo4

            if drafter is False:
                drafter = "none"
            mtp_var = str(drafter) if drafter is not None else "auto"
            pair = load_turbo4(model_path, verify=verify, mtp_variant=mtp_var)
            m, tok = _with_adapter(pair, adapter, adapter_q8)
            return cls(
                m,
                tok,
                drafter=m.mtp_variant if m.mtp is not None else None,
                model_path=model_path,
                format_name=fmt,
            )

        if fmt != "qwen4-packed-1" and drafter in (False, "none"):
            drafter = None
        if drafter is not None and fmt not in ("opgraph-packed-1", "inkling2-packed", "inkling-stacked-mac-v1", "qwen4-packed-1"):
            raise ValueError(
                f"speculative drafting requires an opgraph-packed-1, inkling2-packed, inkling-stacked-mac-v1 or qwen4-packed-1 model, got {fmt}"
            )
        # Build the opgraph verifier from the unmodified gates before attaching adapters.
        build_block = fmt == "opgraph-packed-1" and drafter is not None
        m, tok = load(
            model_path,
            verify=verify,
            kind=kind,
            fuse=fuse,
            fastpath=fastpath,
            codec=codec,
            global_kv=global_kv,
            router_mode=router_mode,
            ple_ram_mb=ple_ram_mb,
            ple_table=ple_table,
            **stacked,
            adapter=None if build_block else adapter,
            adapter_q8=adapter_q8,
        )
        if fmt == "qwen4-packed-1":
            from .qwen4 import load_qwen4_drafter_mlx

            try:
                source = qwen4_drafter_source(drafter, m)
                draft, drafter_path = load_qwen4_companion(m, source, resolve_path, load_qwen4_drafter_mlx,
                                                          optional=drafter is None)
            except BaseException:
                m.close()
                raise
            return cls(
                m,
                tok,
                drafter=draft,
                model_path=model_path,
                drafter_path=drafter_path,
                format_name=fmt,
                vision=vision,
                vision_mode=vision_mode,
            )

        if drafter is None:
            return cls(m, tok, model_path=model_path, format_name=fmt, vision=vision, vision_mode=vision_mode)

        if fmt == "inkling-stacked-mac-v1":
            try:
                if not m._fast:
                    raise ValueError("--drafter requires a full-size stacked Inkling model")
                drafter_path = resolve_path(drafter) if isinstance(drafter, (str, Path)) else None
                draft = m.resolve_drafter(drafter_path or drafter)
            except BaseException:
                m.close()
                raise
            return cls(m, tok, drafter=draft, model_path=model_path, drafter_path=drafter_path, format_name=fmt)

        drafter_path = resolve_path(drafter)
        if fmt == "inkling2-packed":
            from .inkling import DSparkDrafterMLX, resolve_drafter_files

            w_path, cfg_path = resolve_drafter_files(
                drafter_path, fallback_config=model_path / "config.json"
            )
            draft = DSparkDrafterMLX(w_path, cfg_path)
            return cls(
                m,
                tok,
                drafter=draft,
                model_path=model_path,
                drafter_path=drafter_path,
                format_name=fmt,
            )

        import mlx.core as mx

        from . import block_q35, draft_vocab_q35, drafter_q35

        blk = block_q35.Block(m, tap_layers=drafter_q35.drafter_taps(drafter_path))
        dtype = (
            getattr(mx, drafter_dtype)
            if isinstance(drafter_dtype, str)
            else drafter_dtype
        )
        draft = drafter_q35.Drafter(
            drafter_path,
            blk,
            dtype=dtype,
            bits=drafter_bits or None,
            select=select,
            int8=drafter_int8,
        )
        if not full_vocab and draft.path is not True:
            draft.proposal_head = draft_vocab_q35.qwen_prefix(blk, tok)
        rt = cls(
            m,
            tok,
            block=blk,
            drafter=draft,
            model_path=model_path,
            drafter_path=drafter_path,
            format_name=fmt,
        )
        if adapter is not None:
            rt.attach_adapter(adapter, quantize_q8=adapter_q8)
        return rt

    def attach_adapter(
        self, adapter: str | Path | Sequence[str | Path], *, quantize_q8: bool = False
    ) -> dict[str, Any]:
        """Replace the active adapter stack without reloading the model."""
        from .lora import attach_adapter

        stats = attach_adapter(self.model, adapter, quantize_q8=quantize_q8)
        self.reset_bounded_session()
        if self.block is not None:
            _sync_drafter_adapters(self.block)
        return stats

    def detach_adapters(self) -> None:
        """Restore the original model projections."""
        from .lora import detach_adapters

        detach_adapters(self.model)
        self.reset_bounded_session()
        if self.block is not None:
            _sync_drafter_adapters(self.block)

    def encode_prompt(
        self,
        prompt: str | Sequence[int],
        *,
        chat: bool = True,
        system: str | None = None,
        thinking: bool = False,
    ) -> list[int]:
        return encode_prompt(
            self.tokenizer,
            prompt,
            chat=chat,
            system=system,
            thinking=thinking,
        )

    def encode_messages(
        self,
        messages: Sequence[dict[str, str]],
        *,
        thinking: bool = False,
    ) -> list[int]:
        return encode_messages(self.tokenizer, messages, thinking=thinking)

    def reset_bounded_session(self):
        self._bounded_session = None

    def _bounded_stream_tokens(self, ids, **kwargs):
        from .bounded_recall import BoundedRecallSessionMLX

        if self._bounded_session is None:
            self._bounded_session = BoundedRecallSessionMLX(self.model, self.tokenizer, self._bounded_cfg)
        return self._bounded_session.stream_answer(ids, **kwargs)

    def _automaton_family(self):
        if self._bounded_cfg is not None:
            raise ValueError("--automaton-profile is incompatible with bounded and bounded_recall")
        if self.format == "turbo4-packed-1":
            return "qwen35"
        if self.format == "inkling-stacked-mac-v1":
            raise ValueError(f"--automaton-profile is unavailable for {self.format}")
        return _automaton_model_family(self.model, self.format, self.model_path)

    def stream_tokens(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 256,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int | None = None,
        mode: str = "linear",
        block_size: int = 8,
        draft_steps: int | None = None,
        use_drafter: bool = True,
        adaptive: bool = True,
        prefill_chunk: int | None = -1,
        max_thinking_tokens: int | None = None,
        automaton_profile: str | None = None,
        thinking: bool | None = None,
        images: Sequence[Any] | None = None,
        explicit_query_start: int | None = None,
        explicit_query_end: int | None = None,
        query_prefix_skip: int = 0,
        prompt_cache=None,
        checkpoint_prefix: int | None = None,
    ) -> Iterator[Chunk]:
        """Stream generated chunks for pre-encoded prompt token IDs."""
        if explicit_query_end is not None and not getattr(self._bounded_cfg, "enable_recall", False):
            raise ValueError("An opening question requires a recall mode")
        active = automaton_profile not in (None, "off", "stock")
        if active:
            if images:
                raise ValueError("--automaton-profile is incompatible with image input")
            if draft_steps is not None or mode != "linear" or block_size != 8 or not adaptive:
                raise ValueError("--automaton-profile is incompatible with speculative decoding options")
            if max_thinking_tokens is not None and max_thinking_tokens < 0:
                raise ValueError("max_thinking_tokens must be nonnegative")
        if type(top_k) is not int or top_k < 0 or not 0 <= top_p <= 1:
            raise ValueError("top_k must be a nonnegative integer and top_p must be in [0, 1]")
        if seed is not None and (type(seed) is not int or not -(1 << 63) <= seed < (1 << 64)):
            raise ValueError("seed must be a 64-bit integer")
        if draft_steps is not None and (self.format != "qwen4-packed-1" or type(draft_steps) is not int or draft_steps < 1):
            raise ValueError("--draft-steps on MLX requires a packed Qwen4 model and a positive integer")
        ids = _unwrap_ids(prompt_ids)
        if not ids:
            raise ValueError("prompt must contain at least one token")
        if max_tokens <= 0:
            return
        if images and self.vision is None:
            raise ValueError("Image input requires a Qwen4 packed text model")

        first_token_in_prefill = active or self._bounded_cfg is not None or self.format in (
            "qwen4-packed-1", "turbo4-packed-1", "inkling-stacked-mac-v1"
        )
        eos = _eos_ids(self.tokenizer, self.model_path if first_token_in_prefill else None)
        native_stream = first_token_in_prefill or self.format == "inkling2-packed"
        drafting = use_drafter and self.drafter is not None and temp == 0.0
        if not native_stream and not drafting:
            for resp in self._mlx_generate(ids, max_tokens, temp, top_p, prefill_chunk, top_k=top_k, seed=seed):
                tid = int(resp.token)
                token_ids = [] if (resp.finish_reason == "stop" and tid in eos) else [tid]
                yield Chunk(
                    text=resp.text,
                    token_ids=token_ids,
                    finish_reason=resp.finish_reason,
                    prompt_tokens=resp.prompt_tokens,
                    generation_tokens=resp.generation_tokens,
                    prompt_tps=resp.prompt_tps,
                    generation_tps=resp.generation_tps,
                )
            return

        visual = {}
        vision_s = 0.0
        if images:
            before_vision = time.perf_counter()
            context = self.model.config.max_position_embeddings
            prepared = self.vision.prepare(ids, images, max_length=context - max_tokens + 1)
            ids = prepared.ids
            visual = self.vision.encode(prepared)
            del prepared
            vision_s = time.perf_counter() - before_vision

        decoder = _IncrementalDecoder(self.tokenizer, stable_text=active)
        # The MLX streaming detokenizer emits Inkling message markers literally.
        # Keep them in the raw token stream, as the server parses these frames.
        special_ids = (set(getattr(self.tokenizer, "all_special_ids", ()))
                       if self.format == "inkling-stacked-mac-v1" else None)
        stats: dict[str, Any] = {}
        emitted_total = 0
        stopped = False
        t_start = time.perf_counter()
        gen = self._token_batches(
            ids, max_tokens=max_tokens, eos_ids=eos, temp=temp, top_p=top_p, top_k=top_k, seed=seed,
            use_drafter=use_drafter, draft_steps=draft_steps, mode=mode, block_size=block_size,
            adaptive=adaptive, max_thinking_tokens=max_thinking_tokens, prefill_chunk=prefill_chunk,
            stats_out=stats, visual=visual, explicit_query_start=explicit_query_start,
            prompt_cache=prompt_cache, checkpoint_prefix=checkpoint_prefix,
            automaton_profile=automaton_profile, thinking=thinking,
            explicit_query_end=explicit_query_end, query_prefix_skip=query_prefix_skip,
        )
        del visual
        if images:
            stats["vision_stats"] = self.vision_stats
        try:
            for raw_chunk in gen:
                kept: list[int] = []
                for tid in raw_chunk:
                    tid = int(tid)
                    if tid in eos or (active and tid == stats.get("stop_token_id")):
                        stopped = True
                        break
                    kept.append(tid)
                emitted_total += len(kept)
                text = decoder.push([tid for tid in kept if tid not in special_ids] if special_ids else kept)
                if kept or text:
                    yield Chunk(text=text, token_ids=kept, prompt_tokens=len(ids), generation_tokens=emitted_total)
                if stopped:
                    break
        finally:
            gen.close()
        tail = decoder.finalize()
        prompt_s = float(stats.get("prompt_s", 0.0))
        if first_token_in_prefill:
            decode_tokens = int(stats.get("decode_tokens", max(0, emitted_total - 1)))
        else:
            prompt_s += float(stats.get("drafter_prompt_s", 0.0))
            decode_tokens = stats.get("tokens", emitted_total)
        rounds_s = float(stats.get("rounds_s", 0.0))
        if rounds_s <= 0.0:
            rounds_s = max(time.perf_counter() - t_start - prompt_s, 1e-9)
        prompt_s += vision_s
        yield Chunk(
            text=tail,
            finish_reason="stop" if stopped else stats.get("finish_reason", "length"),
            prompt_tokens=len(ids),
            generation_tokens=emitted_total,
            prompt_tps=len(ids) / prompt_s if prompt_s > 0 else 0.0,
            generation_tps=decode_tokens / rounds_s if decode_tokens > 0 else 0.0,
            tokens_per_check=stats.get("tokens_per_check"),
            stats=stats,
        )

    def _mlx_generate(self, ids, max_tokens, temp, top_p, prefill_chunk, top_k=0, seed=None):
        from mlx_lm import stream_generate

        options = {}
        if prefill_chunk is not None and prefill_chunk >= 0:
            options["prefill_step_size"] = prefill_chunk or len(ids)
        return stream_generate(self.model, self.tokenizer, ids, max_tokens=max_tokens,
                               sampler=_mlx_sampler(temp, top_p, top_k, seed), **options)

    def _token_batches(
        self, ids, *, max_tokens, temp, top_p, eos_ids, stats_out, prefill_chunk=None,
        top_k=0, seed=None, use_drafter=True, draft_steps=None, mode="linear", block_size=8,
        adaptive=True, max_thinking_tokens=None, visual=None, explicit_query_start=None,
        explicit_query_end=None, query_prefix_skip=0, automaton_profile=None, thinking=None, tools_enabled=False,
        prompt_cache=None, checkpoint_prefix=None,
    ) -> Iterator[list[int]]:
        """Raw IDs, including stop tokens, for streaming, serving and benchmarking."""
        common = {"max_tokens": max_tokens, "temp": temp, "top_p": top_p, "eos_ids": eos_ids, "stats_out": stats_out}
        if prompt_cache is not None and not visual:
            common.update(prompt_cache=prompt_cache, checkpoint_prefix=checkpoint_prefix)
        if automaton_profile not in (None, "off", "stock"):
            from .automaton_common import active_profile

            if visual or explicit_query_start is not None or explicit_query_end is not None or query_prefix_skip:
                raise ValueError("--automaton-profile is incompatible with images or recall options")
            if draft_steps is not None:
                raise ValueError("--automaton-profile is incompatible with --draft-steps")
            family = self._automaton_family()
            profile = active_profile(automaton_profile, family)
            common.update(top_k=top_k, seed=seed, prefill_chunk=prefill_chunk, thinking=thinking,
                          max_thinking_tokens=max_thinking_tokens, tools_enabled=tools_enabled)
            if self.format == "turbo4-packed-1":
                return self.model.stream_profile(self.tokenizer, ids, profile, **common)
            if self.format == "qwen4-packed-1":
                from .qwen4 import stream_qwen4

                return stream_qwen4(self.model, ids, automaton_profile=profile, tokenizer=self.tokenizer, **common)
            if self.format == "inkling2-packed":
                from .inkling import stream_serial

                return stream_serial(self.model, ids, automaton_profile=profile, tokenizer=self.tokenizer, **common)
            from .automaton_mlx import stream_automaton

            return stream_automaton(self.model, self.tokenizer, ids, profile=profile, model_family=family, **common)
        if top_p == 0:
            common["temp"] = temp = 0.
        if self._bounded_cfg is not None:
            return self._bounded_stream_tokens(
                ids, top_k=top_k, seed=seed, prefill_chunk=prefill_chunk, explicit_query_start=explicit_query_start,
                explicit_query_end=explicit_query_end, query_prefix_skip=query_prefix_skip, **common
            )
        drafter = self.drafter if use_drafter else None
        if self.format == "turbo4-packed-1":
            from .turbo4 import stream_turbo4

            return stream_turbo4(self.model, ids, mode=mode, use_drafter=use_drafter and adaptive,
                                 top_k=top_k, seed=seed, **common)
        if self.format == "qwen4-packed-1":
            from .qwen4 import stream_qwen4

            return stream_qwen4(self.model, ids, top_k=top_k, seed=seed, drafter=drafter, draft_steps=draft_steps,
                                prefill_chunk=prefill_chunk, **common, **(visual or {}))
        if self.format == "inkling-stacked-mac-v1":
            from .inkling.stacked import stream_stacked

            return stream_stacked(self.model, ids, top_k=top_k, seed=seed, drafter=drafter, prefill_chunk=prefill_chunk,
                                  max_thinking_tokens=max_thinking_tokens, **common)
        if self.format == "inkling2-packed":
            from .inkling import stream_dspark, stream_serial

            common.update(max_thinking_tokens=max_thinking_tokens, prefill_chunk=prefill_chunk,
                          top_k=top_k, seed=seed)
            if drafter is not None and temp >= 0:
                return stream_dspark(self.model, drafter, ids, adaptive=adaptive, **common)
            return stream_serial(self.model, ids, **common)
        if drafter is not None and temp == 0:
            from .drafter_q35 import stream

            return stream(self.model, self.block, drafter, ids, max_tokens, size=block_size, eos=eos_ids,
                          mode=mode, adaptive=adaptive, stats_out=stats_out)

        def plain_tokens():
            for resp in self._mlx_generate(ids, max_tokens, temp, top_p, prefill_chunk, top_k=top_k, seed=seed):
                if resp.prompt_tps:
                    stats_out["prompt_s"] = resp.prompt_tokens / resp.prompt_tps
                yield [int(resp.token)]

        return plain_tokens()

    def stream(
        self,
        prompt: str | Sequence[int],
        *,
        max_tokens: int = 256,
        chat: bool = True,
        system: str | None = None,
        thinking: bool = False,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int | None = None,
        mode: str = "linear",
        block_size: int = 8,
        draft_steps: int | None = None,
        use_drafter: bool = True,
        adaptive: bool = True,
        prefill_chunk: int | None = -1,
        max_thinking_tokens: int | None = None,
        automaton_profile: str | None = None,
        images: Sequence[Any] | None = None,
        explicit_query_start: int | None = None,
        explicit_query_end: int | None = None,
    ) -> Iterator[Chunk]:
        """Encode a prompt and stream output chunks."""
        if images and isinstance(prompt, str):
            from .vision_common import image_prompt
            prompt = image_prompt(prompt, len(images))
        ids = self.encode_prompt(
            prompt,
            chat=chat,
            system=system,
            thinking=thinking,
        )
        yield from self.stream_tokens(
            ids,
            explicit_query_start=explicit_query_start,
            **prompt_query_options(self.tokenizer, ids, prompt, explicit_query_end,
                                   chat=chat, system=system, thinking=thinking),
            max_tokens=max_tokens,
            temp=temp,
            top_p=top_p,
            top_k=top_k, seed=seed,
            mode=mode,
            block_size=block_size,
            draft_steps=draft_steps,
            use_drafter=use_drafter,
            adaptive=adaptive,
            prefill_chunk=prefill_chunk,
            max_thinking_tokens=max_thinking_tokens,
            automaton_profile=automaton_profile, thinking=thinking,
            images=images,
        )

    def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 256,
        thinking: bool = False,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int | None = None,
        mode: str = "linear",
        block_size: int = 8,
        draft_steps: int | None = None,
        use_drafter: bool = True,
        adaptive: bool = True,
        prefill_chunk: int | None = -1,
        max_thinking_tokens: int | None = None,
        automaton_profile: str | None = None,
        explicit_query_end: int | None = None,
    ) -> Iterator[Chunk]:
        """Encode a chat message list and stream output chunks."""
        ids = self.encode_messages(messages, thinking=thinking)
        options = {}
        if explicit_query_end is not None:
            options = opening_query_options(self.tokenizer, ids, explicit_query_end, messages=messages, thinking=thinking)
        elif self._bounded_cfg is not None:
            options["explicit_query_start"] = chat_query_start(self.tokenizer, messages, ids, thinking)
        yield from self.stream_tokens(
            ids,
            **options,
            max_tokens=max_tokens,
            temp=temp,
            top_p=top_p,
            top_k=top_k, seed=seed,
            mode=mode,
            block_size=block_size,
            draft_steps=draft_steps,
            use_drafter=use_drafter,
            adaptive=adaptive,
            prefill_chunk=prefill_chunk,
            max_thinking_tokens=max_thinking_tokens,
            automaton_profile=automaton_profile, thinking=thinking,
        )

    def _collect(self, chunks: Iterator[Chunk]) -> GenerationResult:
        parts: list[str] = []
        token_ids: list[int] = []
        last: Chunk | None = None
        for chunk in chunks:
            if chunk.text:
                parts.append(chunk.text)
            if chunk.token_ids:
                token_ids.extend(chunk.token_ids)
            last = chunk
        return GenerationResult(
            text="".join(parts),
            token_ids=token_ids,
            prompt_tokens=last.prompt_tokens if last else 0,
            generation_tokens=len(token_ids),
            prompt_tps=last.prompt_tps if last else 0.0,
            generation_tps=last.generation_tps if last else 0.0,
            finish_reason=last.finish_reason if last else None,
            tokens_per_check=last.tokens_per_check if last else None,
            stats=last.stats if last else None,
        )

    def generate(
        self,
        prompt: str | Sequence[int],
        *,
        max_tokens: int = 256,
        chat: bool = True,
        system: str | None = None,
        thinking: bool = False,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int | None = None,
        mode: str = "linear",
        block_size: int = 8,
        draft_steps: int | None = None,
        use_drafter: bool = True,
        adaptive: bool = True,
        prefill_chunk: int | None = -1,
        max_thinking_tokens: int | None = None,
        automaton_profile: str | None = None,
        images: Sequence[Any] | None = None,
        explicit_query_start: int | None = None,
        explicit_query_end: int | None = None,
    ) -> GenerationResult:
        """Generate a complete response for a prompt string or token IDs."""
        return self._collect(
            self.stream(
                prompt,
                max_tokens=max_tokens,
                chat=chat,
                system=system,
                thinking=thinking,
                temp=temp,
                top_p=top_p,
                top_k=top_k, seed=seed,
                mode=mode,
                block_size=block_size,
                draft_steps=draft_steps,
                use_drafter=use_drafter,
                adaptive=adaptive,
                prefill_chunk=prefill_chunk,
                max_thinking_tokens=max_thinking_tokens,
                automaton_profile=automaton_profile,
                images=images,
                explicit_query_start=explicit_query_start,
                explicit_query_end=explicit_query_end,
            )
        )

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int = 256,
        thinking: bool = False,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int | None = None,
        mode: str = "linear",
        block_size: int = 8,
        draft_steps: int | None = None,
        use_drafter: bool = True,
        adaptive: bool = True,
        prefill_chunk: int | None = -1,
        max_thinking_tokens: int | None = None,
        automaton_profile: str | None = None,
        explicit_query_end: int | None = None,
    ) -> GenerationResult:
        """Generate a complete response for a list of chat messages."""
        return self._collect(
            self.stream_chat(
                messages,
                explicit_query_end=explicit_query_end,
                max_tokens=max_tokens,
                thinking=thinking,
                temp=temp,
                top_p=top_p,
                top_k=top_k, seed=seed,
                mode=mode,
                block_size=block_size,
                draft_steps=draft_steps,
                use_drafter=use_drafter,
                adaptive=adaptive,
                prefill_chunk=prefill_chunk,
                max_thinking_tokens=max_thinking_tokens,
                automaton_profile=automaton_profile,
            )
        )
