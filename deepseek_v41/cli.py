"""DeepSeek commands shared by lamq and python -m runtime_cuda."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from .bundle import is_deepseek, resolve_deepseek_bundle


def _parser(command, cuda):
    parser = argparse.ArgumentParser(
        prog=("python -m runtime_cuda" if cuda else "lamq") + " " + command,
        description="DeepSeek-V4.1-Flash-1214",
    )
    parser.add_argument(
        "model",
        help="DeepSeek release directory, Hugging Face ID or deepseek-v41-69gb, for example",
    )
    parser.add_argument("--revision")
    parser.add_argument("--engram", help="fp8 (default), fp4 or local directory")
    parser.add_argument(
        "--drafter", default="none", help="none, auto, raw, rtr2 or local directory"
    )
    parser.add_argument(
        "--vision", nargs="?", const="auto", help="auto or local directory"
    )
    if command == "download":
        parser.add_argument(
            "--directory",
            type=Path,
            help="write the tier here and companions beside it",
        )
        return parser
    parser.add_argument("--preset", help="memory preset from manifest.json")
    parser.add_argument(
        "--device", default="cuda" if cuda or platform.system() != "Darwin" else "mlx"
    )
    parser.add_argument(
        "--host-ram-cache", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--max-tokens", "-n", type=int, default=8192 if command == "serve" else 512)
    parser.add_argument("--temp", "--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--reasoning-effort",
        type=int,
        default=100,
        help="0 disables thinking, 1–100 sets effort",
    )
    if command == "serve":
        from runtime_mlx.server import DEFAULT_MAX_QUEUE

        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, default=8080)
        parser.add_argument("--model-id")
        parser.add_argument("--context", type=int)
        parser.add_argument("--max-queue", type=int, default=DEFAULT_MAX_QUEUE)
        parser.add_argument("--prompt-cache", type=int, default=2,
                            help="local prompt snapshots to keep in memory (default 2, 0 disables)")
        parser.add_argument("--prompt-cache-gb", type=float, default=1.0,
                            help="memory budget for prompt snapshots in GiB (default 1)")
        parser.add_argument("--no-prefix-cache", action="store_true")
        return parser
    parser.add_argument("text", nargs="?")
    parser.add_argument("-p", "--prompt")
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--image", type=Path, action="append")
    if command == "bench":
        parser.add_argument("--runs", type=int, default=1)
    return parser


def _run(args, command):
    sources = {
        "engram": args.engram,
        "drafter": args.drafter,
        "vision": args.vision,
        "revision": args.revision,
    }
    if command == "download":
        bundle = resolve_deepseek_bundle(
            args.model, local_dir=args.directory, **sources
        )
        print(bundle.directory)
        for path in (bundle.engram_dir, bundle.dspark_dir, bundle.vision_dir):
            if path:
                print(path)
        return 0
    if (
        not 0 <= args.reasoning_effort <= 100
        or getattr(args, "max_queue", 0) < 0
        or args.max_tokens < 1
        or getattr(args, "runs", 1) < 1
    ):
        raise ValueError(
            "Effort must be 0–100, queue size nonnegative and token and run counts positive"
        )
    if not 0 <= args.temp <= 2 or not 0 <= args.top_p <= 1 or args.top_k < 0 or not -(1 << 63) <= args.seed < (1 << 64):
        raise ValueError(
            "Expected temperature in [0, 2], top-p in [0, 1], nonnegative top-k and a 64-bit seed"
        )
    if args.device == "mlx":
        from runtime_mlx.deepseek_v41 import load_deepseek_v41
    elif args.device == "cuda" or (
        args.device.startswith("cuda:") and args.device[5:].isdigit()
    ):
        from runtime_cuda.deepseek_v41 import load_deepseek_v41

        if args.device != "cuda":
            sources["device_map"] = args.device
    else:
        raise ValueError("Use mlx, cuda or cuda:N")
    with load_deepseek_v41(
        args.model, preset=args.preset, host_ram_cache=args.host_ram_cache, **sources
    ) as model:
        if command == "serve":
            from .server import serve

            return serve(model, args)
        prompt = args.prompt or args.text
        if not prompt and command == "bench":
            prompt = "What is 17 times 23?"
        if not prompt or prompt == "-":
            prompt = sys.stdin.read()
        if args.image:
            content = [
                {"type": "image_url", "image_url": {"data": path.read_bytes()}}
                for path in args.image
            ]
            content.append({"type": "text", "text": prompt})
            prompt = [{"role": "user", "content": content}]
        for _ in range(getattr(args, "runs", 1)):
            stats = {}
            chunks = model.stream_generate(
                prompt,
                max_tokens=args.max_tokens,
                raw=args.raw,
                reasoning_effort=args.reasoning_effort,
                temperature=args.temp,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed,
                stats_out=stats,
            )
            if args.json or command == "bench":
                result = "".join(chunks)
                print(
                    json.dumps(dict(text=result, preset=model.preset, **stats)),
                    flush=True,
                )
            else:
                for chunk in chunks:
                    print(chunk, end="", flush=True)
                print()
                print(json.dumps(stats), file=sys.stderr)
    return 0


def dispatch(argv, *, cuda=False):
    """Leave the legacy argument parsers untouched for other model families."""
    if not argv or argv[0] not in (
        "run",
        "generate",
        "download",
        "bench",
        "benchmark",
        "serve",
    ):
        return None
    command = argv[0]
    if command in ("run", "bench", "benchmark", "serve", "generate") or (
        cuda and command == "download"
    ):
        # Match the model, never another argument such as a prompt or adapter.
        args = iter(argv[1:])
        flags = {"--host-ram-cache", "--no-host-ram-cache", "--raw", "--json", "--no-prefix-cache"}
        for arg in args:
            if not arg.startswith("-"):
                if not is_deepseek(arg):
                    return None
                break
            if arg not in flags and "=" not in arg:
                next(args, None)
        else:
            return None
    if command == "benchmark":
        command = "bench"
    parser = _parser(command, cuda)
    args = parser.parse_args(argv[1:])
    try:
        return _run(args, command)
    except (TypeError, ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
