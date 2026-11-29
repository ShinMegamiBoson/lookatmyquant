"""Matrix check for the CUDA Qwen3.5 / Qwen3.8 port against the pack's own decoder, no Mac needed.

For a spread of coded matrices (every input width, every bit width, the LM head's scalar and trellis buckets), the
reference is `compiler_artifact.decode_rotated` (numpy) times `opgraph.codes.hadamard` (an independent rotation), in
float64; the port is `qwen35.PackedLinear` on the GPU, at 1 token row (decode GEMV), 5 (fused packed matmul) and 80 (dense decode + cuBLAS).

    python -m runtime_cuda.test_qwen35 path/to/packed       # or LAMQ_QWEN35_PACK=... pytest runtime_cuda/test_qwen35.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest
import torch

PACK = os.environ.get("LAMQ_QWEN35_PACK")
TOL = 2e-3  # relative to the reference output's largest entry: float16 tables and activations


def _picks(manifest):
    names = list(manifest["matrices"])
    want = ["layers.0.linear_attn.in_proj_qkv", "layers.0.linear_attn.out_proj", "layers.3.self_attn.q_proj",
            "layers.3.self_attn.o_proj", "layers.31.mlp.gate_proj", "layers.63.mlp.down_proj"]
    picks = [next(n for n in names if w in n) for w in want]
    seen = set()  # plus the first matrix holding each bit width not yet covered
    for n in picks:
        seen |= {g["bits"] for g in manifest["matrices"][n]["groups"]}
    for n in names:
        meta = manifest["matrices"][n]
        if meta["kind"] == "grouped" and {g["bits"] for g in meta["groups"]} - seen:
            picks.append(n)
            seen |= {g["bits"] for g in meta["groups"]}
    return picks


def _opgraph_hadamard():
    """`opgraph.codes.hadamard`, the format's own construction, loaded from source: importing the package reads a
    compiler model's config, which a runtime machine does not have."""
    import ast
    import math
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "opgraph" / "codes.py"
    keep = {"_is_prime", "_paley", "_sylvester", "hadamard_factors", "hadamard"}
    tree = ast.parse(src.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    ns = {"math": math, "torch": torch}
    exec(compile(tree, str(src), "exec"), ns)
    assert keep <= set(ns), keep - set(ns)
    return ns["hadamard"]


def check(path):
    from compiler_artifact import decode_rotated, read_artifact
    from runtime_cuda.qwen35 import PackedLinear
    hadamard = _opgraph_hadamard()

    arrays, manifest = read_artifact(path, verify=False)
    head = manifest["matrices"]["lm_head.weight"]["buckets"]
    cases = [(n, manifest["matrices"][n]) for n in _picks(manifest)]
    cases += [(f"lm_head bucket {i}", head[i]["matrix"]) for i in (0, 2, 3, 8)]  # 8-bit and 5-bit scalar, 4- and 2-bit trellis
    worst = 0.0
    for name, meta in cases:
        m, n = meta["shape"]
        w = torch.from_numpy(decode_rotated(arrays, meta)).double() @ (hadamard(n) * torch.from_numpy(
            np.asarray(arrays[meta["signs"]], dtype=np.float64))[None, :])
        lin = PackedLinear(arrays, meta, "cuda")
        bits = sorted({g["bits"] for g in meta["groups"]})
        for t in (1, 5, 80):  # decode GEMV, fused packed matmul, dense decode + cuBLAS
            x = torch.randn(t, n, dtype=torch.float64, generator=torch.Generator().manual_seed(t))
            want = x @ w.T
            got = lin(x.float().cuda()).double().cpu()
            err = ((got - want).abs().max() / want.abs().max()).item()
            worst = max(worst, err)
            print(f"{'ok ' if err < TOL else 'BAD'} {name:52s} {m:6d}x{n:<5d} bits {bits} T={t}: rel err {err:.1e}")
    return worst


def check_parser(path):
    """The serving parser on a hand-written reply, through the pack's own tokenizer: thinking, text, one typed tool
    call, one call to an undeclared tool (dropped). CPU only."""
    from transformers import AutoTokenizer
    from runtime_cuda.qwen35 import OutputParser

    tok = AutoTokenizer.from_pretrained(path)
    c = tok.convert_tokens_to_ids
    ids = {"think": c("<think>"), "/think": c("</think>"), "tool_call": c("<tool_call>"), "/tool_call": c("</tool_call>"),
           "eos": {c("<|im_end|>"), c("<|endoftext|>")}}
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"properties": {
        "path": {"type": "string"}, "limit": {"type": "integer"}}}}}]
    reply = ("Check the file first.\n</think>\n\nReading it.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\n"
             "007.txt\n</parameter>\n<parameter=limit>\n20\n</parameter>\n</function>\n</tool_call>"
             "<tool_call>\n<function=rm>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call><|im_end|>")
    p = OutputParser(tok, ids, tools, thinking=True)
    events = [e for t in tok.encode(reply, add_special_tokens=False) for e in p.feed(t)] + p.close()
    text = lambda kind: "".join(v for k, v in events if k == kind)
    calls = [v for k, v in events if k == "tool"]
    assert text("reasoning") == "Check the file first.\n", repr(text("reasoning"))
    assert text("content") == "Reading it.\n\n", repr(text("content"))
    assert len(calls) == 1 and calls[0]["function"]["name"] == "read_file", calls
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "007.txt", "limit": 20}, calls
    assert p.done and p.finish == "tool_calls"
    print("ok  parser: reasoning, content, typed tool call, undeclared tool dropped")


@pytest.mark.skipif(not PACK, reason="set LAMQ_QWEN35_PACK to a packed folder")
def test_parser():
    check_parser(PACK)


@pytest.mark.skipif(not PACK or not torch.cuda.is_available(), reason="set LAMQ_QWEN35_PACK to a packed folder; needs CUDA")
def test_matrices_match_reference():
    assert check(PACK) < TOL


if __name__ == "__main__":
    worst = check(sys.argv[1] if len(sys.argv) > 1 else PACK)
    print(f"worst rel err {worst:.1e} (tolerance {TOL:.0e})")
    sys.exit(0 if worst < TOL else 1)
