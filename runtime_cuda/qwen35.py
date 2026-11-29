"""Qwen3.5 / Qwen3.8 `opgraph-packed-1` packs on NVIDIA GPUs.

The stock `transformers` Qwen3.5 text model, built on the meta device, with every coded matrix swapped for a module
that keeps its codes on the GPU and runs the Inkling trellis kernels (`inkling/gemv.py` for one or two token rows,
`inkling/triton_kernels.py` above that). The Apple Silicon counterpart is `runtime_mlx/fast_q35.py`.

A coded matrix is stored rotated: W = W_rot · R with R = H diag(signs) / sqrt(n), and W_rot's rows are split into row
groups, each its own bit width and 4096-entry table (`compiler_artifact.decode_rotated`). So y = W x is one rotation of
x, then one GEMV per row group, scattered back by the group's row indices. The embedding and LM head are bucketed by
token frequency; each bucket is such a matrix over its own vocabulary rows.

    model, tok = load("path/to/packed")
    python -m runtime_cuda.qwen35 path/to/packed -p "What is 17 times 23?"
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import triton
import triton.language as tl

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compiler_artifact import decode_rotated, read_artifact  # noqa: E402
from runtime_cuda.inkling.formats import rht_in, rht_out  # noqa: E402
from runtime_cuda.inkling.gemv import packed_gemv  # noqa: E402
from runtime_cuda.inkling.triton_kernels import packed_matmul  # noqa: E402

GEMV_MAX_ROWS = 2  # token rows up to which the decode GEMV beats the tensor-core kernel (as packed_modules.py)
DENSE_MIN_ROWS = 64  # from this many token rows, decode the matrix to float16 once and run one cuBLAS matmul
PREFILL_CHUNK = 2048  # prompt tokens per forward when serving


@triton.jit
def _trellis_dense_kernel(C, S, TAB, ROWS, W, R, N, WPR, stride_w,
                          K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """W[ROWS[r], j] = TAB[state(r, j)] * S[r] for one row group: the 12-bit state of column j starts at bit
    (N - 1 - j) * K of row r's little-endian word stream, zeros past its end (compiler_artifact.unpack_trellis)."""
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    rok, jok = r < R, j < N
    bit = (N - 1 - j) * K
    word, off = bit // 32, (bit % 32).to(tl.uint32)
    m = rok[:, None] & jok[None, :]
    base = C + r.to(tl.int64)[:, None] * WPR + word[None, :]
    w0 = tl.load(base, mask=m, other=0).to(tl.uint32, bitcast=True)
    w1 = tl.load(base + 1, mask=m & (word[None, :] + 1 < WPR), other=0).to(tl.uint32, bitcast=True)
    hi = tl.where(off[None, :] > 0, w1 << (32 - off[None, :]), 0)  # a shift by 32 is undefined
    state = (((w0 >> off[None, :]) | hi) & 4095).to(tl.int32)
    v = tl.load(TAB + state, mask=m, other=0.0).to(tl.float32) * tl.load(S + r, mask=rok, other=0.0)[:, None]
    dst = tl.load(ROWS + r, mask=rok, other=0).to(tl.int64)
    tl.store(W + dst[:, None] * stride_w + j[None, :], v.to(tl.float16), mask=m)

# read_artifact maps the blob read-only; every array here is copied to the GPU or a new host tensor at once.
warnings.filterwarnings("ignore", message="The given NumPy array is not writable")


def _gpu(a, device, dtype=None):
    a = np.ascontiguousarray(a)
    if a.dtype == np.uint32:
        a = a.view(np.int32)
    t = torch.from_numpy(a).to(device)
    return t if dtype is None else t.to(dtype)


def _dense(a, meta_dtype):
    t = torch.from_numpy(np.ascontiguousarray(a))
    return t.view(torch.bfloat16) if meta_dtype == "BF16" else t


_SIGNS = {}  # (sign bytes, device) -> one shared tensor: q/k/v, gate/up and qkv/z store identical signs


class PackedLinear(nn.Module):
    """One grouped matrix: rotate the input, one trellis GEMV per row group, scatter rows into the output.

    Matrices that read the same input tensor with the same signs (q/k/v, gate/up, qkv/z) share one rotation: the last
    rotation is kept with a reference to its input, so the identity and version check cannot match a reused address."""

    _memo = None  # (input tensor, its version, signs tensor, rotated input)

    def __init__(self, arrays, meta, device):
        super().__init__()
        self.out_features, self.in_features = meta["shape"]
        n = self.in_features
        raw = np.ascontiguousarray(arrays[meta["signs"]])
        key = (raw.tobytes(), str(device))
        if key not in _SIGNS:
            _SIGNS[key] = _gpu(raw, device, torch.float32)
        self.signs = _SIGNS[key]
        self.groups = []
        for g in meta["groups"]:
            assert g["padded_columns"] == n == g["columns"], g["key"]
            key, rows, k = g["key"], int(g["rows"]), int(g["bits"])
            idx = _gpu(arrays[key + ".rows"], device, torch.int64)
            if g["kind"] == "trellis":
                assert g["state_bits"] == 12 and g["start_state"] == 0, g["key"]
                codes = _gpu(arrays[key + ".codes"], device).reshape(1, rows, -1)
                scales = _gpu(arrays[key + ".scales"], device, torch.float32).reshape(1, rows)
                table = _gpu(arrays[key + ".table"], device, torch.float16).reshape(4096)
                self.groups.append(("trellis", f"rtr{k}", idx, codes, scales, table))
            else:
                # ponytail: scalar groups only appear in the small top buckets of the embedding/LM head (1,024 rows),
                # so they are decoded dense once. A scalar GEMV kernel is only worth it if a pack uses them widely.
                one = {"groups": [g], "shape": [rows, n]}
                local = {**arrays, key + ".rows": np.arange(rows)}
                w = decode_rotated(local, one)
                self.groups.append(("dense", None, idx, torch.from_numpy(w).to(device, torch.float16), None, None))

    def dense(self):
        """The whole matrix (rotated basis) as float16 [out, in]: one launch per row group, rows written in place."""
        n = self.in_features
        w = torch.empty(self.out_features, n, dtype=torch.float16, device=self.signs.device)
        for kind, fmt, idx, a, scales, table in self.groups:
            if kind == "dense":
                w[idx] = a
                continue
            rows = a.shape[1]
            _trellis_dense_kernel[(triton.cdiv(rows, 16), triton.cdiv(n, 256))](
                a, scales, table, idx, w, rows, n, a.shape[2], w.stride(0), K=int(fmt[3:]), BM=16, BN=256)
        return w

    def forward(self, x):
        shape = x.shape
        memo = PackedLinear._memo
        if memo is not None and memo[0] is x and memo[1] == x._version and memo[2] is self.signs:
            x2 = memo[3]
        else:
            x2 = rht_in(x.reshape(-1, self.in_features).float(), self.signs)  # matmul form for prefill (formats.py)
            PackedLinear._memo = (x, x._version, self.signs, x2)
        if x2.shape[0] >= DENSE_MIN_ROWS:
            # Prefill: decoding every weight once per chunk beats re-decoding each tile for every 16 tokens (the
            # fused packed_matmul does). float16 inputs, float32 accumulate and output (Qwen activations can pass
            # the float16 range after the matmul, not before: x2 is Hadamard-rotated, so its outliers are spread).
            y = torch.mm(x2.half(), self.dense().T, out_dtype=torch.float32)
            return y.reshape(*shape[:-1], self.out_features).to(x.dtype)
        y = torch.empty(x2.shape[0], self.out_features, dtype=torch.float32, device=x.device)
        for kind, fmt, idx, a, scales, table in self.groups:
            if kind == "dense":
                y[:, idx] = (x2.half() @ a.T).float()
            elif x2.shape[0] <= GEMV_MAX_ROWS:
                y[:, idx] = packed_gemv(x2, a, scales, fmt, a.shape[1], self.in_features, table)
            else:
                y[:, idx] = packed_matmul(x2, a, scales, fmt, a.shape[1], self.in_features, lut=table)
        return y.reshape(*shape[:-1], self.out_features).to(x.dtype)


class PackedLMHead(nn.Module):
    """Bucketed LM head: each bucket is a PackedLinear over its own vocabulary rows."""

    def __init__(self, arrays, meta, device):
        super().__init__()
        self.vocab = meta["shape"][0]
        self.buckets = nn.ModuleList(PackedLinear(arrays, b["matrix"], device) for b in meta["buckets"])
        self.rows = [_gpu(arrays[b["rows"]], device, torch.int64) for b in meta["buckets"]]

    def forward(self, h):
        x = h.reshape(-1, h.shape[-1])
        out = torch.empty(x.shape[0], self.vocab, dtype=torch.float32, device=h.device)
        for lin, rows in zip(self.buckets, self.rows):
            out[:, rows] = lin(x).float()
        return out.reshape(*h.shape[:-1], self.vocab).to(h.dtype)


class PackedEmbedding(nn.Module):
    """The bucketed embedding decoded once to a float16 table in host memory (2.5 GB for 248,320 x 5120); a lookup
    copies only the requested rows to the GPU."""
    # ponytail: host table, not VRAM, so the KV cache keeps the room. Per-token decode on the GPU if host RAM is short.

    def __init__(self, arrays, meta, device):
        super().__init__()
        vocab, n = meta["shape"]
        self.embedding_dim = n
        self.weight_host = torch.empty(vocab, n, dtype=torch.float16)
        for b in meta["buckets"]:
            m = b["matrix"]
            w_rot = torch.from_numpy(decode_rotated(arrays, m))
            signs = _gpu(arrays[m["signs"]], device, torch.float32)
            rows = torch.from_numpy(np.asarray(arrays[b["rows"]], dtype=np.int64))
            for s in range(0, len(rows), 8192):  # row of W = row of W_rot times R
                part = rht_out(w_rot[s:s + 8192].to(device), signs)
                self.weight_host[rows[s:s + 8192]] = part.half().cpu()
        self.weight_host = self.weight_host.pin_memory() if torch.cuda.is_available() else self.weight_host
        self._dtype = torch.bfloat16

    def forward(self, ids):
        return self.weight_host[ids.cpu()].to(ids.device, non_blocking=True).to(self._dtype)


def _set(root, path, module):
    *parents, last = path.split(".")
    for p in parents:
        root = root[int(p)] if p.isdigit() else getattr(root, p)
    setattr(root, last, module)


def load(path, device="cuda", verify=True):
    """(model, tokenizer) for a packed Qwen3.5 / Qwen3.8 folder or Hugging Face repo ID."""
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

    path = Path(path)
    if not path.exists():
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(str(path)))
    arrays, manifest = read_artifact(path, verify=verify)
    assert manifest["format"] == "opgraph-packed-1", manifest["format"]
    cfg = AutoConfig.from_pretrained(path)
    cfg = getattr(cfg, "text_config", cfg)
    cfg.dtype = torch.bfloat16
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    dense = {name: _dense(arrays[name], manifest["tensors"][name]["dtype"]).to(device, torch.bfloat16)
             for name in manifest["dense"]}
    # A_log, dt_bias and norms keep float32 where the reference model does; transformers casts on assignment.
    missing, unexpected = model.load_state_dict(dense, strict=False, assign=True)
    assert not unexpected, unexpected[:5]
    for name, meta in manifest["matrices"].items():
        at = name.removesuffix(".weight")
        if meta["kind"] == "grouped":
            _set(model, at, PackedLinear(arrays, meta, device))
        elif at == "lm_head":
            model.lm_head = PackedLMHead(arrays, meta, device)
        else:
            _set(model, at, PackedEmbedding(arrays, meta, device))
    coded = {n.removesuffix(".weight") for n in manifest["matrices"]}
    left = [n for n in missing if n.removesuffix(".weight") not in coded]
    assert not left, f"weights the pack does not supply: {left[:5]}"
    # Buffers computed in __init__ (rotary inv_freq) were made on the meta device: rebuild them on the GPU.
    with torch.device(device):
        model.model.rotary_emb = type(model.model.rotary_emb)(config=cfg)
    for name, buf in model.named_buffers():
        assert not buf.is_meta, f"buffer left on meta: {name}"
    model.eval()
    return model, AutoTokenizer.from_pretrained(path)


def is_pack(model) -> bool:
    """True for an opgraph-packed-1 folder or Hugging Face repo (Inkling packs have no artifact.json)."""
    path = Path(model)
    try:
        if not path.exists():
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(str(model), "artifact.json")).parent
        return json.loads((path / "artifact.json").read_text()).get("format") == "opgraph-packed-1"
    except Exception:
        return False


# ----------------------------------------------------------------------------- serving (lamq serve --device cuda)

# Request reasoning efforts (runtime_mlx.server.EFFORTS) onto the template's three levels; none/minimal turn thinking off.
EFFORT_MAP = {"none": None, "minimal": None, "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh"}


class OutputParser:
    """Qwen3.5 output grammar, token by token, into the transport's events:

        <think> ... </think>                                    -> ("reasoning", text)
        plain text                                              -> ("content", text)
        <tool_call><function=NAME><parameter=P>V</parameter>... -> ("tool", openai_tool_call)
        <|im_end|> / <|endoftext|>                              -> end of turn

    A prompt that ends inside `<think>` (thinking on) starts in reasoning. Several tool calls per turn are allowed;
    a call to an undeclared function is dropped. Parameter values are JSON-decoded unless the schema says string."""

    def __init__(self, tok, ids, tools, thinking):
        self.tok, self.I = tok, ids
        self.props = {t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {}
                      for t in tools}
        self.state = "thinking" if thinking else "text"
        self.pending, self.call = [], []
        self.lead = True  # drop the whitespace a segment opens with ("\n\n" after </think>)
        self.done, self.finish, self.calls = False, "stop", 0

    def _flush(self, out, final=False):
        if not self.pending:
            return
        s = self.tok.decode(self.pending, skip_special_tokens=False)
        if s.endswith("�") and not final:  # hold back an incomplete UTF-8 sequence
            return
        self.pending = []
        if self.lead:
            s = s.lstrip()
        if s:
            self.lead = False
            out.append(("reasoning" if self.state == "thinking" else "content", s))

    def _tool(self, out):
        import re
        import uuid

        text = self.tok.decode(self.call, skip_special_tokens=False)
        m = re.search(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", text, re.S)
        if m:
            name, args = m.group(1).strip(), {}
            for p, v in re.findall(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", m.group(2), re.S):
                p = p.strip()
                if (self.props.get(name, {}).get(p) or {}).get("type") != "string":
                    try:
                        v = json.loads(v)
                    except ValueError:
                        pass
                args[p] = v
        else:  # the older Qwen JSON form: {"name": ..., "arguments": {...}}
            try:
                obj = json.loads(text)
                name, args = obj["name"], obj.get("arguments", {})
            except (ValueError, KeyError, TypeError):
                return
        if name not in self.props or not isinstance(args, dict):
            return
        out.append(("tool", {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                             "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}))
        self.calls += 1
        self.finish = "tool_calls"

    def feed(self, t):
        out, I = [], self.I
        if self.done:
            return out
        if t in I["eos"]:
            self._flush(out, final=True)
            self.done = True
        elif self.state == "tool":
            if t == I["/tool_call"]:
                self._tool(out)
                self.state, self.lead = "text", True
            else:
                self.call.append(t)
        elif t in (I["think"], I["/think"], I["tool_call"]):
            self._flush(out, final=True)
            self.state = {I["think"]: "thinking", I["/think"]: "text", I["tool_call"]: "tool"}[t]
            self.lead, self.call = True, []
        else:
            self.pending.append(t)
            self._flush(out)
        return out

    def close(self):
        out = []
        self._flush(out, final=True)
        return out


class Engine:
    """The `runtime_mlx.server` transport's engine contract (`prepare`, `run`, `warmup`, `close`, `args`) for a packed
    Qwen3.5 model: one request at a time, greedy or temperature / top-p sampling.

    Agent CLIs resend the whole conversation each turn, so the engine keeps the cache after the last prompt (and after
    its reply) and feeds only the new tokens when a request extends one of them. The GatedDeltaNet state cannot be
    rolled back, so a request that diverges inside a kept prefix is prefilled from scratch."""
    # ponytail: one cached prefix pair and one request at a time. A prefix-tree of snapshots if several agents share it.

    max_concurrent = 1

    def __init__(self, args):
        import threading

        self.args = args
        self.lock = threading.Lock()
        self.model, self.tokenizer = load(args.model, device=args.device, verify=not getattr(args, "no_verify", False))
        ids = self.tokenizer.convert_tokens_to_ids
        self.ids = {"think": ids("<think>"), "/think": ids("</think>"), "tool_call": ids("<tool_call>"),
                    "/tool_call": ids("</tool_call>"), "eos": {ids("<|im_end|>"), ids("<|endoftext|>")}}
        self.kept = []  # (token ids the cache has consumed, cache), newest first, at most 2

    def close(self):
        pass

    def tokenize(self, content, add_special=False):
        return self.tokenizer.encode(content, add_special_tokens=add_special)

    def _render(self, req):
        from runtime_mlx.server import RequestError, normalize_messages, request_tools

        messages = normalize_messages(req.get("messages"))
        tools, names = request_tools(req)
        template = req.get("chat_template_kwargs") or {}
        effort = req.get("reasoning_effort", template.get("reasoning_effort"))
        if isinstance(effort, dict):
            effort = effort.get("effort")
        effort = self.args.reasoning_effort if effort is None else str(effort).strip().lower()
        if getattr(self.args, "no_thinking", False) or template.get("enable_thinking") is False:
            effort = "none"
        if effort not in EFFORT_MAP:
            raise RequestError(400, "Unknown reasoning effort")
        level = EFFORT_MAP[effort]
        kw = {"enable_thinking": False} if level is None else {"enable_thinking": True, "reasoning_effort": level}
        try:
            text = self.tokenizer.apply_chat_template(messages, tools=tools or None, tokenize=False,
                                                      add_generation_prompt=True, **kw)
        except Exception as error:
            raise RequestError(400, f"chat template error: {error}") from error
        return text, tools, names, level is not None

    def render(self, req):
        return self._render(req)[0]

    def prepare(self, req):
        from runtime_mlx.server import RequestError

        text, tools, names, thinking = self._render(req)
        ids = self.tokenize(text)
        remaining = self.args.context - len(ids)
        if remaining < 1:
            raise RequestError(400, "The request exceeds the available context size", "exceed_context_size_error")
        limit = req.get("max_completion_tokens", req.get("max_tokens")) or self.args.max_tokens
        temperature = req.get("temperature", self.args.temp)
        top_p = req.get("top_p", self.args.top_p)
        if type(limit) is not int or limit < 1:
            raise RequestError(400, "Completion limit must be a positive integer")
        if type(temperature) not in (int, float) or not 0 <= temperature <= 2 or type(top_p) not in (int, float) \
                or not 0 < top_p <= 1:
            raise RequestError(400, "temperature must be in [0, 2] and top_p in (0, 1]")
        return {"ids": ids, "max_tokens": min(limit, remaining), "temperature": float(temperature),
                "top_p": float(top_p), "seed": req.get("seed"), "tools": [t for t in tools if t["function"]["name"] in names],
                "thinking": thinking}

    def _start(self, ids):
        """A cache that has consumed ids[:n] for the longest kept prefix (n < len(ids)), else a fresh one."""
        import copy

        best = max(((len(k), c) for k, c in self.kept if len(k) < len(ids) and ids[:len(k)] == k),
                   key=lambda kc: kc[0], default=(0, None))
        return best[0], (copy.deepcopy(best[1]) if best[1] is not None else None)

    def run(self, job, emit, gone):
        import copy

        from runtime_mlx.server import ClientGone

        parser = OutputParser(self.tokenizer, self.ids, job["tools"], job["thinking"])
        ids, dev = job["ids"], self.args.device
        gen = torch.Generator(device=dev)
        if job["seed"] is not None:
            gen.manual_seed(job["seed"] % (1 << 63))
        count = cached = 0
        with self.lock, torch.no_grad():
            if gone():
                raise ClientGone()
            cached, cache = self._start(ids)
            # Chunked prefill: a 30k-token agent prompt in one pass holds several GB of MLP activations. The cache
            # carries the GatedDeltaNet and conv state across chunks (transformers passes it as initial_state).
            for s in range(cached, len(ids), PREFILL_CHUNK):
                if gone():
                    raise ClientGone()
                out = self.model(input_ids=torch.tensor([ids[s:s + PREFILL_CHUNK]], device=dev), past_key_values=cache,
                                 use_cache=True, logits_to_keep=1)  # last position only: all of them is 1 GB per 1k tokens
                cache = out.past_key_values
            fed = list(ids)
            self.kept = [(list(ids), copy.deepcopy(cache))]
            logits = out.logits[0, -1].float()
            while count < job["max_tokens"]:
                if gone():
                    raise ClientGone()
                if job["temperature"] == 0:
                    token = int(logits.argmax())
                else:
                    probs = torch.softmax(logits / job["temperature"], -1)
                    if job["top_p"] < 1:
                        p, i = probs.sort(descending=True)
                        p[(p.cumsum(-1) - p) > job["top_p"]] = 0
                        probs = torch.zeros_like(probs).scatter_(0, i, p)
                    token = int(torch.multinomial(probs, 1, generator=gen))
                count += 1
                for event in parser.feed(token):
                    emit(*event)
                if parser.done:
                    break
                out = self.model(input_ids=torch.tensor([[token]], device=dev), past_key_values=cache, use_cache=True)
                fed.append(token)
                logits = out.logits[0, -1].float()
            for event in parser.close():
                emit(*event)
            self.kept.insert(0, (fed, cache))  # the reply too: a client that echoes it verbatim skips its prefill
        finish = parser.finish if parser.done or parser.calls else "length"
        return {"prompt_tokens": len(ids), "completion_tokens": count, "total_tokens": len(ids) + count,
                "prompt_tokens_details": {"cached_tokens": cached}}, finish

    def warmup(self):
        self.run(self.prepare({"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 4,
                               "reasoning_effort": "none"}), lambda *_: None, lambda: False)


def main(argv=None):
    import argparse
    import time

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("-p", "--prompt", default="What is 17 times 23? Show the steps.")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--no-verify", action="store_true", help="skip per-tensor SHA-256 checks at load")
    a = ap.parse_args(argv)
    t0 = time.time()
    model, tok = load(a.model, verify=not a.no_verify)
    print(f"loaded in {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU", file=sys.stderr)
    text = tok.apply_chat_template([{"role": "user", "content": a.prompt}], add_generation_prompt=True,
                                   tokenize=False, enable_thinking=False)
    ids = tok(text, return_tensors="pt").input_ids.cuda()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=a.max_tokens, do_sample=False)
    n = out.shape[1] - ids.shape[1]
    print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
    print(f"{n} tokens in {time.time() - t0:.1f}s ({n / (time.time() - t0):.1f} tok/s)", file=sys.stderr)


if __name__ == "__main__":
    main()
