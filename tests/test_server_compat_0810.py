"""Exercise the public HTTP transport and the actual sampling functions without downloads."""

import http.client
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from runtime_cuda.server import Engine as CUDAEngine
from runtime_mlx import server
from runtime_mlx.test_server import FakeEngine, _call, parse, running_server

CHAT = "/v1/chat/completions"
MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": name}} for name in ("read", "list")]


def _raw(port, body, framing=b"Transfer-Encoding: ChUnKeD"):
    with socket.create_connection(("127.0.0.1", port), timeout=3) as s:
        s.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Type: application/json\r\n" + framing + b"\r\n\r\n" + body
        )
        s.shutdown(socket.SHUT_WR)
        r = http.client.HTTPResponse(s)
        r.begin()
        return r.status, json.loads(r.read())


def test_chunked_framing_and_body_limits():
    assert server.MAX_REQUEST_BYTES == 16 << 20
    with running_server(FakeEngine()) as port:
        body = b'1;key="a;b"\r\n{\r\n1\r\n}\r\n0\r\nX-Check: yes\r\n\r\n'
        assert _raw(port, body)[0] == 200
        assert _raw(port, b"1000001\r\n")[0] == 413
        assert _raw(port, b"1\r\n{\r\n1000000\r\n")[0] == 413
        for bad in (b"x", b"+2", b"-2", b"0x2", b"2_", b" 2", b"2;", b'2;x="oops'):
            assert _raw(port, bad + b"\r\n{}\r\n0\r\n\r\n")[0] == 400
        for bad in (
            b"2\n{}\r\n0\r\n\r\n",
            b"3\r\n{}",
            b"2\r\n{}\n0\r\n\r\n",
            b"2\r\n{}\r\n0\r\n",
            b"2\r\n{}\r\n0\r\nbogus\r\n\r\n",
            b"2\r\n{}\r\n0\r\nContent-Length: 2\r\n\r\n",
        ):
            assert _raw(port, bad)[0] == 400
        for encoding in (
            b"gzip",
            b"gzip, chunked",
            b"chunked\r\nTransfer-Encoding: chunked",
            b"chunked\r\nContent-Length: 2",
        ):
            assert _raw(port, body, b"Transfer-Encoding: " + encoding)[0] == 400
        assert (
            _call(port, "POST", CHAT, {"messages": [{"role": "user", "content": "x" * (2 << 20)}]})[
                0
            ]
            == 200
        )
        assert _raw(port, b"", b"Content-Length: 16777217")[0] == 413


def test_stalled_chunk_expires_without_a_worker_error(monkeypatch):
    monkeypatch.setattr(server, "REQUEST_TIMEOUT", 0.2)
    errors = []
    monkeypatch.setattr(server.BoundedHTTPServer, "handle_error", lambda *args: errors.append(args))
    with running_server(FakeEngine()) as port:
        with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
            sock.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                b"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\nf\r\n{"
            )
            assert sock.recv(1) == b""
        assert _call(port, "POST", CHAT, {})[0] == 200
    assert not errors


def test_queue_disconnect_frees_slot(monkeypatch):
    entered, release, waiting, dropped = (threading.Event() for _ in range(4))
    seen = []
    original = server._Admission.acquire

    def observe(self, gone):
        def check():
            waiting.set()
            return gone()

        try:
            return original(self, check)
        except server.ClientGone:
            dropped.set()
            raise

    monkeypatch.setattr(server._Admission, "acquire", observe)

    class Blocking(FakeEngine):
        def prepare(self, req):
            seen.append(req["id"])
            return super().prepare(req)

        def run(self, job, emit, gone):
            entered.set()
            assert release.wait(5)
            return super().run(job, emit, gone)

    with running_server(Blocking(), max_queue=1) as port, ThreadPoolExecutor(2) as pool:

        def post(i):
            return _call(port, "POST", CHAT, {"id": i})[0]

        first = pool.submit(post, 1)
        try:
            assert entered.wait(2)
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("POST", CHAT, '{"id":2}', {"Content-Type": "application/json"})
            assert waiting.wait(2)
            assert post(3) == 503
            conn.close()
            assert dropped.wait(1)
            waiting.clear()
            second = pool.submit(post, 4)
            assert waiting.wait(2)
            assert post(5) == 503
        finally:
            release.set()
        assert first.result() == second.result() == 200
        assert seen == [1, 4]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("endpoint", [CHAT, "/v1/messages", "/v1/responses"])
@pytest.mark.parametrize("stop", ["☕end", ["late", "☕end"]])
def test_stop_filters_every_api(stream, endpoint, stop):
    class Script(FakeEngine):
        def run(self, job, emit, gone):
            emit("reasoning", "☕end")
            for i, part in enumerate(["one☕", "en", "d late", "leak"]):
                emit("content", part)
                if gone():
                    self.stopped = i
                    break
            return {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}, "length"

    engine = Script()
    req = {"input": "hi"} if endpoint == "/v1/responses" else {"messages": MESSAGES}
    req["stop_sequences" if endpoint == "/v1/messages" else "stop"] = stop
    with running_server(engine) as port:
        status, _, data = _call(port, "POST", endpoint, dict(req, stream=stream))
    assert status == 200 and engine.stopped == 2
    assert b"late" not in data and b"leak" not in data
    if stream:
        events = [
            json.loads(x[6:])
            for x in data.splitlines()
            if x.startswith(b"data: ") and x != b"data: [DONE]"
        ]
    else:
        body = json.loads(data)
    if endpoint == CHAT:
        if stream:
            choices = [e["choices"][0] for e in events]
            text = "".join(c["delta"].get("content", "") for c in choices)
            reasoning = "".join(c["delta"].get("reasoning_content", "") for c in choices)
            assert choices[-1]["finish_reason"] == "stop"
        else:
            choice = body["choices"][0]
            text, reasoning = choice["message"]["content"], choice["message"]["reasoning_content"]
            assert choice["finish_reason"] == "stop"
    elif endpoint == "/v1/messages":
        if stream:
            body = next(e["delta"] for e in events if e["type"] == "message_delta")
            deltas = [e["delta"] for e in events if e["type"] == "content_block_delta"]
            text = "".join(d.get("text", "") for d in deltas)
            reasoning = "".join(d.get("thinking", "") for d in deltas)
        else:
            reasoning, text = body["content"][0]["thinking"], body["content"][1]["text"]
        assert body["stop_sequence"] == "☕end" and body["stop_reason"] == "stop_sequence"
    else:
        if stream:
            body = events[-1]["response"]
            assert (
                "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
                == "one"
            )
        assert body["status"] == "completed"
        text, reasoning = body["output_text"], body["output"][0]["summary"][0]["text"]
    assert (text, reasoning) == ("one", "☕end")


def test_stop_tail_and_validation():
    with running_server(FakeEngine()) as port:
        for stop in ("", ["x", ""], False, [1], ["a"] * 17):
            assert _call(port, "POST", CHAT, {"stop": stop})[0] == 400
        for stop in (None, [], ["world!"], "very long unmatched sequence"):
            assert (
                json.loads(_call(port, "POST", CHAT, {"stop": stop})[2])["choices"][0]["message"][
                    "content"
                ]
                == "Hello world"
            )
        result = json.loads(_call(port, "POST", CHAT, {"tools": TOOLS, "stop": "path"})[2])
        assert (
            result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            == '{"path": "x"}'
        )
    events = []
    filt = server.StopSequenceFilter("abc")
    filt.emit = lambda *ev: events.append(ev)
    filt("content", "ab")
    filt("tool", {"text": "abc"})
    assert events == [("content", "ab"), ("tool", {"text": "abc"})]


@pytest.mark.parametrize("backend", ["mlx", "cuda"])
@pytest.mark.parametrize("family", ["qwen4", "inkling", "turbo4", "lamq"])
def test_tools_effort_and_sampling_over_http(backend, family):
    from runtime_mlx.cli import build_parser

    args = build_parser().parse_args(["serve", "tiny", "--device", backend])
    tokenizer = Mock()
    tokenizer.encode.return_value = [1, 2]
    rendered = []

    def render(messages, **kw):
        rendered.append((messages, kw.get("tools"), kw["reasoning_effort"]))
        return [1, 2] if kw["tokenize"] else "text"

    tokenizer.apply_chat_template.side_effect = render
    cls = server.Engine if backend == "mlx" else CUDAEngine
    engine = cls.__new__(cls)
    engine.args = args
    engine.ids = {}
    engine.m = SimpleNamespace(
        config=SimpleNamespace(vocab_size=128),
        lm_head=SimpleNamespace(order_mx=SimpleNamespace(size=128)),
    )
    engine.rt = SimpleNamespace()
    engine.tok = engine.tokenizer = tokenizer
    engine.fmt = {
        "qwen4": "qwen4-packed-1",
        "inkling": "inkling2-packed",
        "turbo4": "turbo4-packed-1",
        "lamq": "lamq",
    }[family]
    engine.is_inkling, engine.is_qwen4 = family == "inkling", family == "qwen4"
    jobs = []

    def run(job, emit, gone):
        jobs.append(job)
        return {"prompt_tokens": 2, "completion_tokens": 0, "total_tokens": 2}, "stop"

    engine.run = run
    base = dict(messages=MESSAGES, tools=TOOLS, reasoning_effort=1.0, top_k=3, top_p=0.8, seed=-8)
    with running_server(engine) as port:

        def post(path=CHAT, **kw):
            status, _, body = _call(port, "POST", path, kw)
            assert status == 200, body
            return jobs[-1]["tool_names"]

        assert post(**base) == {"read", "list"}
        assert post(**base, tool_choice="auto") == {"read", "list"}
        assert rendered[-1] == rendered[-2] and rendered[-1][0] == MESSAGES
        assert rendered[-1][2] == {"qwen4": "xhigh", "inkling": 0.99}.get(family, 1.0)
        assert (jobs[-1]["top_k"], jobs[-1]["top_p"], jobs[-1]["seed"]) == (3, 0.8, -8)
        assert post(**base, tool_choice="none") == set() and not rendered[-1][1]
        assert post(**base, tool_choice="required") == {"read", "list"}
        assert rendered[-1][0][0]["role"] == "system"
        assert post(**base, tool_choice=TOOLS[0]) == {"read"}
        assert rendered[-1][1] == TOOLS[:1] and "read" in rendered[-1][0][0]["content"]
        assert post(
            "/v1/responses",
            input="hi",
            tools=[dict(t["function"], type="function") for t in TOOLS],
            tool_choice={"type": "function", "name": "list"},
        ) == {"list"}
        for choice, names in (
            ({"type": "any"}, {"read", "list"}),
            ({"type": "tool", "name": "list"}, {"list"}),
        ):
            assert (
                post(
                    "/v1/messages",
                    messages=MESSAGES,
                    tools=[t["function"] for t in TOOLS],
                    tool_choice=choice,
                )
                == names
            )
        for choice, names in (
            ("auto", {"read", "list"}),
            ({"name": "read"}, {"read"}),
            ("none", set()),
        ):
            assert (
                post(
                    messages=MESSAGES,
                    functions=[t["function"] for t in TOOLS],
                    function_call=choice,
                )
                == names
            )
        for invalid in (
            dict(functions=[], tools=[]),
            dict(tool_choice="required"),
            dict(tool_choice="any", tools=[]),
            dict(tools=TOOLS, function_call={"name": "missing"}),
            dict(reasoning_effort=1.1),
        ):
            assert _call(port, "POST", CHAT, dict(invalid, messages=MESSAGES))[0] == 400


def test_parallel_inkling_and_responses_history():
    raw = "".join(
        "<|message_model|>" + name + '<|content_invoke_tool_json|>{"x":1}<|end_message|>'
        for name in ("a", "b")
    )
    for end in ("", "<|content_model_end_sampling|>"):
        _, _, calls, finish = parse(raw + end, {"a", "b"})
        assert [c["name"] for c in calls] == ["a", "b"] and finish == "tool_calls"
    messages = server.responses_to_openai(
        {
            "input": [
                {"role": "assistant", "content": "checking"},
                {"type": "reasoning", "summary": ["first"]},
                {"type": "function_call", "name": "a", "call_id": "c1"},
                {"type": "reasoning", "summary": ["second"]},
                {"type": "function_call", "name": "b", "call_id": "c2"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"},
            ]
        }
    )["messages"]
    assert [m["role"] for m in messages] == ["assistant", "tool"]
    assert messages[0]["reasoning_content"] == "first\n\nsecond"
    assert [c["id"] for c in messages[0]["tool_calls"]] == ["c1", "c2"]


@pytest.mark.parametrize("engine_name", ["triton", "qwen4"])
def test_local_cache_defaults(monkeypatch, engine_name):
    from runtime_mlx.cli import build_parser

    model = SimpleNamespace(context_limit=65536, engine=engine_name)
    tok = Mock()
    tok.convert_tokens_to_ids.return_value = 1
    for flags, key, expected in (
        ([], "", 2),
        (["--no-prefix-cache"], "", 0),
        (["--prompt-cache", "0"], "", 0),
        ([], "key", 0),
        (["--host", "0.0.0.0"], "", 0),
        (["--prompt-cache", "3"], "", 3),
    ):
        monkeypatch.setenv("LAMQ_API_KEY", key)
        args = build_parser().parse_args(["serve", "tiny", "--device", "cuda", *flags])
        assert server._prompt_cache_size(args) == expected
        with (
            patch("runtime_cuda.server.open_model", return_value=nullcontext((model, tok))),
            patch("runtime_cuda.server.eos_ids", return_value={2}),
        ):
            engine = CUDAEngine(args)
        try:
            assert (
                engine.prompt_cache.max_entries if engine.prompt_cache is not None else 0
            ) == expected
        finally:
            engine.close()


def _check_samples(sample):
    first = sample(1.0, 2, -7)
    assert first == sample(1.0, 2, -7)
    assert first != sample(1.0, 2, 42)
    assert set(first) == {1, 3}
    for p, k in ((0.05, 0), (0.0, 0), (1.0, 1)):
        assert set(sample(p, k, 123)) == {1}


def test_mlx_lm_generate_and_batches(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    mlx_lm = pytest.importorskip("mlx_lm")
    from runtime_mlx.runtime import Runtime

    rt = object.__new__(Runtime)
    rt.model = rt.tokenizer = rt._bounded_cfg = rt.drafter = None

    def generate(model, tokenizer, ids, *, sampler, max_tokens, prefill_step_size):
        assert prefill_step_size == 8
        logits = mx.array([[0.0, 2.0, 1.0, 1.9]])
        for _ in range(max_tokens):
            yield SimpleNamespace(token=sampler(logits).item(), prompt_tps=0.0)

    monkeypatch.setattr(mlx_lm, "stream_generate", generate)

    def sample(p, k, seed):
        return [
            c[0]
            for c in rt._token_batches(
                [1],
                temp=1.0,
                top_k=k,
                top_p=p,
                seed=seed,
                max_tokens=32,
                prefill_chunk=8,
                stats_out={},
                eos_ids=set(),
            )
        ]

    for rt.format in ("lamq", "opgraph-packed-1"):
        _check_samples(sample)
        assert sample(1.0, 999, 4) == sample(1.0, 0, 4)


def test_turbo4_mlx_prefill_and_decode():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.turbo4.engine import Turbo4MLXEngine, stream_turbo4

    model = object.__new__(Turbo4MLXEngine)
    model.mtp = None
    model.reset_state = lambda: None
    model._ensure_seq = lambda *args: None
    model.S_list = model.K_list = model.V_list = model.conv_list = []
    logits = mx.array([0.0, 2.0, 1.0, 1.9])
    model._target_prefill_chunk = lambda *a, **kw: (None, logits)
    model._lm_logits_1d = lambda x: x
    model._target_t1_step = lambda *a, **kw: (logits, None)

    def sample(p, k, seed):
        return [
            c[0]
            for c in stream_turbo4(model, [1], max_tokens=32, temp=1.0, top_p=p, top_k=k, seed=seed)
        ]

    _check_samples(sample)


def test_inkling_independent_batch_sampling():
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.inkling.batch import BatchSequence, _sample_slot_token

    model = SimpleNamespace(
        lm_head=SimpleNamespace(order_mx=mx.arange(4), cap=None, order_np=range(4))
    )
    pool = SimpleNamespace(enable_prefix_cache=False, alloc_conv_slot=lambda snap: 0)
    logits = mx.array([0.0, 2.0, 1.0, 1.9])

    def sample(p, k, seed):
        seq = BatchSequence(1, [1], pool, temp=1.0, top_p=p, top_k=k, seed=seed)
        noise = BatchSequence(2, [1], pool, temp=1.0)
        result = []
        for _ in range(32):
            result.append(_sample_slot_token(model, logits, seq))
            _sample_slot_token(model, logits, noise)
        return result

    _check_samples(sample)


def test_seeded_inkling_decode_is_independent_of_other_clients(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from runtime_mlx.inkling import batch

    model = SimpleNamespace(
        lm_head=SimpleNamespace(order_mx=mx.arange(4), cap=None, order_np=range(4))
    )
    pool = SimpleNamespace(enable_prefix_cache=False, alloc_conv_slot=lambda snap: 0)
    groups = []

    def forward(model, tokens, pool, seqs, K):
        groups.append([s.seq_id for s in seqs])
        # Make a change of batch shape observable even on small test logits.
        scores = [0.0, 1.0, 2.0, 3.0] if len(seqs) == 1 else [3.0, 2.0, 1.0, 0.0]
        return mx.broadcast_to(mx.array(scores), (len(seqs), K, 4)), None

    monkeypatch.setattr(batch, "forward_batched", forward)
    seqs = [
        batch.BatchSequence(i, [1], pool, temp=1.0, top_k=1, seed=seed)
        for i, seed in enumerate((42, None, 42, None))
    ]
    assert batch._decode_tokens(model, pool, seqs) == [3, 0, 3, 0]
    assert groups == [[1, 3], [0], [2]]


def test_cuda_turbo4_and_inkling(monkeypatch):
    torch = pytest.importorskip("torch")
    from runtime_cuda import _triton_tokens
    from runtime_cuda.inkling import generate
    from runtime_cuda.inkling_cuda.drafter import TemperatureSampler, sample_logits
    from runtime_cuda.turbo4.engine import Turbo4CUDAEngine

    logits = torch.tensor([[0.0, 2.0, 1.0, 1.9]])
    turbo = object.__new__(Turbo4CUDAEngine)

    def sample(p, k, seed):
        gen = torch.Generator().manual_seed(seed)
        return [turbo._sample_token(logits, 1.0, gen, top_p=p, top_k=k) for _ in range(32)]

    _check_samples(sample)
    # Supply each row directly in the sampler buffer in place of a device pointer copy.
    session = SimpleNamespace(
        cuda=SimpleNamespace(copy=lambda *a: None),
        context=32,
        model=SimpleNamespace(head=SimpleNamespace(size=4)),
    )

    def native(p, k, seed):
        sampler = TemperatureSampler(session, "cpu", 1.0, seed, top_p=p, top_k=k)
        sampler.logits[:] = logits
        return sampler([None] * 16, 0, None) + sampler([None] * 16, 16, None)

    _check_samples(native)
    draws = torch.tensor([0.0, 0.45, 0.55, 0.999])
    assert sample_logits(logits.repeat(4, 1), draws, 1.0, top_k=2) == [1, 1, 3, 3]
    assert sample_logits(logits.repeat(4, 1), draws, 1.0, blocked_token=1, top_k=1) == [3] * 4
    target = SimpleNamespace(
        device="cpu",
        make_cache=lambda n: None,
        decode_step=lambda *_: None,
        logits=lambda x: logits.clone(),
    )
    monkeypatch.setattr(generate, "prefill_prompt", lambda *a: (logits.clone(), 3))

    def triton(p, k, seed):
        stats = {}
        result = list(
            _triton_tokens(
                SimpleNamespace(target=target),
                [1, 2, 3, 1],
                32,
                set(),
                None,
                1.0,
                seed,
                stats,
                top_p=p,
                top_k=k,
            )
        )
        assert stats["prompt_cached_tokens"] == 3
        return result

    _check_samples(triton)
    assert triton(0.8, 2, 23) == native(0.8, 2, 23)


@pytest.mark.parametrize("backend", ["cuda", "mlx"])
def test_deepseek_runtime_sampling(backend):
    if backend == "cuda":
        torch = pytest.importorskip("torch")
        from runtime_cuda.deepseek_v41.runtime import CUDARuntime as Runtime
        from runtime_cuda.deepseek_v41.arch import _probs, verify_draft

        logits = torch.tensor([[0.0, 2.0, 1.0, 1.9]])
        assert torch.allclose(
            _probs(logits, 1.0, 1.0, 2), torch.tensor([[0.0, 0.524979, 0.0, 0.475021]])
        )
        assert verify_draft(
            logits.repeat(3, 1),
            logits.repeat(2, 1),
            torch.tensor([1, 1]),
            temperature=1.0,
            top_k=1,
            uniforms=torch.rand(3),
        ).tolist() == [1, 1, 1]
    else:
        mx = pytest.importorskip("mlx.core")
        from runtime_mlx.deepseek_v41.runtime import MLXRuntime as Runtime

        logits = mx.array([[0.0, 2.0, 1.0, 1.9]])

    class Model:
        has_drafter = False
        config = SimpleNamespace(dspark_block_size=3)
        cuda_graph = True

        def prefill(self, ids):
            return logits

        decode = prefill

    model = Model()
    if backend == "cuda":
        model._generate_prefilled = Runtime._generate_prefilled.__get__(model)

    def sample(p, k, seed):
        return list(Runtime._stream_ids(model, [1], 32, 1.0, p, seed, 3, {}, top_k=k))

    _check_samples(sample)
