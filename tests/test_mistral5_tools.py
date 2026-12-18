"""Offline v15 tool loops, plus an opt-in comparison with the real Tekken vocabulary."""

import json
import os
import re
import threading
import urllib.error
import urllib.request
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
import test_mistral5_runtime as fixtures

from runtime_mlx import cli, server
from runtime_mlx.mistral5.cache import GenerationStats, Prefix, PromptCache
from runtime_mlx.mistral5.tokenizer import OutputParser, Tekken

base_pack, tiny, scripted = fixtures.text_pack, fixtures.tiny, fixtures.scripted
TOOLS = [
    {"type": "function", "function": {"name": "bash", "strict": True}},
    {
        "type": "function",
        "function": {
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Fichier à lire"},
                    "lines": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["path"],
            },
            "name": "read_file",
            "description": "Read a file.",
        },
    },
    {
        "type": "function",
        "function": {"name": "grep", "parameters": {"type": "object"}},
    },
]
FIRST = [
    {"role": "system", "content": "Work in this repository."},
    {"role": "system", "content": "Use the tools."},
    {"role": "user", "content": "List files and inspect the README."},
]


def _call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


HISTORY = FIRST + [
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            _call("call00001", "bash", '{"command":"ls"}'),
            _call("call00002", "read_file", '{"path":"README.md","lines":[1,2]}'),
        ],
    },
    {"role": "tool", "tool_call_id": "call00002", "content": "# Résumé"},
    {"role": "tool", "tool_call_id": "call00001", "content": "README.md"},
    {"role": "user", "content": "Find the title in source files."},
    {"role": "assistant", "content": "I will check."},
    {
        "role": "assistant",
        "content": "Searching now.   ",
        "tool_calls": [_call("call00003", "grep", '{"pattern":"Résumé"}')],
    },
    {
        "role": "tool",
        "tool_call_id": "call00003",
        "content": [{"type": "text", "text": "app."}, {"type": "text", "text": "py"}],
    },
]
EFFORTS = {"low": "low", "medium": "high", "high": "high", "max": "max"}


@pytest.fixture
def text_pack(base_pack):
    path = base_pack / "tekken.json"
    data = json.loads(path.read_text())
    for rank, token in {
        5: "[AVAILABLE_TOOLS]",
        6: "[/AVAILABLE_TOOLS]",
        7: "[TOOL_RESULTS]",
        8: "[/TOOL_RESULTS]",
        9: "[TOOL_CALLS]",
        32: "[ARGS]",
    }.items():
        data["special_tokens"].append({"rank": rank, "token_str": token})
    path.write_text(json.dumps(data))
    return base_pack


@pytest.fixture
def tok(text_pack):
    return Tekken(text_pack)


@pytest.mark.parametrize("effort", EFFORTS)
def test_tool_history(tok, effort):
    definitions = [
        {
            "type": "function",
            "function": {"name": "bash", "description": "", "parameters": {}},
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file.",
                "parameters": TOOLS[1]["function"]["parameters"],
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grep",
                "description": "",
                "parameters": {"type": "object"},
            },
        },
    ]
    ids = tok.chat(HISTORY, effort, tools=TOOLS)
    assert ids == [
        tok.bos,
        17,
        *tok.encode(FIRST[0]["content"]),
        18,
        17,
        *tok.encode(FIRST[1]["content"]),
        18,
        5,
        *tok.encode(json.dumps(definitions, ensure_ascii=False)),
        6,
        36,
        *tok.encode(json.dumps({"reasoning_effort": EFFORTS[effort]})),
        37,
        3,
        *tok.encode(FIRST[2]["content"]),
        4,
        9,
        *tok.encode("bash"),
        32,
        *tok.encode('{"command": "ls"}'),
        9,
        *tok.encode("read_file"),
        32,
        *tok.encode('{"path": "README.md", "lines": [1, 2]}'),
        2,
        7,
        *tok.encode("README.md"),
        8,
        7,
        *tok.encode("# Résumé"),
        8,
        3,
        *tok.encode("Find the title in source files."),
        4,
        *tok.encode("I will check.\n\nSearching now."),
        9,
        *tok.encode("grep"),
        32,
        *tok.encode('{"pattern": "Résumé"}'),
        2,
        7,
        *tok.encode("app.py"),
        8,
    ]
    prefix = tok.chat(FIRST, effort, tools=TOOLS)
    assert ids[: len(prefix)] == prefix


@pytest.mark.skipif(
    not os.getenv("LAMQ_M5_TEKKEN"),
    reason="set LAMQ_M5_TEKKEN to a local v15 tekken.json",
)
def test_reference_v15():
    from importlib.metadata import version

    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.tool_calls import Tool
    from mistral_common.tokens.tokenizers.instruct import InstructTokenizerV15
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    assert version("mistral-common") == "1.13.1"
    tok = Tekken(os.environ["LAMQ_M5_TEKKEN"])
    reference = MistralTokenizer.from_file(str(tok.path))
    assert isinstance(reference.instruct_tokenizer, InstructTokenizerV15)
    tools = [Tool.from_openai(t) for t in TOOLS]
    for effort, native in EFFORTS.items():
        for messages in (FIRST, HISTORY[:6], HISTORY):
            request = ChatCompletionRequest(
                messages=messages, tools=tools, reasoning_effort=native
            )
            expected = list(reference.encode_chat_completion(request).tokens)
            assert tok.chat(messages, effort, tools=TOOLS) == expected
            print(effort, len(messages), len(expected), "tokens match")


def _generated_call(tok, name="read_file", args='{"path":"README.md"}'):
    return [9, *tok.encode(name), 32, *tok.encode(args)]


def _check_call(call, name="read_file", args=None):
    assert re.fullmatch(r"call_[0-9a-f]{24}", call["id"])
    assert call["type"] == "function"
    assert call["function"]["name"] == name
    assert json.loads(call["function"]["arguments"]) == (
        {"path": "README.md"} if args is None else args
    )


def test_streaming_tool_boundaries(tok):
    first = _generated_call(tok, "  read_file ", '  {"path": "文🎨"}\n')
    second = _generated_call(tok, "bash", "   ")
    prefix = [tok.begin, *tok.encode("γ"), tok.end, *tok.encode("Checking. ")]
    parser = OutputParser(tok, tool_names={"read_file", "bash"})
    events = [e for token in prefix + first for e in parser.feed(token)]
    assert events[0] == ("reasoning", "γ")
    assert "".join(s for kind, s in events if kind == "content") == "Checking. "
    assert all(kind != "tool" for kind, _ in events)
    [(kind, call)] = parser.feed(second[0])
    assert kind == "tool"
    _check_call(call, args={"path": "文🎨"})
    assert not [e for token in second[1:] for e in parser.feed(token)]
    [(kind, other)] = parser.feed(tok.eos)
    assert kind == "tool" and call["id"] != other["id"]
    _check_call(other, "bash", {})
    assert not parser.flush()

    result = tok.parse(prefix + first + second + [tok.eos])
    assert result.finished and result.thinking == "γ" and result.final == "Checking. "
    assert result.thinking_tokens == len(tok.encode("γ"))
    assert [c["function"] for c in result.tool_calls] == [
        call["function"],
        other["function"],
    ]


@pytest.mark.parametrize(
    "names, args",
    [
        (set(), "{}"),
        ({"bash"}, "{}"),
        (None, '{"incomplete":'),
        (None, "[]"),
        (None, '{"x":NaN}'),
        (None, '{"x":"\\ud800"}'),
    ],
)
def test_unusable_calls_never_leak(tok, names, args):
    result = tok.parse([*_generated_call(tok, args=args), tok.eos], tool_names=names)
    assert not (result.final or result.thinking or result.tool_calls)


def test_no_execution_on_truncation_or_missing_args_marker(tok):
    for tokens in (_generated_call(tok), [9, *tok.encode("bash"), tok.eos]):
        result = tok.parse(tokens)
        assert not (result.final or result.tool_calls)
    out = tok.parse([*_generated_call(tok, args="{"), *_generated_call(tok), tok.eos])
    [call] = out.tool_calls
    _check_call(call)


def test_parallel_result_images_stay_with_their_call(tok, monkeypatch):
    from runtime_mlx.mistral5 import session, vision

    messages = HISTORY[:4] + [
        dict(
            m,
            name="tool",
            content=[
                {"type": "text", "text": m["content"]},
                {"type": "image_url", "image_url": {"url": m["content"]}},
            ],
        )
        for m in HISTORY[4:6]
    ]
    seen = []

    def prepare(source, *args, **kwargs):
        seen.append(source)
        return [10, 13], np.zeros((1, 1))

    monkeypatch.setattr(vision, "prepare_image", prepare)
    nano = session.NanoSession.__new__(session.NanoSession)
    nano.tok, nano.model, nano.context, nano.vision_config = (
        tok,
        SimpleNamespace(vision=True),
        4096,
        {},
    )
    nano.args = SimpleNamespace(
        reasoning_effort="low", max_tokens=16, temp=0, min_p=0, seed=0
    )
    job = nano.prepare({"messages": messages, "tools": TOOLS})
    assert seen == ["README.md", "# Résumé"]
    assert job["ids"] == tok.chat(
        messages, image_tokens=[[10, 13], [10, 13]], tools=TOOLS
    )
    assert tok.render(job["ids"]).endswith(
        "[TOOL_RESULTS]README.md[IMG][IMG_END][/TOOL_RESULTS][TOOL_RESULTS]# Résumé[IMG][IMG_END][/TOOL_RESULTS]"
    )


@pytest.fixture(params=["mlx", "cuda"])
def hosted(request, text_pack, tok, monkeypatch):
    if request.param == "mlx":
        pytest.importorskip("mlx.core")
        from runtime_mlx.mistral5 import model
        from runtime_mlx.server import Engine
    else:
        pytest.importorskip("torch")
        from runtime_cuda.mistral5 import model
        from runtime_cuda.server import Engine

    requests = []

    class Decoder:
        def generate(self, ids, *, max_tokens, prompt_cache, eos_id, **options):
            requests.append((ids, options))
            n, _ = prompt_cache.match(ids)
            prompt_cache.store(ids, Prefix(SimpleNamespace(cache={}), np.zeros(1)))
            self.stats = GenerationStats(cached_tokens=n)
            if ids[-1] == 8:
                output = tok.encode("LookAtMyQuant")
            else:
                output = [
                    tok.begin,
                    *tok.encode("Inspect."),
                    tok.end,
                    *_generated_call(tok),
                    *_generated_call(tok, "bash", '{"command":"ls"}'),
                ]
            yield from (output + [eos_id])[:max_tokens]

        def close(self):
            pass

    monkeypatch.setattr(model, "load_tier", lambda *args, **kw: Decoder())
    args = cli.build_parser().parse_args(
        [
            "serve",
            str(text_pack),
            "--device",
            request.param,
            "--top-p",
            "0.8",
            "--top-k",
            "12",
        ]
    )
    with (
        closing(Engine(args)) as engine,
        server.BoundedHTTPServer(
            ("127.0.0.1", 0), server.make_handler(engine, "nano")
        ) as httpd,
    ):
        thread = threading.Thread(
            target=httpd.serve_forever, kwargs={"poll_interval": 0.01}
        )
        thread.start()

        def post(path="chat/completions", **body):
            req = urllib.request.Request(
                f"http://127.0.0.1:{httpd.server_port}/v1/{path}",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                assert r.status == 200
                if not body.get("stream"):
                    return json.load(r)
                assert r.headers.get_content_type() == "text/event-stream"
                data = [line[6:].strip() for line in r if line.startswith(b"data: ")]
                if path == "chat/completions":
                    assert data.pop() == b"[DONE]"
                return [json.loads(line) for line in data]

        try:
            yield post, requests
        finally:
            httpd.shutdown()
            thread.join()


def test_chat_loop(hosted, tok):
    post, requests = hosted
    messages = [dict(FIRST[0], role="developer"), *FIRST[1:]]
    opts = {"tools": TOOLS, "temperature": 0.5, "top_p": 0.95, "top_k": 40}
    first = post(messages=messages, tool_choice="auto", **opts)
    choice = first["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assistant = choice["message"]
    assert assistant["content"] is None and assistant["reasoning_content"] == "Inspect."
    read, bash = assistant["tool_calls"]
    _check_call(read)
    _check_call(bash, "bash", {"command": "ls"})
    ids, options = requests[-1]
    assert ids == tok.chat(FIRST, "high", tools=TOOLS)
    assert (options["temp"], options["top_p"], options["top_k"]) == (0.5, 0.95, 40)
    assert "tool_names" not in options
    second = post(
        messages=[
            *messages,
            assistant,
            {"role": "tool", "tool_call_id": read["id"], "content": "# LookAtMyQuant"},
            {
                "role": "tool",
                "tool_call_id": bash["id"],
                "content": [{"type": "text", "text": "README.md"}],
            },
        ],
        **opts,
    )
    assert second["usage"]["prompt_tokens_details"]["cached_tokens"] == len(ids) > 0
    assert second["choices"][0]["finish_reason"] == "stop"
    assert second["choices"][0]["message"]["content"] == "LookAtMyQuant"
    assert "Inspect." not in tok.render(requests[-1][0])

    chunks = post(messages=messages, tool_choice="required", stream=True, **opts)
    choices = [chunk["choices"][0] for chunk in chunks]
    assert choices[-1]["finish_reason"] == "tool_calls"
    calls = [tc for c in choices for tc in c["delta"].get("tool_calls", [])]
    assert [c["index"] for c in calls] == [0, 1]
    _check_call(calls[0])
    _check_call(calls[1], "bash", {"command": "ls"})


def test_chat_choices_defaults_and_errors(hosted, tok):
    post, requests = hosted
    opts = {"messages": FIRST, "tools": TOOLS}
    named = {"type": "function", "function": {"name": "read_file"}}
    out = post(**opts, tool_choice=named)
    [call] = out["choices"][0]["message"]["tool_calls"]
    _check_call(call)
    ids, options = requests[-1]
    assert ids == tok.chat(FIRST, "high", tools=TOOLS[1:2])
    assert (options["top_p"], options["top_k"]) == (0.8, 12)
    out = post(**opts, tool_choice="none")
    assert out["choices"][0]["finish_reason"] == "stop"
    assert "tool_calls" not in out["choices"][0]["message"]
    assert requests[-1][0] == tok.chat(FIRST, "high")
    post(messages=HISTORY, tools=TOOLS, tool_choice="none")
    assert requests[-1][0] == tok.chat(HISTORY, "high")
    post(**dict(opts, top_p=0, reasoning_effort=1.0))
    assert requests[-1][1]["temp"] == 0
    out = post(**opts, max_tokens=20)
    assert out["choices"][0]["finish_reason"] == "length"
    assert "tool_calls" not in out["choices"][0]["message"]
    for invalid in (
        {"tool_choice": {"type": "function", "function": {"name": "bad"}}},
        {"top_p": -0.1},
        {"top_p": 1.1},
        {"top_k": -1},
        {"top_k": 1.5},
    ):
        with pytest.raises(urllib.error.HTTPError) as exc:
            post(**opts, **invalid)
        assert exc.value.code == 400


def test_responses_loop(hosted, tok):
    post, requests = hosted
    opts = {
        "tools": [{"type": "function", **t["function"]} for t in TOOLS],
        "tool_choice": {"type": "function", "name": "read_file"},
    }
    user = FIRST[-1]
    result = post("responses", input=[user], **opts)
    [call] = [o for o in result["output"] if o["type"] == "function_call"]
    assert call["name"] == "read_file" and json.loads(call["arguments"]) == {
        "path": "README.md"
    }
    reply = {
        "type": "function_call_output",
        "call_id": call["call_id"],
        "output": [{"type": "input_text", "text": "# LookAtMyQuant"}],
    }
    final = post("responses", input=[user, *result["output"], reply], **opts)
    assert final["output_text"] == "LookAtMyQuant"
    assert tok.render(requests[-1][0]).endswith(
        "[TOOL_RESULTS]# LookAtMyQuant[/TOOL_RESULTS]"
    )
    assert final["usage"]["input_tokens_details"]["cached_tokens"] > 0
    chunks = post("responses", input=[user], stream=True, **opts)
    assert chunks[-1]["type"] == "response.completed"
    [arg] = [e for e in chunks if e["type"] == "response.function_call_arguments.done"]
    assert json.loads(arg["arguments"]) == {"path": "README.md"}


def test_anthropic_loop(hosted):
    post, _ = hosted
    opts = {
        "tools": [
            {
                "name": t["function"]["name"],
                "input_schema": t["function"].get("parameters", {}),
            }
            for t in TOOLS
        ],
        "tool_choice": {"type": "tool", "name": "read_file"},
        "max_tokens": 200,
    }
    user = FIRST[-1]
    result = post("messages", messages=[user], **opts)
    assert result["stop_reason"] == "tool_use"
    [call] = [b for b in result["content"] if b["type"] == "tool_use"]
    assert call["name"] == "read_file" and call["input"] == {"path": "README.md"}
    reply = {
        "type": "tool_result",
        "tool_use_id": call["id"],
        "content": "# LookAtMyQuant",
    }
    final = post(
        "messages",
        messages=[
            user,
            {"role": "assistant", "content": result["content"]},
            {"role": "user", "content": [reply]},
        ],
        **opts,
    )
    assert final["content"] == [{"type": "text", "text": "LookAtMyQuant"}]
    assert final["usage"]["cache_read_input_tokens"] > 0
    chunks = post(
        "messages",
        messages=[user],
        stream=True,
        **dict(opts, tool_choice={"type": "any"}),
    )
    [delta] = [e["delta"] for e in chunks if e["type"] == "message_delta"]
    assert delta["stop_reason"] == "tool_use"
    calls = [
        e["content_block"]["name"]
        for e in chunks
        if e.get("content_block", {}).get("type") == "tool_use"
    ]
    assert calls == ["read_file", "bash"]


def test_run_cli_sampling(text_pack, scripted):
    backend, calls, _ = scripted
    assert (
        cli.main(
            [
                "run",
                str(text_pack),
                "hello",
                "--device",
                backend,
                "--temp",
                "0.5",
                "--top-p",
                "0.95",
                "--top-k",
                "40",
                "--json",
            ]
        )
        == 0
    )
    options = calls[-1][-1]
    assert (options["temp"], options["top_p"], options["top_k"]) == (0.5, 0.95, 40)


@pytest.mark.parametrize("backend", ["cuda", "mlx"])
@pytest.mark.parametrize(
    "top_k,top_p,min_p,expected",
    [
        (0, 1, 0, [0.1, 0.4, 0.2, 0.3]),
        (2, 1, 0, [0, 4 / 7, 0, 3 / 7]),
        (0, 0.75, 0, [0, 4 / 9, 2 / 9, 3 / 9]),
        (2, 0.56, 0, [0, 1, 0, 0]),
        (3, 0.75, 0, [0, 4 / 7, 0, 3 / 7]),
        (3, 0.8, 0.8, [0, 1, 0, 0]),
        (40, 0.95, 0.6, [0, 4 / 7, 0, 3 / 7]),
    ],
)
def test_sampler(backend, top_k, top_p, min_p, expected):
    logits = np.log([0.1, 0.4, 0.2, 0.3]) * 0.5
    batch = np.stack([logits, logits[::-1]]).astype(np.float32)
    if backend == "cuda":
        torch = pytest.importorskip("torch")
        from runtime_cuda.mistral5.mtp import probabilities

        x = torch.from_numpy(batch)
    else:
        mx = pytest.importorskip("mlx.core")
        from runtime_mlx.mistral5.model import probabilities

        x = mx.array(batch)
    actual = probabilities(x, 0.5, top_k=top_k, top_p=top_p, min_p=min_p)
    np.testing.assert_allclose(actual.tolist(), [expected, expected[::-1]], atol=1e-6)


@pytest.mark.parametrize("backend", ["cuda", "mlx"])
@pytest.mark.parametrize("speculative", [False, True])
def test_sampled_model_and_tool_prefix(tiny, tok, backend, speculative):
    if backend == "cuda":
        from runtime_cuda.mistral5.model import load_tier

        options = {"device": "cpu"}
    else:
        pytest.importorskip("mlx.core")
        from runtime_mlx.mistral5.model import load_tier

        options = {}
    first = tok.chat("Hi")
    second = (
        first + _generated_call(tok, "bash", "{}") + [tok.eos, 7, *tok.encode("ok"), 8]
    )
    third = (
        second
        + _generated_call(tok, "bash", "{}")
        + [tok.eos, 7, *tok.encode("done"), 8]
    )
    cache = PromptCache()
    opts = {"temp": 0.7, "top_k": 5, "top_p": 0.8, "seed": 42}
    with load_tier(
        tiny, mtp=tiny / "mtp_rtr2" if speculative else None, **options
    ) as model:
        list(model.generate(first, 1, prompt_cache=cache, **opts))
        list(model.generate(second, 1, prompt_cache=cache, **opts))
        assert model.stats.cached_tokens == len(first)
        warm = list(model.generate(third, 8, prompt_cache=cache, **opts))
        assert model.stats.cached_tokens == len(second)
        assert warm == list(model.generate(third, 8, **opts))
        if speculative:
            assert model.stats.proposed > 0
        greedy = list(model.generate(first, 8))
        assert greedy == list(model.generate(first, 8, temp=0.8, top_k=1, seed=10))
