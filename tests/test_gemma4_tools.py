"""Gemma's native framing and tool events on all three loopback HTTP APIs."""

import http.client
import json
import socket
import threading
import urllib.error
import urllib.request
from contextlib import closing

import pytest
from gemma4_fixture import packed_fixture  # noqa: F401
from PIL import Image

from runtime_mlx import cli, server
from runtime_mlx.gemma4 import FORMAT
from runtime_mlx.gemma4.bundle import resolve_assistant, resolve_gemma4, resolve_vision
from runtime_mlx.gemma4.tokenizer import G4Tokenizer, argument, parse_call, render_chat

MESSAGES = [
    {"role": "developer", "content": "Be clear."},
    {"role": "user", "content": "Check."},
]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": "Look up",
            "parameters": {
                "type": "object",
                "properties": {"x": {"type": "integer"}},
                "required": ["x"],
            },
        },
    }
    for name in ("find", "read")
]
THOUGHT = "<|channel>thought\nOne step.<channel|>"
CALLS = "<|tool_call>call:find{x:3}<tool_call|><|tool_call>call:read{x:4}<tool_call|><|tool_response>"


def test_canonical_template(pack):
    # Strings cross-checked against the July 2026 google/gemma-4-26B-A4B-it chat_template.jinja.
    tok = G4Tokenizer(pack)
    base = "<bos><|turn>system\nBe clear.<turn|>\n<|turn>user\nCheck.<turn|>\n<|turn>model\n"
    assert (
        tok.render(tok.chat(MESSAGES, "none")) == base + "<|channel>thought\n<channel|>"
    )
    native = (
        '<bos><|turn>system\n<|think|>\nBe clear.<|tool>declaration:find{description:<|"|>Look up<|"|>,'
        'parameters:{properties:{x:{type:<|"|>INTEGER<|"|>}},required:[<|"|>x<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>'
        "<turn|>\n<|turn>user\nCheck.<turn|>\n<|turn>model\n"
    )
    assert tok.render(tok.chat(MESSAGES, "high", tools=TOOLS[:1])) == native
    calls = tok.parse(tok.encode(CALLS, add_special_tokens=False)).tool_calls
    history = [
        *MESSAGES,
        {
            "role": "assistant",
            "tool_calls": calls,
            "content": "",
            "reasoning_content": "Inspect.",
        },
        {"role": "tool", "tool_call_id": calls[1]["id"], "content": "ok"},
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": "fine"},
    ]
    assert render_chat(history, True, TOOLS[:1]) == (
        native
        + "<|channel>thought\nInspect.\n<channel|>"
        + CALLS
        + 'response:read{value:<|"|>ok<|"|>}<tool_response|>'
        '<|tool_response>response:find{value:<|"|>fine<|"|>}<tool_response|><|channel>thought\n'
    )


def test_nested_arguments_and_boundaries(pack):
    args = {"x": [True, False, None, {}, {"value": "hello, }\n🎵"}], "empty": ""}
    assert (
        json.loads(parse_call("call:find" + argument(args))["function"]["arguments"])
        == args
    )
    tok = G4Tokenizer(pack)

    def parse(text):
        return tok.parse(
            tok.encode(text, add_special_tokens=False), tool_names={"read"}
        )

    out = parse(THOUGHT + "Visible.🎵" + CALLS)
    assert out.reasoning_content == "One step." and out.content == "Visible.🎵"
    assert [tc["function"]["name"] for tc in out.tool_calls] == ["read"]
    for partial in ("{x:1", "{x:1,x:2}<tool_call|>", "{x:NaN}<tool_call|>", "{x:1}"):
        out = parse("before<|tool_call>call:read" + partial)
        assert out.content == "before" and not out.tool_calls


@pytest.fixture
def hosted(pack, monkeypatch, request):
    from runtime_mlx.gemma4.model import G4RuntimeMLX

    args = cli.build_parser().parse_args(
        ["serve", str(pack), "--context", "2048", *getattr(request, "param", ())]
    )
    captured = []
    with closing(server.Engine(args)) as engine:
        tok = engine.tok

        def generate(self, ids, **kwargs):
            prompt = tok.decode(ids)
            captured.append((prompt, kwargs))
            if "<|tool_response>" in prompt:
                text = "Done.DROP Rest<turn|>"
            else:
                text = THOUGHT + CALLS
            yield from tok.encode(text, add_special_tokens=False)[
                : kwargs["max_tokens"]
            ]

        monkeypatch.setattr(G4RuntimeMLX, "generate", generate)
        with server.BoundedHTTPServer(
            ("127.0.0.1", 0), server.make_handler(engine, "gemma4")
        ) as httpd:
            worker = threading.Thread(
                target=httpd.serve_forever, kwargs={"poll_interval": 0.01}
            )
            worker.start()

            def post(path="chat/completions", **body):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{httpd.server_port}/v1/{path}",
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=10) as response:
                    if not body.get("stream"):
                        return json.load(response)
                    assert response.headers.get_content_type() == "text/event-stream"
                    data = [
                        line[6:].strip()
                        for line in response
                        if line.startswith(b"data: ")
                    ]
                    if path == "chat/completions":
                        assert data.pop() == b"[DONE]"
                    return [json.loads(line) for line in data]

            try:
                yield post, captured
            finally:
                httpd.shutdown()
                worker.join()


@pytest.mark.parametrize(
    ("choice", "names"),
    [
        ("auto", ["find", "read"]),
        ("required", ["find", "read"]),
        ("any", ["find", "read"]),
        ("none", []),
        ({"type": "function", "function": {"name": "read"}}, ["read"]),
    ],
)
def test_chat(hosted, choice, names):
    post, captured = hosted
    body = {
        "messages": MESSAGES,
        "tools": TOOLS,
        "tool_choice": choice,
        "temperature": 0.45,
        "top_k": 23,
        "top_p": 0.9,
        "seed": 79,
        "reasoning_effort": "high",
    }
    first = post(**body)["choices"][0]
    msg = first["message"]
    assert msg["reasoning_content"] == "One step."
    assert [v["function"]["name"] for v in msg.get("tool_calls", [])] == names
    assert first["finish_reason"] == ("tool_calls" if names else "stop")
    prompt, params = captured[-1]
    assert "<|think|>\nBe clear." in prompt
    assert (params["temp"], params["top_p"], params["top_k"], params["seed"]) == (
        0.45,
        0.9,
        23,
        79,
    )
    for name in ("find", "read"):
        assert ("declaration:" + name in prompt) == (name in names)
    events = post(**body, stream=True)
    deltas = [e["choices"][0]["delta"] for e in events]
    calls = [v for delta in deltas for v in delta.get("tool_calls", [])]
    assert [v["index"] for v in calls] == list(range(len(names)))
    assert (
        "".join(delta.get("reasoning_content", "") for delta in deltas) == "One step."
    )
    if names:
        reply = {
            "role": "tool",
            "content": "ok",
            "tool_call_id": msg["tool_calls"][0]["id"],
        }
        out = post(
            messages=[*MESSAGES, msg, reply],
            tools=TOOLS,
            stop=["DROP"],
            reasoning_effort="none",
        )
        assert out["choices"][0]["message"]["content"] == "Done."
        assert "<|think|>" not in captured[-1][0]


def test_reject_bad_options(hosted):
    post, _ = hosted
    for params in (
        {"tool_choice": {"type": "function", "name": "missing"}},
        {"top_k": -1},
        {"top_p": 2},
        {"temperature": -1},
    ):
        with pytest.raises(urllib.error.HTTPError) as exc:
            post(messages=MESSAGES, tools=TOOLS, **params)
        assert exc.value.code == 400


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("chat/completions", {"messages": MESSAGES}),
        ("messages", {"messages": MESSAGES[-1:], "max_tokens": 100}),
        ("responses", {"input": MESSAGES}),
    ],
)
def test_min_p_reaches_generation_on_every_endpoint(hosted, path, payload):
    post, captured = hosted
    for value in (0.3, 0.0):
        post(path, **payload, min_p=value)
        assert captured[-1][1]["min_p"] == value
    with pytest.raises(urllib.error.HTTPError) as exc:
        post(path, **payload, min_p=1.1)
    assert exc.value.code == 400
    assert len(captured) == 2


@pytest.mark.parametrize(("messages", "status"), [(MESSAGES, 200), ("too long", 400)])
def test_queued_client_can_finish_sending_before_receiving(
    monkeypatch, messages, status
):
    from runtime_mlx.test_server import FakeEngine, running_server

    entered, release = threading.Event(), threading.Event()
    half_closed, checked = threading.Event(), threading.Event()
    acquire = server._Admission.acquire

    def observe(self, gone):
        def check():
            if half_closed.is_set():
                checked.set()
            return gone()

        return acquire(self, check)

    monkeypatch.setattr(server._Admission, "acquire", observe)

    class Blocking(FakeEngine):
        def run(self, job, emit, gone):
            entered.set()
            assert release.wait(10)
            return super().run(job, emit, gone)

    path = "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    with (
        running_server(Blocking(), max_queue=1) as port,
        closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as active,
        closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as queued,
    ):
        try:
            active.request("POST", path, "{}", headers)
            assert entered.wait(5)
            queued.request("POST", path, json.dumps({"messages": messages}), headers)
            queued.sock.shutdown(socket.SHUT_WR)
            half_closed.set()
            assert checked.wait(5)
        finally:
            release.set()
        with active.getresponse() as response:
            assert response.status == 200
            response.read()
        with queued.getresponse() as response:
            assert response.status == status
            body = json.load(response)
            if status == 200:
                assert body["choices"][0]["message"]["content"] == "Hello world"
            else:
                assert body["error"]["type"] == "exceed_context_size_error"


def test_responses(hosted):
    post, _ = hosted
    body = {
        "input": MESSAGES,
        "tools": [{"type": "function", **t["function"]} for t in TOOLS],
        "tool_choice": {"type": "function", "name": "find"},
    }
    response = post("responses", **body)
    (call,) = [o for o in response["output"] if o["type"] == "function_call"]
    assert call["name"] == "find" and json.loads(call["arguments"]) == {"x": 3}
    events = post("responses", **body, stream=True)
    assert events[-1]["type"] == "response.completed"
    (args,) = [
        v["arguments"]
        for v in events
        if v["type"] == "response.function_call_arguments.done"
    ]
    assert json.loads(args) == {"x": 3}


def test_messages(hosted):
    post, _ = hosted
    tools = [
        {"name": t["function"]["name"], "input_schema": t["function"]["parameters"]}
        for t in TOOLS
    ]
    body = {
        "messages": MESSAGES[-1:],
        "tools": tools,
        "tool_choice": {"type": "any"},
        "max_tokens": 200,
    }
    response = post("messages", **body)
    assert response["stop_reason"] == "tool_use"
    calls = [o for o in response["content"] if o["type"] == "tool_use"]
    assert [c["name"] for c in calls] == ["find", "read"]
    events = post("messages", **body, stream=True)
    assert [
        v["delta"]["stop_reason"] for v in events if v["type"] == "message_delta"
    ] == ["tool_use"]
    results = [
        {"type": "tool_result", "tool_use_id": c["id"], "content": "ok"} for c in calls
    ]
    body["messages"] = [
        *body["messages"],
        {"role": "assistant", "content": response["content"]},
        {"role": "user", "content": results},
    ]
    with pytest.raises(urllib.error.HTTPError) as error:
        post("messages", **body, thinking={"type": "disabled"})
    assert error.value.code == 400  # A text-only result cannot satisfy "any".
    body["tool_choice"] = {"type": "auto"}
    out = post(
        "messages", **body, thinking={"type": "disabled"}, stop_sequences=["DROP"]
    )
    assert out["content"] == [{"type": "text", "text": "Done."}]


def test_cli(pack, capsys, monkeypatch, tmp_path):
    assert resolve_gemma4(pack) == pack
    for cmd in ("inspect", "info"):
        assert cli.main([cmd, str(pack)]) == 0
        assert json.loads(capsys.readouterr().out)["format"] == FORMAT
    for cmd in ("run", "generate"):
        assert (
            cli.main(
                [
                    cmd,
                    str(pack),
                    "-p",
                    "Hi",
                    "-n",
                    "2",
                    "--json",
                    "--preset",
                    "4gb",
                    "--cache-gb",
                    "0.001",
                    "--drafter",
                    "assistant_q4",
                ]
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)["generation_tokens"] in (1, 2)
    assert cli.main(["bench", str(pack), "--tokens", "2", "3", "4", "-n", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["prompt_tokens"] == [2, 3, 4]
    answers = iter(["Hi", "/exit"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    assert cli.main(["chat", str(pack), "-n", "1"]) == 0
    path = tmp_path / "image.png"
    Image.new("RGB", (24, 24), "blue").save(path)
    assert (
        cli.main(
            [
                "generate",
                str(pack),
                "-p",
                "Hi",
                "--image",
                str(path),
                "--vision",
                "2.5bpw",
                "--vision-mode",
                "stream",
                "-n",
                "1",
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    "flags, expected",
    [
        ([], 2048),
        (["--reasoning-effort", "none"], 256),
        (["--max-tokens", "16"], 16),
        (["-n", "256"], 256),
    ],
)
def test_cli_thinking_budget(pack, monkeypatch, flags, expected):
    from runtime_mlx.gemma4.model import G4RuntimeMLX

    limits = []

    def generate(self, ids, **kwargs):
        limits.append(kwargs["max_tokens"])
        yield 1

    monkeypatch.setattr(G4RuntimeMLX, "generate", generate)
    assert cli.main(["generate", str(pack), "-p", "Hi", *flags]) == 0
    assert limits == [expected]


def test_companion_resolution(pack):
    shared = pack.parent.parent / "shared"
    assert (
        resolve_assistant(shared / "assistant_packed", "assistant_bf16").name
        == "assistant_bf16"
    )
    assert resolve_vision(shared / "vision_packed", "4.0bpw").name == "4.0bpw"
    with pytest.raises(ValueError):
        resolve_vision(shared / "assistant_packed/assistant_q4")


@pytest.mark.parametrize("thinking", [True, False])
def test_tool_history_resumes_after_assistant_text(pack, thinking):
    tok = G4Tokenizer(pack)
    call = parse_call("call:find{x:3}")
    history = [
        *MESSAGES,
        {"role": "assistant", "content": "Checking.", "tool_calls": [call]},
        {"role": "tool", "content": "found", "tool_call_id": call["id"]},
    ]
    prompt = tok.decode(tok.chat(history, thinking=thinking))
    result = (
        "<|turn>model\nChecking.<|tool_call>call:find{x:3}<tool_call|>"
        '<|tool_response>response:find{value:<|"|>found<|"|>}<tool_response|>'
    )
    assert prompt.endswith(result + ("<|channel>thought\n" if thinking else ""))
    reply = {"role": "assistant", "content": "Finished."}
    assert render_chat(
        [*history, reply], thinking, add_generation_prompt=False
    ).endswith(result + "Finished.<turn|>\n")


def test_nested_and_malformed_channels_preserve_thought(pack):
    tok = G4Tokenizer(pack)
    call = "<|tool_call>call:find{x:3}<tool_call|>"
    ids = tok.encode(
        "<|channel>thought\nbefore" + call + "after<tool_call|>"
        "<|channel>unknown\n"
        + call
        + "<channel|>still private<channel|>visible"
        + call,
        add_special_tokens=False,
    )
    output = tok.parse(ids, tool_names={"find"})
    assert output.reasoning_content == "beforeafterstill private"
    assert output.content == "visible"
    assert len(output.tool_calls) == 1
    partial = tok.encode(
        "<|channel>thought\n<|tool_call>call:find{x:1}<channel|>answer",
        add_special_tokens=False,
    )
    output = tok.parse(partial)
    assert output.content == "answer" and not output.tool_calls


def _generate_text(monkeypatch, pack, text):
    from runtime_mlx.gemma4.model import G4RuntimeMLX

    output = G4Tokenizer(pack).encode(text, add_special_tokens=False)

    def generate(self, ids, **kwargs):
        yield from output

    monkeypatch.setattr(G4RuntimeMLX, "generate", generate)


@pytest.mark.parametrize("stream", [False, True])
def test_thought_calls_are_inert_on_all_transports(pack, hosted, monkeypatch, stream):
    post, _ = hosted
    _generate_text(
        monkeypatch,
        pack,
        "<|channel>thought\na<|tool_call>call:find{x:3}<tool_call|>b<channel|>c<turn|>",
    )
    chat = post(messages=MESSAGES, tools=TOOLS, stream=stream)
    responses = post(
        "responses",
        input=MESSAGES,
        tools=[{"type": "function", **TOOLS[0]["function"]}],
        stream=stream,
    )
    messages = post(
        "messages",
        messages=MESSAGES[-1:],
        tools=[{"name": "find", "input_schema": {"type": "object"}}],
        max_tokens=100,
        stream=stream,
    )
    if stream:
        deltas = [chunk["choices"][0]["delta"] for chunk in chat]
        assert "".join(x.get("reasoning_content", "") for x in deltas) == "ab"
        assert "".join(x.get("content", "") for x in deltas) == "c"
        assert not any(x.get("tool_calls") for x in deltas)
        assert not any("function_call" in x["type"] for x in responses)
        assert (
            "".join(
                x["delta"]
                for x in responses
                if x["type"] == "response.output_text.delta"
            )
            == "c"
        )
        assert (
            "".join(
                x["delta"].get("text", "")
                for x in messages
                if x["type"] == "content_block_delta"
            )
            == "c"
        )
        assert not any(
            x.get("content_block", {}).get("type") == "tool_use" for x in messages
        )
    else:
        msg = chat["choices"][0]["message"]
        assert msg["reasoning_content"] == "ab" and msg["content"] == "c"
        assert not msg.get("tool_calls")
        assert responses["output_text"] == "c"
        assert not any(x["type"] == "function_call" for x in responses["output"])
        assert messages["content"] == [
            {"type": "thinking", "thinking": "ab"},
            {"type": "text", "text": "c"},
        ]


def test_nullable_nested_schema_and_unsupported_structures(hosted):
    post, captured = hosted
    props = {
        "nested": {"type": ["null", "object"], "additionalProperties": False},
        "values": {"type": "array", "items": {"type": ["integer", "null"]}},
    }
    tool = {
        "type": "function",
        "function": {
            "name": "find",
            "parameters": {"type": "object", "properties": props},
        },
    }
    post(messages=MESSAGES, tools=[tool])
    prompt = captured[-1][0]
    assert 'nested:{nullable:true,properties:{},type:<|"|>OBJECT<|"|>}' in prompt
    assert 'items:{nullable:true,type:<|"|>INTEGER<|"|>}' in prompt
    assert "additionalProperties" not in prompt
    for invalid in (
        False,
        {"type": ["integer", "boolean"]},
        {"type": "array", "items": []},
        {"type": "object", "properties": True},
        {"$ref": "#/unsupported"},
    ):
        props["nested"] = invalid
        with pytest.raises(urllib.error.HTTPError) as error:
            post(messages=MESSAGES, tools=[tool], stream=True)
        assert error.value.code == 400
    assert len(captured) == 1


def test_required_tool_rejects_plain_text_and_wrong_name(pack, hosted, monkeypatch):
    post, _ = hosted
    for choice, output in (
        ("required", "plain<turn|>"),
        (
            {"type": "function", "function": {"name": "read"}},
            "<|tool_call>call:find{x:3}<tool_call|>",
        ),
    ):
        _generate_text(monkeypatch, pack, output)
        with pytest.raises(urllib.error.HTTPError) as error:
            post(messages=MESSAGES, tools=TOOLS, tool_choice=choice)
        assert error.value.code == 400
        events = post(messages=MESSAGES, tools=TOOLS, tool_choice=choice, stream=True)
        assert events[-1]["error"]["code"] == 400
        assert "plain" not in json.dumps(events)


@pytest.mark.parametrize("hosted", [["--no-thinking"]], indirect=True)
def test_no_thinking_blocks_generation_and_filters_events(hosted, pack):
    post, captured = hosted
    msg = post(messages=MESSAGES, tools=TOOLS, reasoning_effort="high")["choices"][0][
        "message"
    ]
    assert "reasoning_content" not in msg and len(msg["tool_calls"]) == 2
    events = post(messages=MESSAGES, reasoning_effort="high", stream=True)
    assert "reasoning_content" not in json.dumps(events)
    prompt, params = captured[-1]
    assert "<|think|>" not in prompt
    assert params["blocked_token"] == G4Tokenizer(pack).special["<|channel>"]


def test_stable_prefix_and_disabled_cache(pack):
    from unittest.mock import patch

    from runtime_mlx.gemma4.session import G4Session

    args = cli.build_parser().parse_args(
        ["serve", str(pack), "--context", "512", "--prompt-cache", "1"]
    )
    with closing(G4Session(pack, args)) as session:
        request = {"messages": MESSAGES, "reasoning_effort": "none", "max_tokens": 1}
        job = session.prepare(request)
        model = session.model
        with patch.object(model.ops, "head", wraps=model.ops.head) as head:
            session.run(job, lambda *_: None, lambda: False)
            assert head.call_count == 1
        history = [
            *MESSAGES,
            {"role": "assistant", "content": "Yes."},
            {"role": "user", "content": "Go on."},
        ]
        next_job = session.prepare({**request, "messages": history})
        session.run(next_job, lambda *_: None, lambda: False)
        stable = (
            len(job["ids"]) - len(session.empty_thought) - len(session.model_header)
        )
        assert session.tok.render(job["ids"][:stable]).endswith("<turn|>\n")
        assert model.stats.cached_tokens == stable > 0
        for use_cache in (False, True):
            if use_cache:
                session.cache = None
            disabled = session.prepare({**request, "cache_prompt": use_cache})
            assert disabled["checkpoint_prefix"] is None
            with patch.object(model, "block", wraps=model.block) as block:
                session.run(disabled, lambda *_: None, lambda: False)
                assert block.call_count == 1
                assert block.call_args.args[0] == job["ids"]


@pytest.mark.parametrize("effort", ["none", "low"])
def test_cancelled_reply_keeps_complete_turn(pack, effort):
    from runtime_mlx.gemma4.session import G4Session

    args = cli.build_parser().parse_args(["serve", str(pack), "--prompt-cache", "1"])
    with closing(G4Session(pack, args)) as session:
        request = {"messages": MESSAGES, "reasoning_effort": effort, "max_tokens": 2}
        job = session.prepare(request)
        with pytest.raises(server.ClientGone):
            session.run(job, lambda *_: None, lambda: session.model.stats.generated > 0)
        turn_end = session.tok.encode(
            render_chat(
                MESSAGES, thinking=effort != "none", add_generation_prompt=False
            )
        )
        assert list(session.cache.entries) == [tuple(turn_end)]
        followup = [*MESSAGES, {"role": "user", "content": "Actually, start over."}]
        retry = session.prepare({**request, "messages": followup})
        session.run(retry, lambda *_: None, lambda: False)
        assert session.model.stats.cached_tokens == len(turn_end)
        raw = session.tok.encode("Raw text<|channel>thought\n")
        assert session._stable_prefix_end(raw) == len(raw)


def test_thinking_tool_loop_keeps_response(pack):
    from runtime_mlx.gemma4.session import G4Session

    args = cli.build_parser().parse_args(["serve", str(pack), "--prompt-cache", "1"])
    call = parse_call("call:find{x:3}")
    messages = [
        *MESSAGES,
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "found"},
    ]
    with closing(G4Session(pack, args)) as session:
        request = {"messages": messages, "reasoning_effort": "low", "max_tokens": 1}
        job = session.prepare(request)
        assert session.tok.render(job["ids"]).endswith(
            "<tool_response|><|channel>thought\n"
        )
        session.run(job, lambda *_: None, lambda: False)
        end = len(job["ids"]) - len(session.thought_open)
        assert list(session.cache.entries) == [tuple(job["ids"][:end])]
        messages.extend(
            [
                {"role": "assistant", "content": "Done."},
                {"role": "user", "content": "Next."},
            ]
        )
        session.run(session.prepare(request), lambda *_: None, lambda: False)
        assert session.model.stats.cached_tokens == end


def test_disconnect_aborts_prefill_after_first_chunk(pack):
    from runtime_mlx.gemma4.session import G4Session

    args = cli.build_parser().parse_args(
        ["serve", str(pack), "--context", "512", "--prefill-chunk", "8"]
    )
    with closing(G4Session(pack, args)) as session:
        job = session.prepare({"messages": MESSAGES, "cache_prompt": False})

        def gone():
            cache = session.model.cache
            return cache is not None and cache.length >= 8

        with pytest.raises(server.ClientGone):
            session.run(
                job, lambda *_: pytest.fail("token emitted after cancellation"), gone
            )
        assert session.model.cache.length == 8
