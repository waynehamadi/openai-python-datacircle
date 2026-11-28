"""Stand-ins on 127.0.0.1: Datacircle's API, and a model that speaks OpenAI's Chat Completions and Responses, whole and
streamed. The model asks for the four Datacircle tools and the app's own add_two_numbers in one turn, then, given their
results, answers with the text it read."""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"

from openai_datacircle import _api  # noqa: E402

PLAN = {"api": "Employee email", "rank": 1, "provider": "Hunter", "plan": "Starter", "score": 80.1, "perThousand": 4.9,
        "page": "https://datacircle.dev/x", "terms": "long", "aggregators": ["a"]}
# What the model calls in its first turn: each of the four, one with the nulls strict mode sends, and the app's own.
CALLS = [{"name": "datacircle_list_apis", "arguments": {"query": "email"}},
         {"name": "datacircle_best_plans", "arguments": {"slug": "email-finder", "limit": 1}},
         {"name": "datacircle_search_plans", "arguments": {"api": None, "query": "bright data", "sort": "price", "limit": None,
                                                           "offset": None}},
         {"name": "datacircle_provider", "arguments": {"slug": "Bright Data"}},
         {"name": "add_two_numbers", "arguments": {"a": 1, "b": 2}}]
OWN_TOOL = {"type": "function", "function": {"name": "add_two_numbers", "description": "Adds two numbers.",
                                             "parameters": {"type": "object", "properties": {"a": {"type": "number"},
                                                                                              "b": {"type": "number"}},
                                                            "required": ["a", "b"], "additionalProperties": False},
                                             "strict": True}}


def add_two_numbers(arguments):
    """The app's own tool."""
    arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
    return str(arguments["a"] + arguments["b"])


def results(body):
    """The tool results a model request carries, by call id, in Chat Completions' and Responses' shape."""
    found = {}
    for message in body.get("messages") or []:
        if message.get("role") == "tool":
            found[message.get("tool_call_id")] = message.get("content")
    for item in body.get("input") if isinstance(body.get("input"), list) else []:
        if isinstance(item, dict) and item.get("type") == "function_call_output":
            found[item.get("call_id")] = item.get("output")
    return found


class State:
    def __init__(self):
        self.seen, self.busy, self.bodies = [], [], []

    def results(self):
        """The tool results the last model request carried, by call id."""
        return results(self.bodies[-1][1])


def _send(handler, status, body, headers=None):
    data = json.dumps(body).encode()
    handler.send_response(status)
    for key, value in {"Content-Type": "application/json", "Content-Length": str(len(data)), **(headers or {})}.items():
        handler.send_header(key, value)
    handler.end_headers()
    handler.wfile.write(data)


def _final_text(body):
    return "read: " + " | ".join(f"{key}={value}" for key, value in sorted(results(body).items()))


def _events(handler):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.end_headers()


def _chat(handler, body):
    """OpenAI's /v1/chat/completions, whole or streamed."""
    calls = [] if results(body) else CALLS
    if body.get("stream"):
        _events(handler)

        def chunk(delta, finish=None):
            data = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": int(time.time()), "model": body["model"],
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            handler.wfile.write(f"data: {json.dumps(data)}\n\n".encode())
        chunk({"role": "assistant", "content": None if calls else ""})
        if calls:
            for index, made in enumerate(calls):
                text = json.dumps(made["arguments"])
                chunk({"tool_calls": [{"index": index, "id": f"call_{index}", "type": "function",
                                       "function": {"name": made["name"], "arguments": text[:7]}}]})
                chunk({"tool_calls": [{"index": index, "function": {"arguments": text[7:]}}]})
            chunk({}, "tool_calls")
        else:
            chunk({"content": _final_text(body)})
            chunk({}, "stop")
        handler.wfile.write(b"data: [DONE]\n\n")
        return
    message = {"role": "assistant", "content": None if calls else _final_text(body), "refusal": None}
    if calls:
        message["tool_calls"] = [{"id": f"call_{index}", "type": "function",
                                  "function": {"name": made["name"], "arguments": json.dumps(made["arguments"])}}
                                 for index, made in enumerate(calls)]
    _send(handler, 200, {"id": "chatcmpl-1", "object": "chat.completion", "created": int(time.time()), "model": body["model"],
                         "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop",
                                      "logprobs": None}],
                         "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}})


def _response(body, output, status="completed"):
    return {"id": "resp_1", "object": "response", "created_at": int(time.time()), "status": status, "model": body["model"],
            "output": output, "parallel_tool_calls": True, "tool_choice": body.get("tool_choice", "auto"),
            "tools": body.get("tools") or [], "text": {"format": {"type": "text"}}, "error": None, "incomplete_details": None,
            "instructions": None, "metadata": {}, "temperature": 1.0, "top_p": 1.0, "truncation": "disabled",
            "max_output_tokens": None, "previous_response_id": None, "reasoning": {"effort": None, "summary": None},
            "user": None, "store": body.get("store", True),
            "usage": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10, "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}}}


def _responses(handler, body):
    """OpenAI's /v1/responses, whole or streamed."""
    calls = [] if results(body) else CALLS
    if calls:
        output = [{"type": "function_call", "id": f"fc_{index}", "call_id": f"call_{index}", "name": made["name"],
                   "arguments": json.dumps(made["arguments"]), "status": "completed"} for index, made in enumerate(calls)]
    else:
        output = [{"type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
                   "content": [{"type": "output_text", "text": _final_text(body), "annotations": []}]}]
    if not body.get("stream"):
        _send(handler, 200, _response(body, output))
        return
    _events(handler)
    sequence = iter(range(10_000))

    def event(kind, **data):
        handler.wfile.write(f"event: {kind}\ndata: {json.dumps({'type': kind, 'sequence_number': next(sequence), **data})}\n\n"
                            .encode())
    event("response.created", response=_response(body, [], "in_progress"))
    event("response.in_progress", response=_response(body, [], "in_progress"))
    for index, item in enumerate(output):
        if item["type"] == "function_call":
            event("response.output_item.added", output_index=index, item={**item, "arguments": "", "status": "in_progress"})
            text = item["arguments"]
            for part in (text[:7], text[7:]):
                event("response.function_call_arguments.delta", item_id=item["id"], output_index=index, delta=part)
            event("response.function_call_arguments.done", item_id=item["id"], output_index=index, name=item["name"],
                  arguments=text)
        else:
            text = item["content"][0]["text"]
            event("response.output_item.added", output_index=index, item={**item, "status": "in_progress", "content": []})
            event("response.content_part.added", item_id=item["id"], output_index=index, content_index=0,
                  part={"type": "output_text", "text": "", "annotations": []})
            event("response.output_text.delta", item_id=item["id"], output_index=index, content_index=0, delta=text,
                  logprobs=[])
            event("response.output_text.done", item_id=item["id"], output_index=index, content_index=0, text=text,
                  logprobs=[])
            event("response.content_part.done", item_id=item["id"], output_index=index, content_index=0,
                  part=item["content"][0])
        event("response.output_item.done", output_index=index, item=item)
    event("response.completed", response=_response(body, output))


def _handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            path = urlparse(self.path).path
            state.bodies.append((path, body))
            if path.endswith("/chat/completions"):
                _chat(self, body)
            elif path.endswith("/responses"):
                _responses(self, body)
            else:
                _send(self, 404, {"error": {"message": f"no {path}"}})

        def do_GET(self):
            url = urlparse(self.path)
            query = {key: values[0] for key, values in parse_qs(url.query).items()}
            state.seen.append((url.path, query, self.headers.get("User-Agent")))
            headers = {}
            if url.path == "/v1/plans" and query.get("query") == "busy" and not state.busy:
                state.busy.append(1)
                status, body, headers = 429, {"error": "slow down"}, {"Retry-After": "1"}
            elif url.path == "/v1/plans" and query.get("query") == "always-busy":
                status, body, headers = 429, {"error": "slow down"}, {"Retry-After": "1"}
            elif url.path == "/v1/apis":
                status, body = 200, [{"api": "Employee email", "slug": "email-finder", "plans": 9, "providers": 3, "extra": 1},
                                     {"api": "Employee profile", "slug": "linkedin-profile", "plans": 4, "providers": 2}]
            elif url.path == "/v1/apis/email-finder/best":
                status, body = 200, {"api": "Employee email", "slug": "email-finder", "total": 1, "plans": [PLAN]}
            elif url.path.startswith("/v1/apis/"):
                status, body = 404, {"error": "no API has the slug nope", "slugs": ["email-finder", "linkedin-profile"]}
            elif url.path == "/v1/plans" and query.get("query") == "down":
                status, body = 503, {"error": "down for a minute"}
            elif url.path == "/v1/plans":
                status, body = 200, {"total": 1, "offset": 0, "plans": [PLAN]}
            elif url.path == "/v1/providers/bright-data":
                status, body = 200, {"provider": "Bright Data", "slug": "bright-data",
                                     "apis": [{"api": "Employee email", "slug": "email-finder", "rank": 7, "bestPage": "b",
                                               "plans": [{**PLAN, "rank": 9}, {**PLAN, "rank": 7, "plan": "Pro"}]}]}
            else:
                status, body = 404, {"error": "no provider has the slug nope"}
            _send(self, status, body, headers)
    return Handler


@pytest.fixture()
def stub(monkeypatch):
    state = State()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(_api, "BASE_URL", state.url + "/v1")
    yield state
    server.shutdown()
