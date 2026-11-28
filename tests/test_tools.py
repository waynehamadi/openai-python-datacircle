"""Offline tests of the tools alone, on the stand-in API (conftest.py): every call, its cut, every refusal."""

import asyncio
import json

import pytest

import openai_datacircle
from openai_datacircle import (
    TOOL_NAMES,
    acall_all,
    acall_outputs,
    call,
    call_all,
    call_output,
    call_outputs,
    datacircle_tools,
    responses_tools,
    run,
)


def test_definitions():
    tools = datacircle_tools()
    assert [tool["function"]["name"] for tool in tools] == TOOL_NAMES
    assert all(tool["type"] == "function" and tool["function"]["description"] for tool in tools)
    assert all("strict" not in tool["function"] for tool in tools)
    assert tools[1]["function"]["parameters"]["required"] == ["slug"]
    assert [tool["function"]["name"] for tool in datacircle_tools(["datacircle_provider"])] == ["datacircle_provider"]
    tools[0]["function"]["parameters"]["properties"].clear()  # a copy of its own: the next call is whole
    assert datacircle_tools()[0]["function"]["parameters"]["properties"]
    assert responses_tools()[2] == {"type": "function", **datacircle_tools()[2]["function"], "strict": False}
    allowed = {"type", "description", "enum", "minimum", "maximum", "properties", "required"}
    for tool in datacircle_tools():
        for spec in tool["function"]["parameters"]["properties"].values():
            assert set(spec) <= allowed
    with pytest.raises(ValueError, match="no tool 'nope'"):
        datacircle_tools(["nope"])
    with pytest.raises(TypeError):
        datacircle_tools("datacircle_provider")
    assert openai_datacircle.__version__ == "0.1.0"


def test_strict_definitions():
    for tool in datacircle_tools(strict=True):
        function = tool["function"]
        parameters = function["parameters"]
        assert function["strict"] is True and parameters["additionalProperties"] is False
        assert parameters["required"] == list(parameters["properties"])
    search = datacircle_tools(["datacircle_search_plans"], strict=True)[0]["function"]["parameters"]["properties"]
    assert search["sort"] == {"anyOf": [{"type": "string", "enum": ["score", "provider", "price"]}, {"type": "null"}],
                              "description": datacircle_tools()[2]["function"]["parameters"]["properties"]["sort"]["description"]}
    assert search["limit"]["anyOf"][0] == {"type": "integer", "minimum": 1, "maximum": 50}
    best = datacircle_tools(["datacircle_best_plans"], strict=True)[0]["function"]["parameters"]["properties"]
    assert best["slug"]["type"] == "string"  # a required argument stays as it is
    assert responses_tools(strict=True)[0]["strict"] is True
    assert responses_tools(strict=True)[0]["parameters"] == datacircle_tools(strict=True)[0]["function"]["parameters"]


def test_each_tool(stub):
    apis = json.loads(run("datacircle_list_apis", {"query": "email"}))
    assert apis == {"total": 1, "apis": [{"api": "Employee email", "slug": "email-finder", "plans": 9, "providers": 3}]}
    assert json.loads(run("datacircle_list_apis", "{}"))["total"] == 2
    best = json.loads(run("datacircle_best_plans", '{"slug": "Email Finder", "limit": "1"}'))
    assert best["plans"] == [{"api": "Employee email", "rank": 1, "provider": "Hunter", "plan": "Starter", "score": 80.1,
                              "perThousand": 4.9, "page": "https://datacircle.dev/x"}]
    assert stub.seen[-1][:2] == ("/v1/apis/email-finder/best", {"limit": "1"})
    assert stub.seen[-1][2] == "openai-datacircle/0.1.0"
    plans = json.loads(run("datacircle_search_plans", {"api": "email-finder", "sort": "Price", "limit": 5, "offset": 0}))
    assert plans["total"] == 1
    assert stub.seen[-1][1] == {"api": "email-finder", "sort": "price", "limit": "5", "offset": "0"}
    json.loads(run("datacircle_search_plans", {"api": None, "query": "x", "sort": None, "limit": None, "offset": None}))
    assert stub.seen[-1][1] == {"query": "x"}  # strict mode's nulls are left out
    provider = json.loads(run("datacircle_provider", {"slug": "Bright Data", "unknown": 1}))
    assert provider["apis"][0]["best"]["plan"] == "Pro" and provider["apis"][0]["plans"] == 2


def test_refusals(stub):
    assert "the slugs: email-finder, linkedin-profile" in json.loads(run("datacircle_best_plans", {"slug": "nope"}))["error"]
    assert "Give an API's slug" in json.loads(run("datacircle_best_plans", {}))["error"]
    assert "Give an API's slug" in json.loads(run("datacircle_best_plans", {"slug": None}))["error"]
    assert "limit must be from 1 to 50" in json.loads(run("datacircle_best_plans", {"slug": "x", "limit": 99}))["error"]
    assert "whole number" in json.loads(run("datacircle_search_plans", {"limit": 2.5}))["error"]
    assert "sort must be" in json.loads(run("datacircle_search_plans", {"sort": "cheap"}))["error"]
    assert "answered 503: down for a minute" in json.loads(run("datacircle_search_plans", {"query": "down"}))["error"]
    assert "no JSON object" in json.loads(run("datacircle_provider", "{not json"))["error"]
    assert "no JSON object" in json.loads(run("datacircle_provider", "[1]"))["error"]
    assert "no provider" in json.loads(run("datacircle_provider", {"slug": "nope"}))["error"]
    with pytest.raises(ValueError):
        run("nope", {})


def test_one_wait_on_429(stub):
    assert json.loads(run("datacircle_search_plans", {"query": "busy"}))["total"] == 1
    assert "429 twice" in json.loads(run("datacircle_search_plans", {"query": "always-busy"}))["error"]


def test_out_of_reach(monkeypatch):
    monkeypatch.setattr(openai_datacircle._api, "BASE_URL", "http://127.0.0.1:9/v1")
    assert "could not be reached" in json.loads(run("datacircle_list_apis"))["error"]


CALLS = [{"id": "call_0", "type": "function", "function": {"name": "datacircle_best_plans",
                                                         "arguments": '{"slug": "email-finder", "limit": 1}'}},
         {"id": "call_1", "type": "function", "function": {"name": "add_two_numbers", "arguments": '{"a": 1}'}},
         {"id": "call_2", "type": "custom", "custom": {"name": "grammar", "input": "x"}}]


def test_call(stub):
    message = call(CALLS[0])
    assert message["role"] == "tool" and message["tool_call_id"] == "call_0"
    assert json.loads(message["content"])["plans"][0]["provider"] == "Hunter"
    assert call(CALLS[1]) is None and call(CALLS[2]) is None
    assert [m["tool_call_id"] for m in call_all({"role": "assistant", "tool_calls": CALLS})] == ["call_0"]
    assert call_all(CALLS) == call_all({"tool_calls": CALLS}) and call_all(None) == [] and call_all({}) == []
    assert [m["tool_call_id"] for m in asyncio.run(acall_all(CALLS))] == ["call_0"]


def test_responses_items(stub):
    items = [{"type": "reasoning", "id": "r"},
             {"type": "function_call", "call_id": "c0", "name": "datacircle_provider", "arguments": '{"slug": "bright-data"}'},
             {"type": "function_call", "call_id": "c1", "name": "add_two_numbers", "arguments": "{}"}]
    outputs = call_outputs({"output": items})
    assert [(o["type"], o["call_id"]) for o in outputs] == [("function_call_output", "c0")]
    assert json.loads(outputs[0]["output"])["slug"] == "bright-data"
    assert call_output(items[2]) is None and call_outputs(items) == outputs and call_outputs({}) == []
    assert asyncio.run(acall_outputs(items)) == outputs
