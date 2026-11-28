"""The tools through the openai library itself, on the stand-in model and API (conftest.py): each way the library sends
tools and gives back the model's calls, with the four beside an app's own tool. The model calls the four and
add_two_numbers in one turn; the test reads the results it was sent back, then its answer."""

import asyncio
import json

import openai
import pytest

from conftest import OWN_TOOL, add_two_numbers
from openai_datacircle import (
    TOOL_NAMES,
    acall,
    acall_all,
    acall_outputs,
    call,
    call_all,
    call_outputs,
    datacircle_tools,
    responses_tools,
)

VERSION = tuple(int(part) for part in openai.__version__.split(".")[:2])
QUESTION = [{"role": "user", "content": "Who is best for email-finder?"}]
OWN_RESPONSES_TOOL = {"type": "function", **OWN_TOOL["function"]}


def check(stub, answer):
    """The results the model was sent: one for each call of the first turn, each read from the API."""
    sent = stub.results()
    assert sorted(sent) == [f"call_{index}" for index in range(5)]
    assert json.loads(sent["call_0"])["apis"][0]["slug"] == "email-finder"
    assert json.loads(sent["call_1"])["plans"][0]["provider"] == "Hunter"
    assert json.loads(sent["call_2"])["total"] == 1
    assert json.loads(sent["call_3"])["slug"] == "bright-data"
    assert sent["call_4"] == "3"
    assert ("/v1/plans", {"query": "bright data", "sort": "price"}) in [seen[:2] for seen in stub.seen]
    assert answer.startswith("read: call_0=")
    assert [path for path, _ in stub.bodies][-2:] in (["/v1/chat/completions"] * 2, ["/v1/responses"] * 2)


def chat(openai_client):
    """Where parse() and stream() are: client.chat.completions from openai 1.92.0 on, client.beta.chat.completions before."""
    return openai_client.chat.completions if VERSION >= (1, 92) else openai_client.beta.chat.completions


def client(stub):
    return openai.OpenAI(base_url=stub.url + "/v1", api_key="none", max_retries=0)


def aclient(stub):
    return openai.AsyncOpenAI(base_url=stub.url + "/v1", api_key="none", max_retries=0)


def own_message(tool_call):
    return {"role": "tool", "tool_call_id": tool_call.id, "content": add_two_numbers(tool_call.function.arguments)}


def test_chat_create(stub):
    openai_client = client(stub)
    messages = list(QUESTION)
    tools = [*datacircle_tools(), OWN_TOOL]
    message = openai_client.chat.completions.create(model="m", messages=messages, tools=tools).choices[0].message
    while message.tool_calls:
        messages.append(message)
        messages.extend(call(tool_call) or own_message(tool_call) for tool_call in message.tool_calls)
        message = openai_client.chat.completions.create(model="m", messages=messages, tools=tools).choices[0].message
    sent = stub.bodies[0][1]["tools"]
    assert sent[:4] == datacircle_tools() and sent[4] == OWN_TOOL
    check(stub, message.content)


def test_chat_call_all(stub):
    openai_client = client(stub)
    messages = list(QUESTION)
    message = openai_client.chat.completions.create(model="m", messages=messages, tools=datacircle_tools()).choices[0].message
    messages.append(message)
    messages.extend(call_all(message))
    messages.extend(own_message(tool_call) for tool_call in message.tool_calls if tool_call.function.name not in TOOL_NAMES)
    answer = openai_client.chat.completions.create(model="m", messages=messages, tools=datacircle_tools()).choices[0].message
    check(stub, answer.content)


def test_chat_parse_strict(stub):
    openai_client = client(stub)
    messages = list(QUESTION)
    tools = [*datacircle_tools(strict=True), OWN_TOOL]
    message = chat(openai_client).parse(model="m", messages=messages, tools=tools).choices[0].message
    assert message.tool_calls[2].function.parsed_arguments["limit"] is None
    messages.append(message)
    messages.extend(call(tool_call) or own_message(tool_call) for tool_call in message.tool_calls)
    answer = chat(openai_client).parse(model="m", messages=messages, tools=tools).choices[0].message
    assert stub.bodies[0][1]["tools"][:4] == datacircle_tools(strict=True)
    check(stub, answer.content)


@pytest.mark.parametrize("strict", [False, True])
def test_chat_stream_helper(stub, strict):
    openai_client = client(stub)
    messages = list(QUESTION)
    tools = [*datacircle_tools(strict=strict), OWN_TOOL]
    while True:
        with chat(openai_client).stream(model="m", messages=messages, tools=tools) as stream:
            message = stream.get_final_completion().choices[0].message
        if not message.tool_calls:
            break
        messages.append(message)
        messages.extend(call(tool_call) or own_message(tool_call) for tool_call in message.tool_calls)
    check(stub, message.content)


def test_chat_create_streamed(stub):
    """create(stream=True), the chunks put together as the app does: call_all takes the calls as dicts."""
    openai_client = client(stub)
    messages = list(QUESTION)
    calls, text = {}, ""
    for chunk in openai_client.chat.completions.create(model="m", messages=messages, tools=datacircle_tools(), stream=True):
        delta = chunk.choices[0].delta
        text += delta.content or ""
        for part in delta.tool_calls or []:
            made = calls.setdefault(part.index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            made["id"] += part.id or ""
            made["function"]["name"] += (part.function.name or "") if part.function else ""
            made["function"]["arguments"] += (part.function.arguments or "") if part.function else ""
    tool_calls = [calls[index] for index in sorted(calls)]
    messages.append({"role": "assistant", "content": text or None, "tool_calls": tool_calls})
    messages.extend(call_all(tool_calls))
    messages.extend({"role": "tool", "tool_call_id": made["id"], "content": add_two_numbers(made["function"]["arguments"])}
                    for made in tool_calls if made["function"]["name"] not in TOOL_NAMES)
    answer = openai_client.chat.completions.create(model="m", messages=messages, tools=datacircle_tools())
    check(stub, answer.choices[0].message.content)


def test_chat_async(stub):
    async def chat():
        openai_client = aclient(stub)
        messages = list(QUESTION)
        tools = [*datacircle_tools(), OWN_TOOL]
        completion = await openai_client.chat.completions.create(model="m", messages=messages, tools=tools)
        message = completion.choices[0].message
        messages.append(message)
        messages.extend(await acall_all(message))
        messages.extend(own_message(tool_call) for tool_call in message.tool_calls if tool_call.function.name not in TOOL_NAMES)
        assert await acall(message.tool_calls[4]) is None
        completion = await openai_client.chat.completions.create(model="m", messages=messages, tools=tools)
        return completion.choices[0].message.content
    check(stub, asyncio.run(chat()))


def own_outputs(response):
    return [{"type": "function_call_output", "call_id": item.call_id, "output": add_two_numbers(item.arguments)}
            for item in response.output if item.type == "function_call" and item.name == "add_two_numbers"]


@pytest.mark.parametrize("strict", [False, True])
def test_responses_create(stub, strict):
    openai_client = client(stub)
    given = list(QUESTION)
    tools = [*responses_tools(strict=strict), OWN_RESPONSES_TOOL]
    response = openai_client.responses.create(model="m", input=given, tools=tools)
    while any(item.type == "function_call" for item in response.output):
        given += response.output
        given += call_outputs(response) + own_outputs(response)
        response = openai_client.responses.create(model="m", input=given, tools=tools)
    assert stub.bodies[0][1]["tools"][:4] == responses_tools(strict=strict)
    check(stub, response.output_text)


def test_responses_parse(stub):
    openai_client = client(stub)
    given = list(QUESTION)
    tools = [*responses_tools(strict=True), OWN_RESPONSES_TOOL]
    response = openai_client.responses.parse(model="m", input=given, tools=tools)
    assert response.output[2].parsed_arguments["sort"] == "price"
    given += response.output
    given += call_outputs(response) + own_outputs(response)
    check(stub, openai_client.responses.parse(model="m", input=given, tools=tools).output_text)


def test_responses_stream(stub):
    openai_client = client(stub)
    given = list(QUESTION)
    tools = [*responses_tools(), OWN_RESPONSES_TOOL]
    while True:
        with openai_client.responses.stream(model="m", input=given, tools=tools) as stream:
            response = stream.get_final_response()
        if not any(item.type == "function_call" for item in response.output):
            break
        given += response.output
        given += call_outputs(response) + own_outputs(response)
    check(stub, response.output_text)


def test_responses_async(stub):
    async def respond():
        openai_client = aclient(stub)
        given = list(QUESTION)
        tools = [*responses_tools(), OWN_RESPONSES_TOOL]
        response = await openai_client.responses.create(model="m", input=given, tools=tools)
        given += response.output
        given += await acall_outputs(response) + own_outputs(response)
        return (await openai_client.responses.create(model="m", input=given, tools=tools)).output_text
    check(stub, asyncio.run(respond()))


RUNNER = VERSION >= (3, 31)


@pytest.mark.skipif(not RUNNER, reason="ResponsesToolRunner is in openai 3.31.0 and later")
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_tool_runner(stub, stream, strict):
    from openai.lib.responses_tool_runner import RegisteredFunction, ResponsesToolRunner

    from openai_datacircle import registered_functions
    own = RegisteredFunction(tool=OWN_RESPONSES_TOOL, execute=add_two_numbers)
    tool_runner = ResponsesToolRunner(functions=[*registered_functions(strict=strict), own])
    response = tool_runner.run(client(stub), {"model": "m", "input": QUESTION, "store": False}, max_steps=4, stream=stream)
    assert stub.bodies[0][1]["tools"][:4] == responses_tools(strict=strict)
    check(stub, response.output_text)


@pytest.mark.skipif(not RUNNER, reason="AsyncResponsesToolRunner is in openai 3.31.0 and later")
@pytest.mark.parametrize("stream", [False, True])
def test_async_tool_runner(stub, stream):
    from openai.lib.responses_tool_runner import AsyncRegisteredFunction, AsyncResponsesToolRunner

    from openai_datacircle import async_registered_functions

    async def own(arguments):
        return add_two_numbers(arguments)

    async def respond():
        functions = [*async_registered_functions(), AsyncRegisteredFunction(tool=OWN_RESPONSES_TOOL, execute=own)]
        return await AsyncResponsesToolRunner(functions=functions).run(
            aclient(stub), {"model": "m", "input": QUESTION, "store": False}, max_steps=4, stream=stream)
    check(stub, asyncio.run(respond()).output_text)


def test_runner_needs_a_recent_openai():
    from openai_datacircle import registered_functions
    if RUNNER:
        assert len(registered_functions(["datacircle_provider"])) == 1
    else:
        with pytest.raises(ImportError, match="3.31.0"):
            registered_functions()
