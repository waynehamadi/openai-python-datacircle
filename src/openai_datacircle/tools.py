"""Tools for the official OpenAI Python library on Datacircle's open API, https://api.datacircle.dev/v1: no key, no account.

The tools are function tools for client.chat.completions (create, parse, stream) and client.responses (create, parse,
stream), on OpenAI or any server that speaks its API. The app runs the calls the model returns: call() and call_all()
give the tool messages of Chat Completions, call_output() and call_outputs() the function_call_output items of Responses,
and registered_functions() hands the four to the library's own ResponsesToolRunner. A tool makes one HTTPS GET and gives
the model the API's answer as JSON text. A refusal (an unknown slug, an argument out of range, the API out of reach) is
the JSON text {"error": the API's words}, so the model can call again and the chat goes on. Not every server holds a
model to a tool's schema, so each tool checks its arguments before any call.
"""

import asyncio
import copy
import json
import urllib.parse
from typing import Any, Dict, List, Mapping, Optional, Sequence

from openai_datacircle import _api


def _text(answer: Any) -> str:
    return json.dumps(answer, ensure_ascii=False)


def _best(plans: Any) -> Optional[Dict[str, Any]]:
    """A provider's best plan on an API: its lowest rank, a plan with no score having none."""
    ranked = sorted(plans, key=lambda plan: plan.get("rank") if isinstance(plan.get("rank"), (int, float)) else float("inf"))
    return _api.brief(ranked[0], ["plan", "score", "perThousand", "page"]) if ranked else None


def _list_apis(query: Any = None, limit: Any = None) -> Dict[str, Any]:
    count = _api.whole("limit", limit, 1, 200) or 20
    apis = _api.get("/apis")
    words = [word for word in str(query or "").lower().replace("-", " ").split() if word]
    held = []
    for index, api in enumerate(apis):
        name = f"{api.get('api', '')} {str(api.get('slug', '')).replace('-', ' ')}".lower()
        matched = sum(word in name for word in words)
        if matched or not words:
            held.append((-matched, index, api))
    found = [_api.brief(api, _api.API_KEYS) for _, _, api in sorted(held, key=lambda h: h[:2])]
    return {"total": len(found), "apis": found[:count]}


def _best_plans(slug: Any = None, limit: Any = None) -> Dict[str, Any]:
    made = _api.slug(slug)
    if not made:
        raise _api.DatacircleError("Give an API's slug, like 'email-finder': datacircle_list_apis gives every slug")
    answer = _api.get(f"/apis/{urllib.parse.quote(made)}/best", {"limit": _api.whole("limit", limit, 1, 50)})
    return {**answer, "plans": [_api.brief(plan) for plan in answer.get("plans") or []]}


def _search_plans(api: Any = None, query: Any = None, sort: Any = None, limit: Any = None, offset: Any = None) -> Dict[str, Any]:
    order = str(sort).strip().lower() if sort not in (None, "") else None
    if order is not None and order not in ("score", "provider", "price"):
        raise _api.DatacircleError(f"sort must be score, provider or price, not {sort!r}")
    params = {"api": api, "query": query, "sort": order, "limit": _api.whole("limit", limit, 1, 50),
              "offset": _api.whole("offset", offset, 0)}
    answer = _api.get("/plans", params)
    return {**answer, "plans": [_api.brief(plan) for plan in answer.get("plans") or []]}


def _provider(slug: Any = None) -> Dict[str, Any]:
    made = _api.slug(slug)
    if not made:
        raise _api.DatacircleError("Give a provider's slug or name, like 'bright-data' or 'Bright Data'")
    answer = _api.get(f"/providers/{urllib.parse.quote(made)}")
    apis = [{**_api.brief(entry, ["api", "slug", "rank", "bestPage"]), "plans": len(entry.get("plans") or []),
             "best": _best(entry.get("plans") or [])} for entry in answer.get("apis") or []]
    return {**answer, "apis": apis}


_PRICE = "perThousand is a plan's price of 1,000 items in dollars, pay the plan's whole price in its currency."
_LIMIT = {"type": "integer", "minimum": 1, "maximum": 50, "description": "How many plans to give, 1 to 50. 10 when left out."}

# Each tool: what the model reads of it, and the function that answers it. The schemas use only what OpenAI's strict mode
# and the servers that copy its API take: type, description, enum, minimum, maximum, required.
_TOOLS: Dict[str, Dict[str, Any]] = {
    "datacircle_list_apis": {
        "run": _list_apis,
        "description": "Lists the GTM APIs on Datacircle's sheet (https://datacircle.dev), with each API's slug, how many plans "
                       "and providers it has and its best plan. Call it to find an API's slug when you don't know it. Gives "
                       "total, the APIs found, and apis, up to limit of them.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Words of the API's name or slug, like 'email' or 'linkedin profile'. "
                                                       "The APIs that hold the most of them come first, in the sheet's order "
                                                       "when left out."},
            "limit": {"type": "integer", "minimum": 1, "maximum": 200,
                      "description": "How many APIs to give, 1 to 200. 20 when left out, of about 170."}}},
    },
    "datacircle_best_plans": {
        "run": _best_plans,
        "description": "Gives an API's plans best first by their score out of 100 on Datacircle's benchmark "
                       "(https://datacircle.dev), each with its rank, provider, plan, $ per 1,000 calls and its page: the "
                       "best providers of an API. " + _PRICE,
        "parameters": {"type": "object", "properties": {
            "slug": {"type": "string", "description": "The API's slug, like 'email-finder' or 'linkedin-profile', as "
                                                      "datacircle_list_apis gives it."},
            "limit": _LIMIT}, "required": ["slug"]},
    },
    "datacircle_search_plans": {
        "run": _search_plans,
        "description": "Searches every plan on Datacircle's sheet (https://datacircle.dev), or one API's, by provider or plan "
                       "name, sorted by score, provider or price. Gives total, offset and up to limit plans. " + _PRICE,
        "parameters": {"type": "object", "properties": {
            "api": {"type": "string", "description": "Only this API's plans, by its name or slug, like 'email-finder'. A "
                                                     "provider's name goes in query, never here. Every API when left out."},
            "query": {"type": "string", "description": "Words that must all appear in the provider's or plan's name, like "
                                                       "'bright data'."},
            "sort": {"type": "string", "enum": ["score", "provider", "price"],
                     "description": "score (best first, the default), provider (A to Z) or price ($ per 1,000, lowest first)."},
            "limit": _LIMIT,
            "offset": {"type": "integer", "minimum": 0, "description": "How many found plans to skip first. 0 when left out."}}},
    },
    "datacircle_provider": {
        "run": _provider,
        "description": "Gives each API one provider sells and its rank on each on Datacircle's benchmark "
                       "(https://datacircle.dev), with its best plan there.",
        "parameters": {"type": "object", "properties": {
            "slug": {"type": "string", "description": "The provider's slug, like 'bright-data', or its name, like 'Bright "
                                                      "Data', which is made a slug."}}, "required": ["slug"]},
    },
}
TOOL_NAMES = list(_TOOLS)


def _names(tool_names: Optional[Sequence[str]]) -> List[str]:
    if isinstance(tool_names, str):
        raise TypeError("tool_names is a list of names, like ['datacircle_best_plans']")
    for name in tool_names or []:
        if name not in _TOOLS:
            raise ValueError(f"Datacircle has no tool {name!r}: its tools are {', '.join(TOOL_NAMES)}")
    return TOOL_NAMES if tool_names is None else list(tool_names)


def _parameters(name: str, strict: bool) -> Dict[str, Any]:
    """A tool's JSON schema. Strict mode wants every argument in required and no other: one the model may leave out
    takes null as well, which the tool reads as left out."""
    parameters = copy.deepcopy(_TOOLS[name]["parameters"])
    if not strict:
        return parameters
    properties = {}
    for key, spec in parameters["properties"].items():
        if key in parameters.get("required", []):
            properties[key] = spec
        else:
            kept = {field: value for field, value in spec.items() if field != "description"}
            properties[key] = {"anyOf": [kept, {"type": "null"}], "description": spec["description"]}
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def datacircle_tools(tool_names: Optional[Sequence[str]] = None, *, strict: bool = False) -> List[Dict[str, Any]]:
    """The tools for Chat Completions: client.chat.completions.create(model=..., messages=..., tools=datacircle_tools()),
    or beside one's own: tools=[*datacircle_tools(), my_tool]. strict=True gives them in strict mode, which
    client.chat.completions.parse() needs. tool_names keeps some of them only, in their order here; all four when left
    out. Each is a new dict, so an app may change its copy."""
    tools = []
    for name in _names(tool_names):
        function = {"name": name, "description": _TOOLS[name]["description"], "parameters": _parameters(name, strict)}
        tools.append({"type": "function", "function": {**function, "strict": True} if strict else function})
    return tools


def responses_tools(tool_names: Optional[Sequence[str]] = None, *, strict: bool = False) -> List[Dict[str, Any]]:
    """The tools for the Responses API: client.responses.create(model=..., input=..., tools=responses_tools()). strict
    is always given, as the Responses API holds a tool to strict mode when it is left out."""
    return [{"type": "function", **tool["function"], "strict": strict}
            for tool in datacircle_tools(tool_names, strict=strict)]


def run(name: str, arguments: Any = None) -> str:
    """What a tool gives the model for these arguments, as JSON text: the API's answer, or {"error": its words}.
    arguments is a mapping or its JSON text; the ones the tool doesn't take are left out, and null ones too."""
    if name not in _TOOLS:
        raise ValueError(f"Datacircle has no tool {name!r}: its tools are {', '.join(TOOL_NAMES)}")
    if isinstance(arguments, bytes):
        arguments = arguments.decode("utf-8", "replace")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except ValueError:
            return _text({"error": f"the arguments are no JSON object: {arguments[:200]!r}"})
    if arguments is not None and not isinstance(arguments, Mapping):
        return _text({"error": f"the arguments are no JSON object: {str(arguments)[:200]!r}"})
    given = dict(arguments or {})
    taken = _TOOLS[name]["parameters"]["properties"]
    try:
        return _text(_TOOLS[name]["run"](**{key: given.get(key) for key in taken}))
    except _api.DatacircleError as error:
        return _text({"error": str(error)})


def _field(item: Any, key: str) -> Any:
    return item.get(key) if isinstance(item, Mapping) else getattr(item, key, None)


def _named(tool_call: Any) -> Optional[str]:
    """The tool's name in a tool call (the library's ChatCompletionMessageToolCall, or a dict of its shape): one of ours."""
    name = _field(_field(tool_call, "function"), "name")
    return name if name in _TOOLS else None


def call(tool_call: Any) -> Optional[Dict[str, str]]:
    """The tool message for one tool call the model returned (one of completion.choices[0].message.tool_calls, or a
    dict of its shape), to append to the messages: {"role": "tool", "tool_call_id": its id, "content": the JSON text}.
    None when the call is for a tool that is not one of these four, so the app runs its own."""
    name = _named(tool_call)
    if name is None:
        return None
    return {"role": "tool", "tool_call_id": _field(tool_call, "id"),
            "content": run(name, _field(_field(tool_call, "function"), "arguments"))}


def _calls(message_or_calls: Any) -> Sequence[Any]:
    """A reply's tool calls, from its message (or a dict of its shape) or from the list itself."""
    if message_or_calls is None:
        return []
    if isinstance(message_or_calls, (list, tuple)):
        return message_or_calls
    return _field(message_or_calls, "tool_calls") or []


def call_all(message_or_calls: Any) -> List[Dict[str, str]]:
    """The tool messages for the calls of these four tools in a reply (its message, or its tool_calls), in their order.
    Calls of other tools are left out, for the app to run."""
    return [message for message in (call(tool_call) for tool_call in _calls(message_or_calls)) if message is not None]


async def acall(tool_call: Any) -> Optional[Dict[str, str]]:
    """call() for AsyncOpenAI: its HTTPS GET runs in a thread, so the event loop goes on."""
    if _named(tool_call) is None:
        return None
    return await asyncio.to_thread(call, tool_call)


async def acall_all(message_or_calls: Any) -> List[Dict[str, str]]:
    """call_all() for AsyncOpenAI: the calls run at once, their messages in the calls' order."""
    messages = await asyncio.gather(*(acall(tool_call) for tool_call in _calls(message_or_calls)))
    return [message for message in messages if message is not None]


def call_output(item: Any) -> Optional[Dict[str, str]]:
    """For the Responses API: the function_call_output input item for one function_call item of response.output (or a
    dict of its shape), {"type": "function_call_output", "call_id": its call_id, "output": the JSON text}. None for any
    other item, or a call of a tool that is not one of these four."""
    name = _field(item, "name")
    if _field(item, "type") != "function_call" or name not in _TOOLS:
        return None
    return {"type": "function_call_output", "call_id": _field(item, "call_id"), "output": run(name, _field(item, "arguments"))}


def _items(response_or_output: Any) -> Sequence[Any]:
    return response_or_output if isinstance(response_or_output, (list, tuple)) else _field(response_or_output, "output") or []


def call_outputs(response_or_output: Any) -> List[Dict[str, str]]:
    """The function_call_output items for the calls of these four tools in a response (or its output list), in their
    order. Other items and calls of other tools are left out, for the app to run."""
    return [output for output in (call_output(item) for item in _items(response_or_output)) if output is not None]


async def acall_outputs(response_or_output: Any) -> List[Dict[str, str]]:
    """call_outputs() for AsyncOpenAI: the calls run at once, in threads, their items in the calls' order."""
    outputs = await asyncio.gather(*(asyncio.to_thread(call_output, item) for item in _items(response_or_output)))
    return [output for output in outputs if output is not None]


def _runner() -> Any:
    try:
        from openai.lib import responses_tool_runner
    except ImportError:
        raise ImportError("ResponsesToolRunner is in openai 3.31.0 and later: pip install -U openai") from None
    return responses_tool_runner


def registered_functions(tool_names: Optional[Sequence[str]] = None, *, strict: bool = False) -> List[Any]:
    """The tools as the library's RegisteredFunction, for its own tool loop:
    ResponsesToolRunner(functions=[*registered_functions(), my_function]).run(client, {"model": ..., "input": ...}).
    Each runs its call and gives the model its JSON text; none shares state with another, so each is independent."""
    made = _runner().RegisteredFunction
    return [made(tool=tool, execute=lambda arguments, name=tool["name"]: run(name, arguments), independent=True)
            for tool in responses_tools(tool_names, strict=strict)]


def async_registered_functions(tool_names: Optional[Sequence[str]] = None, *, strict: bool = False) -> List[Any]:
    """registered_functions() for AsyncResponsesToolRunner: each call's HTTPS GET runs in a thread."""
    made = _runner().AsyncRegisteredFunction

    def execute(name: str) -> Any:
        async def execute_one(arguments: Any) -> str:
            return await asyncio.to_thread(run, name, arguments)
        return execute_one
    return [made(tool=tool, execute=execute(tool["name"]), independent=True)
            for tool in responses_tools(tool_names, strict=strict)]


__all__: List[str] = ["TOOL_NAMES", "acall", "acall_all", "acall_outputs", "async_registered_functions", "call",
                      "call_all", "call_output", "call_outputs", "datacircle_tools", "registered_functions",
                      "responses_tools", "run"]
