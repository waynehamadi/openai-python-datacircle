"""Each tool on the live API, https://api.datacircle.dev/v1: run with DATACIRCLE_LIVE=1."""

import json
import os

import pytest

from openai_datacircle import _api, call, call_output, run

pytestmark = pytest.mark.skipif(os.environ.get("DATACIRCLE_LIVE") != "1", reason="DATACIRCLE_LIVE=1 calls the live API")


def test_live(monkeypatch):
    monkeypatch.setattr(_api, "BASE_URL", "https://api.datacircle.dev/v1")
    apis = json.loads(run("datacircle_list_apis", {"query": "email finder", "limit": 3}))
    assert apis["total"] >= 1 and apis["apis"][0]["slug"] and len(apis["apis"]) <= 3
    best = json.loads(run("datacircle_best_plans", {"slug": "email-finder", "limit": 3}))
    assert 1 <= len(best["plans"]) <= 3 and all(plan["provider"] and plan.get("page") for plan in best["plans"])
    plans = json.loads(run("datacircle_search_plans", {"api": "email-finder", "sort": "price", "limit": 2}))
    assert plans["total"] >= 1 and len(plans["plans"]) <= 2
    slug = _api.slug(best["plans"][0]["provider"])
    provider = json.loads(run("datacircle_provider", {"slug": best["plans"][0]["provider"]}))
    assert provider["slug"] == slug and provider["apis"] and "plans" in provider["apis"][0]
    refused = json.loads(run("datacircle_best_plans", {"slug": "no-such-api"}))
    assert "answered 404" in refused["error"] and "email-finder" in refused["error"]
    message = call({"id": "c", "function": {"name": "datacircle_provider", "arguments": json.dumps({"slug": slug})}})
    assert json.loads(message["content"])["slug"] == slug
    output = call_output({"type": "function_call", "call_id": "c", "name": "datacircle_list_apis", "arguments": "{}"})
    assert json.loads(output["output"])["total"] > 100
    strict = json.loads(run("datacircle_search_plans", {"api": "email-finder", "query": None, "sort": None, "limit": 1,
                                                         "offset": None}))
    assert strict["total"] >= 1 and len(strict["plans"]) == 1
