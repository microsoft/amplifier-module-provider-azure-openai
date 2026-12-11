"""Configured Azure deployment listing, without management credentials or login."""

import json

import httpx
import openai
import pytest
from amplifier_core.llm_errors import ContextLengthError, InvalidRequestError, ProviderUnavailableError
from amplifier_core.message_models import ChatRequest, Message
from amplifier_module_provider_openai import OpenAIProvider

from amplifier_module_provider_azure_openai import _create_azure_provider
from amplifier_module_provider_azure_openai._model_listing import ModelFilters


def make(config):
    return _create_azure_provider(
        OpenAIProvider,
        base_url="https://azure.invalid/openai/v1/",
        api_key="test-key",
        config=config,
    )


def ids(models):
    return [m.id for m in models]


@pytest.mark.asyncio
async def test_configured_aliases_all_and_manual_source_without_client():
    config = {
        "deployments": ["production-chat", "Team/Custom:Q4", "legacy"],
        "default_model": "not-in-list",
    }
    p = make(config)
    config["deployments"].clear()
    assert ids(await p.list_models()) == ["Team/Custom:Q4", "legacy", "production-chat"]
    assert p._azure_client is None
    assert p.get_model_list_info()["source"] == "configured"
    assert all(
        m.context_window == 0 and m.max_output_tokens == 0 and not m.capabilities
        for m in await p.list_models()
    )
    assert ids(await p.list_models(filters={"include": ["TEAM/*"]})) == [
        "Team/Custom:Q4"
    ]
    assert ids(await p.list_models(filters={"exclude": ["legacy"]})) == [
        "Team/Custom:Q4",
        "production-chat",
    ]
    assert await p.list_models(filters={"include": []}) == []
    assert make({"deployments": []}).get_model_list_info()["source"] == "configured"
    assert await make({"deployments": []}).list_models() == []


@pytest.mark.asyncio
async def test_unsupported_does_not_invent_inherited_default_or_request_auth():
    p = make({})
    assert p.get_model_list_info()["source"] == "unsupported"
    with pytest.raises(ProviderUnavailableError, match="exact deployment"):
        await p.list_models()
    assert p._azure_client is None
    for key in ("default_model", "deployment_name", "default_deployment"):
        assert ids(await make({key: "arbitrary-alias"}).list_models()) == [
            "arbitrary-alias"
        ]


@pytest.mark.asyncio
async def test_gpt62_names_are_deployments_not_public_model_recommendations():
    # A customer can name any deployment after a public model. Neither the name
    # nor a newer similarly named deployment proves its underlying model.
    deployments = [
        "gpt-6-astra",
        "gpt-6.1-sol",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.3-astra",
        "gpt-6.3-astra-pro",  # Arbitrary deployment spelling, not a model claim.
        "production-chat",
    ]
    p = make({"deployments": deployments, "default_model": "gpt-6.1-sol"})
    models = await p.list_models()
    assert ids(models) == sorted(deployments)
    assert ids(await p.list_models(filters={})) == sorted(deployments)
    assert p.default_model == "gpt-6.1-sol"
    assert all(
        model.context_window == 0
        and model.max_output_tokens == 0
        and not model.capabilities
        for model in models
    )
    assert p._azure_client is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [
        "hidden-exact-deployment",
        "gpt-6-astra",
        "gpt-6.1-sol",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.3-astra",
    ],
)
async def test_filter_snapshot_replace_metadata_and_hidden_inference(deployment):
    cfg = {"include": ["prod*"], "exclude": []}
    p = make(
        {"deployments": ["prod", "dev"], "model_filters": cfg, "use_streaming": False}
    )
    cfg["include"].clear()
    assert ids(await p.list_models()) == ["prod"]
    assert ids(await p.list_models(filters=None)) == ["prod"]
    assert ids(await p.list_models(filters={})) == ["dev", "prod"]
    assert ids(await p.list_models(filters={"include": ["dev"]})) == ["dev"]
    info = p.get_model_list_info()
    info["default_filters"]["include"].clear()
    info["filters_schema"]["properties"].clear()
    assert p.get_model_list_info()["default_filters"]["include"] == ["prod*"]
    assert "include" in p.get_model_list_info()["filters_schema"]["properties"]
    calls = []

    def handler(request):
        calls.append(request)
        body = json.loads(request.content)
        assert body["model"] == deployment
        assert body["max_output_tokens"] == 100
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(
            200,
            json={
                "id": "r",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": body["model"],
                "output": [],
            },
        )

    p._azure_client = openai.AsyncOpenAI(
        api_key="test-key",
        base_url="https://azure.invalid/openai/v1/",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        await p.complete(
            ChatRequest(
                model=deployment,
                max_output_tokens=100,
                messages=[Message(role="user", content="test")],
            )
        )
        assert len(calls) == 1 and calls[0].url.path == "/openai/v1/responses"
    finally:
        await p.close()


@pytest.mark.parametrize("value", [None, "prod", [""], [1], [{}]])
def test_invalid_deployments(value):
    with pytest.raises((TypeError, ValueError)):
        make({"deployments": value})


@pytest.mark.parametrize(
    "value",
    [None, [], {"include": "*"}, {"exclude": [1]}, {"hide_dated": 1}, {"unknown": []}],
)
def test_invalid_filters(value):
    with pytest.raises((TypeError, ValueError)):
        make({"model_filters": value})


def test_common_vectors():
    fixture = ["Custom:Q4", "Custom:Q8", "future", "future-2099-01-01"]
    assert ModelFilters.parse({}).select(fixture) == sorted(fixture)
    assert ModelFilters.parse({"include": ["CUSTOM:*"], "exclude": ["*:q8"]}).select(
        fixture
    ) == ["Custom:Q4"]
    assert ModelFilters.parse({"hide_dated": True}).select(fixture) == [
        "Custom:Q4",
        "Custom:Q8",
        "future",
    ]
    assert ModelFilters.parse({"include": []}).select(fixture) == []


@pytest.mark.parametrize("selection", ["gpt-6.2-astra", "production-astra"])
def test_deployment_mapping_uses_shared_policy_but_preserves_wire_alias(selection):
    p = make({
        "default_model": selection,
        "deployment_mapping": {"gpt-6.2-astra": "production-astra"},
    })
    params = p._budget_params(ChatRequest(
        messages=[Message(role="user", content="test")],
        reasoning_effort="max",
    ))
    assert params["model"] == "production-astra"
    assert params["reasoning"]["effort"] == "max"
    assert p.default_model == selection
    assert p._azure_client is None


@pytest.mark.parametrize(
    "mapping",
    [None, [], {"": "prod"}, {"gpt-6.3-astra": ""}, {"gpt-6.3-astra": 1},
     {"gpt-6.3-astra": "prod", "gpt-6.2-astra": "prod"},
     {"gpt-6.3-astra": "gpt-6.2-astra", "gpt-6.2-astra": "prod"}],
)
def test_invalid_or_ambiguous_deployment_mapping(mapping):
    with pytest.raises(ValueError, match="deployment_mapping"):
        make({"deployment_mapping": mapping})


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_gpt63_mapped_alias_uses_exact_shared_efforts_and_limits(effort):
    from amplifier_module_provider_openai._capabilities import get_capabilities

    p = make({
        "default_model": "production-astra",
        "deployment_mapping": {"gpt-6.3-astra": "production-astra"},
        "enable_long_context": True,
    })
    request = ChatRequest(
        messages=[Message(role="user", content="test")],
        reasoning_effort=effort,
        max_output_tokens=128_000,
    )
    params = p._budget_params(request)
    assert params["model"] == "production-astra"
    assert params["reasoning"]["effort"] == effort
    assert p._budget_input_limit(params) == 922_000 - 4096
    caps = get_capabilities("gpt-6.3-astra")
    assert caps.context_window == 1_050_000
    assert caps.max_input_tokens == 922_000
    assert caps.max_output_tokens == 128_000
    assert p._azure_client is None


@pytest.mark.parametrize("effort", ["none", "minimal", "auto"])
def test_gpt63_mapped_alias_rejects_unsupported_efforts(effort):
    p = make({
        "default_model": "production-astra",
        "deployment_mapping": {"gpt-6.3-astra": "production-astra"},
    })
    with pytest.raises(InvalidRequestError, match="effort"):
        p._budget_params(ChatRequest(
            messages=[Message(role="user", content="test")],
            reasoning_effort=effort,
        ))
    assert p._azure_client is None


@pytest.mark.parametrize("extra", [
    {"reasoning": {"mode": "pro", "effort": "high"}},
    {"service_tier": "ultrafast"},
    {"extra_body": {"reasoning": {"effort": "none"}}},
])
def test_gpt63_alias_validates_final_overlay_and_continuation(extra):
    p = make({"deployment_mapping": {"gpt-6.3-astra": "prod"}})
    with pytest.raises(InvalidRequestError):
        p._prepare_gpt_6_params({"model": "prod", **extra})
    assert p._azure_client is None


@pytest.mark.parametrize("extras", [
    {"model": "prod"},
    {"extra_body": {"model": "prod"}},
])
def test_mapping_final_overlay_is_planned_without_mutating_config_or_request(extras):
    import copy

    config = {
        "default_model": "unmapped",
        "deployment_mapping": {"gpt-6.3-astra": "prod"},
        "extra_request_params": extras,
        "enable_long_context": True,
    }
    original = copy.deepcopy(config)
    p = make(config)
    request = ChatRequest(
        model="other", messages=[Message(role="user", content="test")],
        reasoning_effort="max", max_output_tokens=128_000,
    )
    params = p._budget_params(request)
    assert params["model"] == "prod"
    assert params.get("extra_body", {}).get("model", "prod") == "prod"
    assert params["reasoning"]["effort"] == "max"
    assert p._budget_input_limit(params) == 917_904
    with pytest.raises(ContextLengthError):
        p._budget_input_limit({**params, "max_output_tokens": 128_001})
    assert config == original
    assert request.model == "other"
    assert p.default_model == "unmapped"
    assert p._azure_client is None


@pytest.mark.asyncio
async def test_mapping_lists_only_exact_configured_deployments_without_claiming_limits():
    from amplifier_module_provider_azure_openai import AzureOpenAIProvider

    for p in (make({"deployment_mapping": {"gpt-6.3-astra": "prod"}}),
              AzureOpenAIProvider({"deployment_mapping": {"gpt-6.3-astra": "prod"}})):
        models = await p.list_models()
        assert ids(models) == ["prod"]
        assert models[0].context_window == 0
        assert models[0].max_output_tokens == 0
        assert not models[0].capabilities


def test_mapping_unlisted_model_is_exact_pass_through_not_default_redirect():
    p = make({
        "deployment_mapping": {"gpt-6.3-astra": "prod"},
        "default_deployment": "fallback",
    })
    params = p._budget_params(ChatRequest(
        model="Team/Custom:Q4", messages=[Message(role="user", content="test")],
    ))
    assert params["model"] == "Team/Custom:Q4"


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["gpt-6.3-astra", "production-astra"])
@pytest.mark.parametrize("continued", [False, True])
async def test_gpt63_mock_transport_preserves_deployment_and_unknown_cost(selection, continued):
    calls = []
    costs = []
    p = make({
        "deployment_mapping": {"gpt-6.3-astra": "production-astra"},
        "use_streaming": False,
        "max_retries": 0,
        "extra_request_params": {"service_tier": "priority"},
    })
    p._add_cost = costs.append

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        assert body["model"] == "production-astra"
        assert body["reasoning"]["effort"] == "max"
        assert body["service_tier"] == "priority"
        assert request.url.path == "/openai/v1/responses"
        incomplete = continued and len(calls) == 1
        return httpx.Response(200, json={
            "id": "r", "object": "response", "created_at": 0,
            "status": "incomplete" if incomplete else "completed",
            "incomplete_details": {"reason": "max_output_tokens"} if incomplete else None,
            "model": "gpt-6.3-astra", "output": [],
            "usage": {"input_tokens": 100, "output_tokens": 1, "total_tokens": 101},
        })

    p._azure_client = openai.AsyncOpenAI(
        api_key="test-key", base_url="https://azure.invalid/openai/v1/",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        response = await p.complete(ChatRequest(
            model=selection,
            messages=[Message(role="user", content="test")],
            reasoning_effort="max",
            max_output_tokens=100,
        ))
        assert len(calls) == (2 if continued else 1)
        assert response.usage.cost_usd is None
        assert not any(cost is not None for cost in costs)
    finally:
        await p.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("deployment", ["production-astra", "o3-mini"])
@pytest.mark.parametrize("select_alias", [False, True])
@pytest.mark.parametrize("retry_truncated", [False, True])
async def test_truncated_function_call_recovery_uses_mapped_model_cap(
    deployment, select_alias, retry_truncated
):
    """A deployment's spelling cannot lower its explicitly declared model cap."""
    from amplifier_module_provider_openai._response_handling import FunctionCallTruncationError

    calls = []
    p = make({
        "deployment_mapping": {"gpt-6.3-astra": deployment},
        "use_streaming": False,
        "max_retries": 0,
    })

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        assert body["model"] == deployment
        assert body["max_output_tokens"] == (100_000 if len(calls) == 1 else 128_000)
        assert request.url.path == "/openai/v1/responses"
        incomplete = len(calls) == 1 or retry_truncated
        return httpx.Response(200, json={
            "id": f"r{len(calls)}", "object": "response", "created_at": 0,
            "status": "incomplete" if incomplete else "completed",
            "incomplete_details": {"reason": "max_output_tokens"} if incomplete else None,
            "model": "gpt-6.3-astra",
            "output": [{
                "type": "function_call",
                "id": "fc_discard" if incomplete else "fc_complete",
                "call_id": "call_discard" if incomplete else "call_complete",
                "name": "lookup",
                "arguments": '{"query":' if incomplete else '{"query":"safe"}',
                "status": "incomplete" if incomplete else "completed",
            }],
            "usage": {"input_tokens": 100, "output_tokens": 1, "total_tokens": 101},
        })

    p._azure_client = openai.AsyncOpenAI(
        api_key="test-key", base_url="https://azure.invalid/openai/v1/",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    request = ChatRequest(
        model=deployment if select_alias else "gpt-6.3-astra",
        messages=[Message(role="user", content="test")],
        max_output_tokens=100_000,
    )
    try:
        if retry_truncated:
            # A correct canonical ceiling must not become unbounded retries or
            # surface either attempt's truncated arguments as executable.
            with pytest.raises(FunctionCallTruncationError, match="raised-budget retry"):
                await p.complete(request)
        else:
            response = await p.complete(request)
            assert len(response.tool_calls) == 1
            assert response.tool_calls[0].id == "call_complete"
            assert response.tool_calls[0].arguments == {"query": "safe"}
            assert response.usage.cost_usd is None
        assert len(calls) == 2
        # Retry the original input, never carry truncated executable arguments.
        assert calls[1]["input"] == calls[0]["input"]
        assert request.max_output_tokens == 100_000
    finally:
        await p.close()
