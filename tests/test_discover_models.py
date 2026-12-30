"""Canonical listing uses current endpoint evidence, never fabricated fallbacks."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import openai
import pytest
from amplifier_core.llm_errors import (
    AuthenticationError,
    LLMError,
    LLMTimeoutError,
    ProviderUnavailableError,
)
from amplifier_core.message_models import ChatRequest, Message, ToolSpec

from openai.pagination import AsyncCursorPage, PageInfo
from openai.types import Model

from amplifier_module_provider_chat_completions import (
    MAX_MODEL_DISCOVERY_PAGES,
    ChatCompletionsProvider,
)


def provider_for(handler, **config):
    provider = ChatCompletionsProvider(
        config={
            "base_url": "https://endpoint.invalid/custom/v1",
            "api_key": "test-account-key",
            "model": "configured-not-in-api",
            "max_retries": 0,
            **config,
        }
    )
    # Exercise the public SDK transport, without reading credentials or networking.
    provider._client = openai.AsyncOpenAI(
        base_url=provider._base_url,
        api_key=provider._api_key,
        default_headers={"X-Discovery-Tenant": "test-tenant"},
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return provider


def wire_models(*ids):
    return {"object": "list", "data": [{"id": mid, "object": "model"} for mid in ids]}


def model_ids(result):
    # Existing public ModelInfo serialization must remain JSON-compatible.
    json.dumps([m.model_dump(mode="json") for m in result])
    return [m.id for m in result]


@pytest.mark.asyncio
async def test_gpt_6_3_is_endpoint_inventory_not_a_fabricated_model(monkeypatch):
    monkeypatch.delenv("CHAT_COMPLETIONS_BASE_URL", raising=False)
    responses = [wire_models("gpt-6.3-astra"), wire_models()]
    provider = provider_for(
        lambda request: httpx.Response(200, json=responses.pop(0)),
        default_model="gpt-6.3-astra",
    )
    try:
        result = await provider.list_models()
        assert model_ids(result) == ["gpt-6.3-astra"]
        # An arbitrary compatible endpoint is not evidence of OpenAI API limits.
        assert result[0].context_window == 0
        assert result[0].max_output_tokens == 0
        assert result[0].capabilities == []
        assert await provider.list_models() == []
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_gpt_6_3_explicit_chat_options_reach_sdk_http_wire(monkeypatch, streaming):
    """New IDs need no allowlist; endpoint-specific options stay explicit."""
    monkeypatch.delenv("CHAT_COMPLETIONS_BASE_URL", raising=False)
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        if streaming:
            chunk = {
                "id": "chatcmpl-astra",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "gpt-6.3-astra",
                "choices": [
                    {"index": 0, "delta": {"content": "ready"}, "finish_reason": "stop"}
                ],
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-astra",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-6.3-astra",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ready"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    provider = provider_for(
        handler,
        use_streaming=streaming,
        extra_request_params={
            "reasoning_effort": "max",
            "max_completion_tokens": 32000,
            "service_tier": "fast",
        },
    )
    try:
        response = await provider.complete(
            ChatRequest(
                model="gpt-6.3-astra",
                messages=[Message(role="user", content="Check readiness")],
                tools=[ToolSpec(name="check", parameters={"type": "object", "properties": {}})],
            )
        )
        assert response.text == "ready"
        assert len(bodies) == 1
        body = bodies[0]
        assert body["model"] == "gpt-6.3-astra"
        assert body["stream"] is streaming
        assert body["reasoning_effort"] == "max"
        assert body["max_completion_tokens"] == 32000
        assert body["service_tier"] == "fast"
        assert body["tools"][0]["function"]["name"] == "check"
        assert "max_tokens" not in body
        assert "temperature" not in body
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_current_endpoint_ids_ignore_selection_and_refresh_every_call(monkeypatch):
    monkeypatch.delenv("CHAT_COMPLETIONS_BASE_URL", raising=False)
    requests = []
    responses = [
        wire_models("account-a", "account-b"),
        wire_models(),
        wire_models("account-c"),
    ]

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=responses.pop(0))

    provider = provider_for(
        handler,
        default_model="another-configured-default",
        reasoning_effort="high",
        priority=7,
    )
    try:
        assert model_ids(await provider.list_models()) == ["account-a", "account-b"]
        assert model_ids(await provider.list_models()) == []
        assert model_ids(await provider.list_models()) == ["account-c"]
        assert len(requests) == 3
        for request in requests:
            assert str(request.url) == "https://endpoint.invalid/custom/v1/models"
            assert request.headers["authorization"] == "Bearer test-account-key"
            assert request.headers["x-discovery-tenant"] == "test-tenant"
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "error_type"), [(401, AuthenticationError), (503, ProviderUnavailableError)]
)
async def test_http_failure_raises_despite_legacy_configured_fallback(status, error_type):
    provider = provider_for(
        lambda request: httpx.Response(status, json={"error": {"message": "rejected"}})
    )
    try:
        with pytest.raises(error_type):
            await provider.list_models()
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [httpx.ConnectError, httpx.ReadTimeout])
async def test_transport_failure_raises_not_an_inventory(error_type):
    def handler(request):
        raise error_type("offline test", request=request)

    provider = provider_for(handler)
    try:
        expected = (
            LLMTimeoutError
            if error_type is httpx.ReadTimeout
            else ProviderUnavailableError
        )
        with pytest.raises(expected):
            await provider.list_models()
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"data": None},
        {"data": [{}]},
        {"data": [{"id": ""}]},
        {"data": [{"id": 42}]},
        {"data": [{"id": "   "}]},
    ],
)
async def test_malformed_response_never_becomes_empty_or_configured_rows(payload):
    provider = provider_for(lambda request: httpx.Response(200, json=payload))
    try:
        with pytest.raises(LLMError):
            await provider.list_models()
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_malformed_json_raises():
    provider = provider_for(lambda request: httpx.Response(200, text="not-json"))
    try:
        with pytest.raises(LLMError):
            await provider.list_models()
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_legacy_filtered_first_model_contract_remains():
    provider = provider_for(
        lambda request: httpx.Response(200, json=wire_models("first", "second")),
        filtered=True,
    )
    try:
        assert [m.id for m in await provider.list_models()] == ["first"]
        assert model_ids(await provider.list_models(filters={})) == ["first", "second"]
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_pagination_includes_all_ids_and_propagates_later_page_failure():
    provider = ChatCompletionsProvider(config={"model": "not-real", "max_retries": 0})
    second = SimpleNamespace(
        data=[SimpleNamespace(id="second")], has_next_page=lambda: False
    )
    first = SimpleNamespace(
        data=[SimpleNamespace(id="first")],
        has_next_page=lambda: True,
        get_next_page=AsyncMock(return_value=second),
    )
    provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=first))
    )
    assert model_ids(await provider.list_models()) == ["first", "second"]
    first.get_next_page.side_effect = openai.APIConnectionError(
        request=httpx.Request("GET", "https://endpoint.invalid/models")
    )
    with pytest.raises(ProviderUnavailableError):
        await provider.list_models()


@pytest.mark.asyncio
async def test_retry_uses_existing_classification_without_fallback(monkeypatch):
    provider = ChatCompletionsProvider(config={"model": "not-real", "max_retries": 1})
    call = AsyncMock(
        side_effect=[
            openai.APIConnectionError(
                request=httpx.Request("GET", "https://endpoint.invalid/models")
            ),
            SimpleNamespace(data=[SimpleNamespace(id="actual")]),
        ]
    )
    provider._client = SimpleNamespace(models=SimpleNamespace(list=call))
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    assert model_ids(await provider.list_models()) == ["actual"]
    assert call.await_count == 2


@pytest.mark.asyncio
async def test_list_models_parses_llamacpp_vllm_and_openrouter_metadata(monkeypatch):
    monkeypatch.delenv("CHAT_COMPLETIONS_BASE_URL", raising=False)
    payload = {
        "object": "list",
        "data": [
            {
                "id": "Qwen4-35B-A3B",
                "object": "model",
                "owned_by": "llamacpp",
                "architecture": {
                    "input_modalities": ["text", "image", "video"],
                    "output_modalities": ["text"],
                },
                "meta": {"n_ctx": 131072, "n_ctx_train": 1048576},
            },
            {
                "id": "vllm-coder",
                "object": "model",
                "max_model_len": 65536,
                "max_output_tokens": 8192,
                "capabilities": ["reasoning", "tools"],
            },
            {
                "id": "openrouter-vision",
                "object": "model",
                "context_length": 262144,
                "top_provider": {"max_completion_tokens": 16384},
                "capabilities": {"vision": True, "reasoning": False},
            },
            {
                "id": "bare-model",
                "object": "model",
            },
        ],
    }
    provider = provider_for(
        lambda request: httpx.Response(200, json=payload),
        default_model="Qwen4-35B-A3B",
    )
    try:
        rows = {m.id: m for m in await provider.list_models()}
        assert rows["Qwen4-35B-A3B"].context_window == 131072
        assert rows["Qwen4-35B-A3B"].max_output_tokens == 0
        assert rows["Qwen4-35B-A3B"].capabilities == ["vision"]

        assert rows["vllm-coder"].context_window == 65536
        assert rows["vllm-coder"].max_output_tokens == 8192
        assert rows["vllm-coder"].capabilities == ["reasoning", "tools"]

        assert rows["openrouter-vision"].context_window == 262144
        assert rows["openrouter-vision"].max_output_tokens == 16384
        assert rows["openrouter-vision"].capabilities == ["vision"]

        assert rows["bare-model"].context_window == 0
        assert rows["bare-model"].max_output_tokens == 0
        assert rows["bare-model"].capabilities == []

        info = provider.get_info()
        assert info.defaults["context_window"] == 131072
        assert info.defaults["max_output_tokens"] == 32768
        assert "vision" in info.capabilities
    finally:
        await provider.close()


def test_explicit_context_window_and_max_output_tokens_config_overrides(caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        provider = ChatCompletionsProvider(
            config={
                "base_url": "http://127.0.0.1:8000/v1",
                "default_model": "Qwen4-35B-A3B",
                "context_window": 131072,
                "max_output_tokens": 16384,
            }
        )
    assert "Unknown config key" not in caplog.text
    info = provider.get_info()
    assert info.defaults["context_window"] == 131072
    assert info.defaults["max_output_tokens"] == 16384


# ---------------------------------------------------------------------------
# Pagination cycle / non-advancing / max-page guard regression tests (#1623)
# ---------------------------------------------------------------------------


def _make_fake_page(
    model_items: list[SimpleNamespace],
    *,
    has_next: bool = False,
    next_page_fn: AsyncMock | None = None,
    page_info: object = None,
    **extra_attrs: object,
) -> SimpleNamespace:
    attrs: dict[str, object] = {
        "data": model_items,
        "has_next_page": lambda: has_next,
        **extra_attrs,
    }
    if next_page_fn is not None:
        attrs["get_next_page"] = next_page_fn
    if page_info is not None:
        attrs["next_page_info"] = lambda: page_info
    return SimpleNamespace(**attrs)


def _assert_sanitized_non_retryable_catalog_error(
    exc: LLMError, *forbidden_substrings: str
) -> None:
    assert type(exc) is LLMError
    assert str(exc) == "Endpoint model listing failed"
    assert exc.retryable is False
    assert exc.__cause__ is None
    for secret in forbidden_substrings:
        assert secret not in str(exc)


@pytest.mark.asyncio
async def test_list_models_multi_page_happy_path_returns_all_ids():
    provider = ChatCompletionsProvider(config={"model": "not-real", "max_retries": 0})
    page3 = _make_fake_page([SimpleNamespace(id="model-c")], has_next=False)
    page2 = _make_fake_page(
        [SimpleNamespace(id="model-b")],
        has_next=True,
        next_page_fn=AsyncMock(return_value=page3),
        page_info=PageInfo(params={"after": "model-b"}),
    )
    page1 = _make_fake_page(
        [SimpleNamespace(id="model-a")],
        has_next=True,
        next_page_fn=AsyncMock(return_value=page2),
        page_info=PageInfo(params={"after": "model-a"}),
    )
    provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=page1))
    )

    assert model_ids(await provider.list_models()) == ["model-a", "model-b", "model-c"]
    assert page1.get_next_page.await_count == 1
    assert page2.get_next_page.await_count == 1


@pytest.mark.asyncio
async def test_list_models_repeated_cursor_fails_promptly_without_leaking():
    provider = ChatCompletionsProvider(
        config={
            "base_url": "https://secret-endpoint.invalid/v1",
            "api_key": "sk-secret-key-123",
            "model": "not-real",
            "max_retries": 0,
        }
    )
    leaked_url = httpx.URL(
        "https://secret-endpoint.invalid/v1/models?after=tok-secret-999"
    )
    page2_next = AsyncMock()
    page2 = _make_fake_page(
        [SimpleNamespace(id="model-b")],
        has_next=True,
        next_page_fn=page2_next,
        page_info=PageInfo(url=leaked_url),
    )
    page1 = _make_fake_page(
        [SimpleNamespace(id="model-a")],
        has_next=True,
        next_page_fn=AsyncMock(return_value=page2),
        page_info=PageInfo(url=leaked_url),
    )
    provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=page1))
    )

    with pytest.raises(LLMError) as exc_info:
        await provider.list_models()

    _assert_sanitized_non_retryable_catalog_error(
        exc_info.value,
        "secret-endpoint.invalid",
        "sk-secret-key-123",
        "tok-secret-999",
    )
    assert page1.get_next_page.await_count == 1
    page2_next.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cursor_attr",
    ["next_cursor", "cursor", "after", "last_id", "next_page_token"],
)
async def test_list_models_repeated_explicit_cursor_attr_fails_promptly(cursor_attr):
    provider = ChatCompletionsProvider(config={"model": "not-real", "max_retries": 0})
    cursor_val = "stuck-tok"
    page2_next = AsyncMock()
    page2 = _make_fake_page(
        [SimpleNamespace(id="model-b")],
        has_next=True,
        next_page_fn=page2_next,
        **{cursor_attr: cursor_val},
    )
    page1 = _make_fake_page(
        [SimpleNamespace(id="model-a")],
        has_next=True,
        next_page_fn=AsyncMock(return_value=page2),
        **{cursor_attr: cursor_val},
    )
    provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=page1))
    )

    with pytest.raises(LLMError) as exc_info:
        await provider.list_models()

    _assert_sanitized_non_retryable_catalog_error(exc_info.value, "stuck-tok")
    assert page1.get_next_page.await_count == 1
    page2_next.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_models_repeated_ids_with_advancing_cursors_succeeds():
    """Repeated page IDs with distinct advancing cursors must not be rejected."""
    provider = ChatCompletionsProvider(config={"model": "not-real", "max_retries": 0})
    page3 = _make_fake_page([SimpleNamespace(id="model-b")], has_next=False)
    page2 = _make_fake_page(
        [SimpleNamespace(id="model-a")],
        has_next=True,
        next_page_fn=AsyncMock(return_value=page3),
        page_info=PageInfo(params={"after": "cursor-2"}),
    )
    page1 = _make_fake_page(
        [SimpleNamespace(id="model-a")],
        has_next=True,
        next_page_fn=AsyncMock(return_value=page2),
        page_info=PageInfo(params={"after": "cursor-1"}),
    )
    provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=page1))
    )

    assert model_ids(await provider.list_models()) == ["model-a", "model-b"]
    assert page1.get_next_page.await_count == 1
    assert page2.get_next_page.await_count == 1


@pytest.mark.asyncio
async def test_list_models_static_params_attr_on_custom_page_succeeds():
    """Generic static params={'limit': 1} on custom pages is not treated as a repeated cursor."""
    provider = ChatCompletionsProvider(config={"model": "not-real", "max_retries": 0})
    page3 = _make_fake_page(
        [SimpleNamespace(id="model-c")],
        has_next=False,
        params={"limit": 1},
    )
    page2 = _make_fake_page(
        [SimpleNamespace(id="model-b")],
        has_next=True,
        next_page_fn=AsyncMock(return_value=page3),
        params={"limit": 1},
    )
    page1 = _make_fake_page(
        [SimpleNamespace(id="model-a")],
        has_next=True,
        next_page_fn=AsyncMock(return_value=page2),
        params={"limit": 1},
    )
    provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=page1))
    )

    assert model_ids(await provider.list_models()) == ["model-a", "model-b", "model-c"]
    assert page1.get_next_page.await_count == 1
    assert page2.get_next_page.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("with_cursors", [True, False])
async def test_list_models_multi_page_cycle_fails_promptly(with_cursors):
    provider = ChatCompletionsProvider(config={"model": "not-real", "max_retries": 0})
    page1_next = AsyncMock()
    page2_next = AsyncMock()
    page1 = _make_fake_page(
        [SimpleNamespace(id="model-a")],
        has_next=True,
        next_page_fn=page1_next,
        page_info=PageInfo(params={"after": "c2"}) if with_cursors else None,
    )
    page2 = _make_fake_page(
        [SimpleNamespace(id="model-b")],
        has_next=True,
        next_page_fn=page2_next,
        page_info=PageInfo(params={"after": "c1"}) if with_cursors else None,
    )
    page1_next.return_value = page2
    page2_next.return_value = page1

    provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=page1))
    )

    with pytest.raises(LLMError) as exc_info:
        await provider.list_models()

    _assert_sanitized_non_retryable_catalog_error(exc_info.value)
    # page1 -> page2 -> page1 (detected immediately before advancing page1 again)
    assert page1_next.await_count == 1
    assert page2_next.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("repeated_ids", [("model-a",), ("model-a", "model-b")])
async def test_list_models_non_advancing_page_without_cursor_fails_promptly(
    repeated_ids,
):
    provider = ChatCompletionsProvider(config={"model": "not-real", "max_retries": 0})
    page2_next = AsyncMock()
    page2 = _make_fake_page(
        [SimpleNamespace(id=mid) for mid in repeated_ids],
        has_next=True,
        next_page_fn=page2_next,
    )
    page1 = _make_fake_page(
        [SimpleNamespace(id=mid) for mid in repeated_ids],
        has_next=True,
        next_page_fn=AsyncMock(return_value=page2),
    )
    provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=page1))
    )

    with pytest.raises(LLMError) as exc_info:
        await provider.list_models()

    _assert_sanitized_non_retryable_catalog_error(exc_info.value)
    assert page1.get_next_page.await_count == 1
    page2_next.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_models_non_advancing_empty_pages_without_cursor_fail_promptly():
    provider = ChatCompletionsProvider(config={"model": "not-real", "max_retries": 0})
    page2_next = AsyncMock()
    page2 = _make_fake_page([], has_next=True, next_page_fn=page2_next)
    page1 = _make_fake_page(
        [], has_next=True, next_page_fn=AsyncMock(return_value=page2)
    )
    provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=page1))
    )

    with pytest.raises(LLMError) as exc_info:
        await provider.list_models()

    _assert_sanitized_non_retryable_catalog_error(exc_info.value)
    assert page1.get_next_page.await_count == 1
    page2_next.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_models_max_page_bound_enforced_and_exact_limit_succeeds():
    def _build_chain(total_pages: int, *, last_has_next: bool):
        next_calls = 0

        def _make_page(idx: int) -> SimpleNamespace:
            has_next = idx < total_pages or last_has_next

            async def _get_next() -> SimpleNamespace:
                nonlocal next_calls
                next_calls += 1
                return _make_page(idx + 1)

            return _make_fake_page(
                [SimpleNamespace(id=f"model-{idx:04d}")],
                has_next=has_next,
                next_page_fn=_get_next if has_next else None,
                page_info=PageInfo(params={"after": f"cursor-{idx:04d}"})
                if has_next
                else None,
            )

        return _make_page(1), lambda: next_calls

    # Exact MAX_MODEL_DISCOVERY_PAGES distinct pages terminates cleanly.
    ok_provider = ChatCompletionsProvider(
        config={"model": "not-real", "max_retries": 0}
    )
    first_ok, ok_calls = _build_chain(MAX_MODEL_DISCOVERY_PAGES, last_has_next=False)
    ok_provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=first_ok))
    )
    result = await ok_provider.list_models()
    assert len(result) == MAX_MODEL_DISCOVERY_PAGES
    assert ok_calls() == MAX_MODEL_DISCOVERY_PAGES - 1

    # Exceeding MAX_MODEL_DISCOVERY_PAGES fails promptly without requesting page N+1.
    bad_provider = ChatCompletionsProvider(
        config={"model": "not-real", "max_retries": 0}
    )
    first_bad, bad_calls = _build_chain(
        MAX_MODEL_DISCOVERY_PAGES + 5, last_has_next=True
    )
    bad_provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=first_bad))
    )
    with pytest.raises(LLMError) as exc_info:
        await bad_provider.list_models()

    _assert_sanitized_non_retryable_catalog_error(exc_info.value)
    assert bad_calls() == MAX_MODEL_DISCOVERY_PAGES - 1


def _make_bad_pagination_scenario(
    scenario: str,
) -> tuple[SimpleNamespace, object, int]:
    """Return (first_page, get_next_call_count_fn, expected_next_calls)."""
    next_calls = 0

    def _counting_next(target_fn):
        async def _advance() -> SimpleNamespace:
            nonlocal next_calls
            next_calls += 1
            return target_fn()

        return _advance

    if scenario == "repeated_cursor":
        p2 = _make_fake_page(
            [SimpleNamespace(id="model-b", meta={"n_ctx": 65536})],
            has_next=True,
            next_page_fn=AsyncMock(),
            page_info=PageInfo(params={"after": "stuck"}),
        )
        first = _make_fake_page(
            [SimpleNamespace(id="model-a", meta={"n_ctx": 131072})],
            has_next=True,
            next_page_fn=_counting_next(lambda: p2),
            page_info=PageInfo(params={"after": "stuck"}),
        )
        return first, lambda: next_calls, 1

    if scenario == "cycle":
        pages: list[SimpleNamespace] = []
        first = _make_fake_page(
            [SimpleNamespace(id="model-a", meta={"n_ctx": 131072})],
            has_next=True,
            next_page_fn=_counting_next(lambda: pages[1]),
        )
        second = _make_fake_page(
            [SimpleNamespace(id="model-b", meta={"n_ctx": 65536})],
            has_next=True,
            next_page_fn=_counting_next(lambda: pages[0]),
        )
        pages.extend([first, second])
        return first, lambda: next_calls, 2

    if scenario == "non_advancing":
        p2 = _make_fake_page(
            [SimpleNamespace(id="model-a", meta={"n_ctx": 131072})],
            has_next=True,
            next_page_fn=AsyncMock(),
        )
        first = _make_fake_page(
            [SimpleNamespace(id="model-a", meta={"n_ctx": 131072})],
            has_next=True,
            next_page_fn=_counting_next(lambda: p2),
        )
        return first, lambda: next_calls, 1

    def _make_chain(idx: int) -> SimpleNamespace:
        return _make_fake_page(
            [SimpleNamespace(id=f"model-{idx}", meta={"n_ctx": 65536})],
            has_next=True,
            next_page_fn=_counting_next(lambda: _make_chain(idx + 1)),
            next_cursor=f"c-{idx}",
        )

    return _make_chain(1), lambda: next_calls, MAX_MODEL_DISCOVERY_PAGES - 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["repeated_cursor", "cycle", "non_advancing", "max_pages"],
)
async def test_list_models_pagination_errors_are_not_retried(monkeypatch, scenario):
    retry_events: list[tuple[str, dict]] = []

    class _Hooks:
        async def emit(self, name: str, payload: dict) -> None:
            retry_events.append((name, payload))

    coordinator = SimpleNamespace(hooks=_Hooks())
    provider = ChatCompletionsProvider(
        config={
            "model": "not-real",
            "max_retries": 3,
            "min_retry_delay": 0.01,
            "max_retry_delay": 0.02,
        },
        coordinator=coordinator,
    )
    first, next_calls, expected_next_calls = _make_bad_pagination_scenario(scenario)
    list_mock = AsyncMock(return_value=first)
    provider._client = SimpleNamespace(models=SimpleNamespace(list=list_mock))
    mock_sleep = AsyncMock()
    monkeypatch.setattr("asyncio.sleep", mock_sleep)

    with pytest.raises(LLMError) as exc_info:
        await provider.list_models()

    _assert_sanitized_non_retryable_catalog_error(exc_info.value)
    assert list_mock.await_count == 1
    assert next_calls() == expected_next_calls
    mock_sleep.assert_not_awaited()
    assert [e for e in retry_events if e[0] == "provider:retry"] == []


@pytest.mark.asyncio
async def test_list_models_real_openai_async_cursor_page_cycle_fails_promptly():
    """Exercise OpenAI SDK's real AsyncCursorPage over MockTransport."""
    seen_queries: list[str] = []
    pages_by_after = {
        None: {
            "object": "list",
            "data": [{"id": "model-a", "object": "model", "created": 0, "owned_by": "t"}],
            "has_more": True,
        },
        "model-a": {
            "object": "list",
            "data": [{"id": "model-b", "object": "model", "created": 0, "owned_by": "t"}],
            "has_more": True,
        },
        "model-b": {
            "object": "list",
            "data": [{"id": "model-a", "object": "model", "created": 0, "owned_by": "t"}],
            "has_more": True,
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        after = request.url.params.get("after")
        seen_queries.append(after or "")
        return httpx.Response(200, json=pages_by_after[after])

    provider = provider_for(handler, max_retries=2)
    try:
        real_client = provider._client

        async def _cursor_list():
            return await real_client.models._get_api_list(
                "/models",
                page=AsyncCursorPage[Model],
                options={},
                model=Model,
            )

        real_client.models.list = _cursor_list  # type: ignore[method-assign]
        with pytest.raises(LLMError) as exc_info:
            await provider.list_models()

        _assert_sanitized_non_retryable_catalog_error(
            exc_info.value, "endpoint.invalid", "test-account-key"
        )
        # Initial page ("") -> after=model-a -> after=model-b (returns model-a again) -> stop!
        assert seen_queries == ["", "model-a", "model-b"]
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_ensure_endpoint_metadata_multi_page_happy_path():
    provider = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "target-model",
        }
    )
    page3 = _make_fake_page(
        [SimpleNamespace(id="target-model", meta={"n_ctx": 131072})],
        has_next=False,
    )
    page2 = _make_fake_page(
        [SimpleNamespace(id="other-b", meta={"n_ctx": 32768})],
        has_next=True,
        next_page_fn=AsyncMock(return_value=page3),
        page_info=PageInfo(params={"after": "other-b"}),
    )
    page1 = _make_fake_page(
        [SimpleNamespace(id="other-a", meta={"n_ctx": 16384})],
        has_next=True,
        next_page_fn=AsyncMock(return_value=page2),
        page_info=PageInfo(params={"after": "other-a"}),
    )
    provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=page1))
    )

    limits = await provider.refresh_model_metadata("target-model")
    assert limits["context_window"] == 131072
    assert provider._endpoint_metadata_probed is True
    assert page1.get_next_page.await_count == 1
    assert page2.get_next_page.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    ["repeated_cursor", "cycle", "non_advancing", "max_pages"],
)
async def test_ensure_endpoint_metadata_guards_cyclic_and_unbounded_pagination(
    scenario,
):
    provider = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "model-a",
        }
    )
    first, next_calls, expected_next_calls = _make_bad_pagination_scenario(scenario)
    list_mock = AsyncMock(return_value=first)
    provider._client = SimpleNamespace(models=SimpleNamespace(list=list_mock))

    limits = await provider.refresh_model_metadata("model-a")
    assert provider._endpoint_metadata_probed is True
    assert list_mock.await_count == 1
    assert next_calls() == expected_next_calls
    # Broken/cyclic probe must not partially commit metadata from an invalid catalog.
    assert limits["context_window"] is None
    assert provider._endpoint_model_metadata == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("malformed_page2", ["missing", None, "not-a-list"])
async def test_ensure_endpoint_metadata_no_partial_commit_on_malformed_later_page(
    malformed_page2,
):
    """Malformed data on a later page must not commit earlier pages into cached metadata."""
    provider = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "target-model",
        }
    )
    cached_before = {
        "previously-cached": {
            "context_window": 4096,
            "max_output_tokens": 1024,
            "capabilities": [],
        }
    }
    provider._endpoint_model_metadata = dict(cached_before)

    if malformed_page2 == "missing":
        page2 = SimpleNamespace(has_next_page=lambda: False)
    else:
        page2 = SimpleNamespace(data=malformed_page2, has_next_page=lambda: False)

    page1 = _make_fake_page(
        [SimpleNamespace(id="target-model", meta={"n_ctx": 131072})],
        has_next=True,
        next_page_fn=AsyncMock(return_value=page2),
        page_info=PageInfo(params={"after": "target-model"}),
    )
    provider._client = SimpleNamespace(
        models=SimpleNamespace(list=AsyncMock(return_value=page1))
    )

    limits = await provider.refresh_model_metadata("target-model")
    assert provider._endpoint_metadata_probed is True
    assert page1.get_next_page.await_count == 1
    assert limits["context_window"] is None
    assert provider._endpoint_model_metadata == cached_before


def test_module_does_not_leak_walrus_loop_variable():
    import amplifier_module_provider_chat_completions as mod

    assert not hasattr(mod, "t")
