"""Regression tests for default_model, lazy metadata refresh, and reasoning_effort."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import openai
import pytest
from amplifier_core.message_models import ChatRequest, Message

from amplifier_module_provider_chat_completions import ChatCompletionsProvider


def _make_provider(handler, **config_overrides) -> ChatCompletionsProvider:
    config = {
        "base_url": "http://127.0.0.1:8000/v1",
        "api_key": "test-key",
        "default_model": "Qwen4-35B-A3B",
        "max_retries": 0,
        "use_streaming": False,
        **config_overrides,
    }
    provider = ChatCompletionsProvider(config=config)
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider._client = openai.AsyncOpenAI(
        base_url="http://127.0.0.1:8000/v1",
        api_key="test-key",
        http_client=http_client,
        max_retries=0,
    )
    return provider


def _completion_json(content: str = "ok", model: str = "Qwen4-35B-A3B") -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _sse_stream_body(content: str = "ok", model: str = "Qwen4-35B-A3B") -> bytes:
    chunks = [
        {
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": model,
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}
            ],
        },
        {
            "id": "chatcmpl-stream",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    ]
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks] + ["data: [DONE]\n\n"]
    return "".join(lines).encode("utf-8")


def test_default_model_property_and_setter():
    provider = ChatCompletionsProvider(
        config={"base_url": "http://127.0.0.1:8000/v1", "default_model": "Qwen4-35B-A3B"}
    )
    assert provider.default_model == "Qwen4-35B-A3B"
    assert provider.get_info().defaults["model"] == "Qwen4-35B-A3B"

    provider.default_model = "other-model"
    assert provider.default_model == "other-model"
    assert provider._model == "other-model"
    assert provider.get_info().defaults["model"] == "other-model"


@pytest.mark.asyncio
async def test_refresh_model_metadata_warms_get_info_on_cold_provider():
    calls = {"models": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            calls["models"] += 1
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {
                            "id": "Qwen4-35B-A3B",
                            "object": "model",
                            "owned_by": "llamacpp",
                            "meta": {"n_ctx": 131072},
                        }
                    ],
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    provider = _make_provider(handler)
    try:
        cold = provider.get_info().defaults
        assert "context_window" not in cold
        assert "max_output_tokens" not in cold

        await provider.refresh_model_metadata()
        warm = provider.get_info().defaults
        assert warm["context_window"] == 131072
        assert warm["max_output_tokens"] == 32768
        assert calls["models"] == 1

        # Subsequent call is a cached no-op
        await provider.refresh_model_metadata()
        assert calls["models"] == 1
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_reasoning_effort_config_hygiene_and_precedence(caplog):
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        return httpx.Response(200, json=_completion_json())

    with caplog.at_level(logging.WARNING):
        provider = _make_provider(handler, reasoning_effort="medium")
    assert "Unknown config key" not in caplog.text
    assert provider.get_info().defaults["reasoning_effort"] == "medium"

    try:
        # 1. Config default applies when request omits reasoning_effort
        await provider.complete(ChatRequest(messages=[Message(role="user", content="hi")]))
        assert seen_bodies[-1]["reasoning_effort"] == "medium"

        # 2. request.reasoning_effort overrides config default (e.g. compaction "low")
        await provider.complete(
            ChatRequest(
                messages=[Message(role="user", content="summarize")],
                reasoning_effort="low",
                max_output_tokens=32768,
                metadata={"purpose": "context-compaction", "stream": False},
            )
        )
        assert seen_bodies[-1]["reasoning_effort"] == "low"
        assert seen_bodies[-1]["max_tokens"] == 32768

        # 3. request_options overrides request.reasoning_effort
        await provider.complete(
            ChatRequest(
                messages=[Message(role="user", content="hi")],
                reasoning_effort="low",
            ),
            reasoning_effort="high",
        )
        assert seen_bodies[-1]["reasoning_effort"] == "high"
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_streaming", [False, True])
async def test_reasoning_effort_field_rejection_retries_once_and_caches(use_streaming: bool):
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Unrecognized request argument supplied: reasoning_effort"}},
            )
        if use_streaming:
            return httpx.Response(
                200,
                content=_sse_stream_body("recovered"),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=_completion_json("recovered"))

    provider = _make_provider(handler, use_streaming=use_streaming)
    try:
        resp1 = await provider.complete(
            ChatRequest(messages=[Message(role="user", content="summarize")], reasoning_effort="low")
        )
        assert resp1.text == "recovered"
        assert len(seen_bodies) == 2
        assert seen_bodies[0]["reasoning_effort"] == "low"
        assert "reasoning_effort" not in seen_bodies[1]

        # Second call skips reasoning_effort immediately for this model (zero wasted 400)
        resp2 = await provider.complete(
            ChatRequest(messages=[Message(role="user", content="again")], reasoning_effort="high")
        )
        assert resp2.text == "recovered"
        assert len(seen_bodies) == 3
        assert "reasoning_effort" not in seen_bodies[2]
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_reasoning_effort_value_rejection_only_caches_that_value():
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if body.get("reasoning_effort") == "minimal":
            return httpx.Response(
                422,
                json={"error": {"message": "Invalid value 'minimal' for reasoning_effort"}},
            )
        return httpx.Response(200, json=_completion_json("ok"))

    provider = _make_provider(handler)
    try:
        resp1 = await provider.complete(
            ChatRequest(messages=[Message(role="user", content="one")], reasoning_effort="minimal")
        )
        assert resp1.text == "ok"
        assert len(seen_bodies) == 2
        assert seen_bodies[0]["reasoning_effort"] == "minimal"
        assert "reasoning_effort" not in seen_bodies[1]

        # "low" is still attempted and succeeds
        resp2 = await provider.complete(
            ChatRequest(messages=[Message(role="user", content="two")], reasoning_effort="low")
        )
        assert resp2.text == "ok"
        assert len(seen_bodies) == 3
        assert seen_bodies[2]["reasoning_effort"] == "low"
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_unsupported_value_wording_does_not_poison_model_wide_effort_cache():
    """Value rejections mentioning 'unsupported' must NOT cache (model, '*')."""
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if body.get("reasoning_effort") == "minimal":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported value: reasoning_effort minimal; supported values low, high",
                        "param": "reasoning_effort",
                    }
                },
            )
        return httpx.Response(200, json=_completion_json("ok"))

    provider = _make_provider(handler)
    try:
        resp1 = await provider.complete(
            ChatRequest(messages=[Message(role="user", content="one")], reasoning_effort="minimal")
        )
        assert resp1.text == "ok"
        assert len(seen_bodies) == 2
        assert seen_bodies[0]["reasoning_effort"] == "minimal"
        assert "reasoning_effort" not in seen_bodies[1]
        assert ("Qwen4-35B-A3B", "*") not in provider._unsupported_reasoning_effort
        assert ("Qwen4-35B-A3B", "minimal") in provider._unsupported_reasoning_effort

        # Valid efforts ('low', 'high') must still be sent.
        resp2 = await provider.complete(
            ChatRequest(messages=[Message(role="user", content="two")], reasoning_effort="low")
        )
        assert resp2.text == "ok"
        assert seen_bodies[2]["reasoning_effort"] == "low"
    finally:
        await provider.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_streaming", [False, True])
async def test_unrelated_400_echoing_reasoning_effort_does_not_retry_or_mutate_cache(use_streaming: bool):
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "unknown field foo; input: {reasoning_effort: low}",
                }
            },
        )

    provider = _make_provider(handler, use_streaming=use_streaming)
    try:
        with pytest.raises(Exception):
            await provider.complete(
                ChatRequest(messages=[Message(role="user", content="hi")], reasoning_effort="low")
            )
        assert len(seen_bodies) == 1
        assert provider._unsupported_reasoning_effort == set()
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_failed_fallback_does_not_poison_cache_and_preserves_original_error():
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Unrecognized request argument supplied: reasoning_effort"}},
            )
        return httpx.Response(
            400,
            json={"error": {"message": "Secondary error on retry"}},
        )

    provider = _make_provider(handler)
    try:
        with pytest.raises(Exception, match="reasoning_effort"):
            await provider.complete(
                ChatRequest(messages=[Message(role="user", content="hi")], reasoning_effort="low")
            )
        assert len(seen_bodies) == 2
        assert provider._unsupported_reasoning_effort == set()
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_effort_cache_isolates_models_and_uses_post_merge_extra_model():
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if body["model"] == "strict-model" and "reasoning_effort" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Unrecognized request argument supplied: reasoning_effort"}},
            )
        return httpx.Response(200, json=_completion_json("ok", model=body["model"]))

    # Model A vs Model B isolation
    provider = _make_provider(handler, default_model="strict-model")
    try:
        await provider.complete(
            ChatRequest(messages=[Message(role="user", content="a")], reasoning_effort="low")
        )
        assert ("strict-model", "*") in provider._unsupported_reasoning_effort

        await provider.complete(
            ChatRequest(
                messages=[Message(role="user", content="b")],
                model="reasoning-model",
                reasoning_effort="low",
            )
        )
        assert seen_bodies[-1]["model"] == "reasoning-model"
        assert seen_bodies[-1]["reasoning_effort"] == "low"
    finally:
        await provider.close()

    # Post-merge extra_request_params["model"] is used as cache key
    seen_bodies.clear()
    provider_extra = _make_provider(
        handler,
        default_model="reasoning-model",
        extra_request_params={"model": "strict-model"},
    )
    try:
        await provider_extra.complete(
            ChatRequest(messages=[Message(role="user", content="c")], reasoning_effort="low")
        )
        assert ("strict-model", "*") in provider_extra._unsupported_reasoning_effort
        assert ("reasoning-model", "*") not in provider_extra._unsupported_reasoning_effort
    finally:
        await provider_extra.close()


@pytest.mark.asyncio
async def test_refresh_model_metadata_returns_model_bound_limits_for_selected_model():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"id": "large-default", "object": "model", "meta": {"n_ctx": 131072}},
                        {
                            "id": "small-selected",
                            "object": "model",
                            "max_model_len": 65536,
                            "max_output_tokens": 8192,
                        },
                    ],
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    provider = _make_provider(handler, default_model="large-default")
    try:
        small_meta = await provider.refresh_model_metadata("small-selected")
        assert small_meta == {
            "model": "small-selected",
            "context_window": 65536,
            "max_output_tokens": 8192,
        }
        unknown_meta = await provider.refresh_model_metadata("unknown-model")
        assert unknown_meta == {
            "model": "unknown-model",
            "context_window": None,
            "max_output_tokens": None,
        }
        large_meta = await provider.refresh_model_metadata("large-default")
        assert large_meta == {
            "model": "large-default",
            "context_window": 131072,
            "max_output_tokens": 32768,
        }
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_extra_request_params_reasoning_effort_is_not_silently_stripped():
    from amplifier_core.llm_errors import InvalidRequestError

    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            400,
            json={"error": {"message": "Unrecognized request argument supplied: reasoning_effort"}},
        )

    provider = _make_provider(handler, extra_request_params={"reasoning_effort": "low"})
    try:
        with pytest.raises(InvalidRequestError):
            await provider.complete(ChatRequest(messages=[Message(role="user", content="hi")]))
        assert len(seen_bodies) == 1
        assert seen_bodies[0]["reasoning_effort"] == "low"
        assert provider._unsupported_reasoning_effort == set()
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_raw_request_event_records_effective_stream_max_tokens_and_reasoning_effort():
    events: list[tuple[str, dict]] = []

    async def emit(name: str, payload: dict) -> None:
        events.append((name, payload))

    coordinator = SimpleNamespace(hooks=SimpleNamespace(emit=AsyncMock(side_effect=emit)))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion_json("summary"))

    provider = _make_provider(handler, use_streaming=True, raw=True)
    provider.coordinator = coordinator
    try:
        await provider.complete(
            ChatRequest(
                messages=[Message(role="user", content="summarize")],
                max_output_tokens=32768,
                reasoning_effort="low",
                metadata={"purpose": "context-compaction", "stream": False},
            )
        )
        req_events = [payload for name, payload in events if name == "llm:request"]
        assert len(req_events) == 1
        raw = req_events[0]["raw"]
        assert raw["stream"] is False
        assert raw["max_tokens"] == 32768
        assert raw["reasoning_effort"] == "low"
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_openai_sdk_unwrapped_structured_error_body_attribution():
    """Real OpenAI SDK unwraps `{"error": {...}}` onto `exc.body`; verify all 3 structured cases."""
    from amplifier_core.llm_errors import InvalidRequestError

    # Case 1: param="reasoning_effort", code="unsupported_parameter", generic message -> "field"
    seen_1: list[dict] = []

    def handler_field(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_1.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Parameter not supported",
                        "param": "reasoning_effort",
                        "code": "unsupported_parameter",
                    }
                },
            )
        return httpx.Response(200, json=_completion_json("ok-field"))

    p1 = _make_provider(handler_field)
    try:
        resp = await p1.complete(
            ChatRequest(messages=[Message(role="user", content="hi")], reasoning_effort="low")
        )
        assert resp.text == "ok-field"
        assert len(seen_1) == 2
        assert ("Qwen4-35B-A3B", "*") in p1._unsupported_reasoning_effort
    finally:
        await p1.close()

    # Case 2: param="temperature" with message echoing "reasoning_effort" -> None (no retry)
    seen_2: list[dict] = []

    def handler_other_param(request: httpx.Request) -> httpx.Response:
        seen_2.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Invalid value while checking reasoning_effort",
                    "param": "temperature",
                    "code": "invalid_value",
                }
            },
        )

    p2 = _make_provider(handler_other_param)
    try:
        with pytest.raises(InvalidRequestError):
            await p2.complete(
                ChatRequest(messages=[Message(role="user", content="hi")], reasoning_effort="low")
            )
        assert len(seen_2) == 1
        assert p2._unsupported_reasoning_effort == set()
    finally:
        await p2.close()

    # Case 3: param="reasoning_effort", code="unsupported_value", ambiguous message -> "value" only
    seen_3: list[dict] = []

    def handler_value_code(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_3.append(body)
        if body.get("reasoning_effort") == "minimal":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Invalid parameter: reasoning_effort",
                        "param": "reasoning_effort",
                        "code": "unsupported_value",
                    }
                },
            )
        return httpx.Response(200, json=_completion_json("ok-value"))

    p3 = _make_provider(handler_value_code)
    try:
        r1 = await p3.complete(
            ChatRequest(messages=[Message(role="user", content="one")], reasoning_effort="minimal")
        )
        assert r1.text == "ok-value"
        assert ("Qwen4-35B-A3B", "*") not in p3._unsupported_reasoning_effort
        assert ("Qwen4-35B-A3B", "minimal") in p3._unsupported_reasoning_effort
        r2 = await p3.complete(
            ChatRequest(messages=[Message(role="user", content="two")], reasoning_effort="low")
        )
        assert r2.text == "ok-value"
        assert seen_3[-1]["reasoning_effort"] == "low"
    finally:
        await p3.close()
