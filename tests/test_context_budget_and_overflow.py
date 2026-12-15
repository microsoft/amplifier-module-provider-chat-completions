"""Tests for context-overflow classification and request_budget preflight."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest
from amplifier_core.llm_errors import (
    ContextLengthError as KernelContextLengthError,
    InvalidRequestError as KernelInvalidRequestError,
)
from amplifier_core.message_models import ChatRequest, ImageBlock, Message, TextBlock

from amplifier_module_provider_chat_completions import ChatCompletionsProvider


def _make_bad_request(message: str) -> openai.BadRequestError:
    request = httpx.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
    response = httpx.Response(400, request=request)
    return openai.BadRequestError(message, response=response, body={"error": {"message": message}})


@pytest.mark.parametrize(
    "backend_message",
    [
        "Error code: 400 - {'error': {'message': 'request (133026 tokens) exceeds the available context size (131072 tokens), try increasing it'}}",
        "This model's maximum context length is 32768 tokens",
        "Input exceeds the context window for this model",
        "Error: prompt is too long (140000 > 131072)",
        "Error: input is too long",
        "context_length_exceeded: too many tokens in prompt",
    ],
)
def test_translate_error_classifies_context_overflow_variants(backend_message: str) -> None:
    provider = ChatCompletionsProvider(
        config={"base_url": "http://127.0.0.1:8000/v1", "default_model": "Qwen4-35B-A3B"}
    )
    exc = _make_bad_request(backend_message)
    translated = provider._translate_error(exc, image_request=False)
    assert isinstance(translated, KernelContextLengthError)
    assert translated.retryable is False


def test_translate_error_image_request_context_overflow_omits_backend_details() -> None:
    provider = ChatCompletionsProvider(
        config={"base_url": "http://127.0.0.1:8000/v1", "default_model": "Qwen4-35B-A3B"}
    )
    secret_url = "https://signed.example/private?sig=TOPSECRET_BASE64_PAYLOAD"
    exc = _make_bad_request(
        f"request (133026 tokens) exceeds the available context size (131072 tokens) for {secret_url}"
    )
    translated = provider._translate_error(exc, image_request=True)
    assert isinstance(translated, KernelContextLengthError)
    assert "exceeded context length" in str(translated).lower()
    assert "TOPSECRET_BASE64_PAYLOAD" not in str(translated)
    assert secret_url not in str(translated)


def test_translate_error_ordinary_bad_request_stays_invalid_request() -> None:
    provider = ChatCompletionsProvider(
        config={"base_url": "http://127.0.0.1:8000/v1", "default_model": "Qwen4-35B-A3B"}
    )
    exc = _make_bad_request("invalid json schema in tool parameter")
    translated = provider._translate_error(exc, image_request=False)
    assert isinstance(translated, KernelInvalidRequestError)


def test_request_budget_configured_context_window_is_synchronous() -> None:
    provider = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "Qwen4-35B-A3B",
            "context_window": 131072,
        }
    )
    request = ChatRequest(messages=[Message(role="user", content="hello world")])
    decision = provider.request_budget(request, context_estimate=500)
    assert not inspect.isawaitable(decision)
    assert isinstance(decision, dict)
    assert decision["context_window_tokens"] == 131072
    assert decision["max_output_tokens"] == 4096
    assert decision["input_limit_tokens"] == 131072 - 4096
    assert decision["context_token_budget"] == 500
    assert decision["estimated_input_tokens"] >= 500


def test_request_budget_rejects_invalid_context_estimate() -> None:
    provider = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "Qwen4-35B-A3B",
            "context_window": 131072,
        }
    )
    request = ChatRequest(messages=[Message(role="user", content="hello")])
    with pytest.raises(ValueError, match="nonnegative integer"):
        provider.request_budget(request, context_estimate=-1)
    with pytest.raises(ValueError, match="nonnegative integer"):
        provider.request_budget(request, context_estimate=True)  # type: ignore[arg-type]


def test_request_budget_computes_compaction_target_when_over_allowance() -> None:
    provider = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "Qwen4-35B-A3B",
            "context_window": 10000,
            "max_tokens": 2000,
        }
    )
    request = ChatRequest(messages=[Message(role="user", content="x " * 1000)])
    decision = provider.request_budget(request, context_estimate=12000)
    assert isinstance(decision, dict)
    assert decision["input_limit_tokens"] == 8000
    assert decision["estimated_input_tokens"] >= 12000
    assert 0 < decision["context_token_budget"] < 8000


@pytest.mark.asyncio
async def test_request_budget_lazily_probes_endpoint_n_ctx_and_populates_get_info() -> None:
    provider = ChatCompletionsProvider(
        config={"base_url": "http://127.0.0.1:8000/v1", "default_model": "Qwen4-35B-A3B"}
    )
    mock_client = MagicMock()
    page = SimpleNamespace(
        data=[
            SimpleNamespace(
                id="Qwen4-35B-A3B",
                meta={"n_ctx": 131072},
                capabilities={"vision": True},
            )
        ],
        has_next_page=lambda: False,
    )
    mock_client.models.list = AsyncMock(return_value=page)
    provider._client = mock_client

    request = ChatRequest(messages=[Message(role="user", content="hello")])
    pending = provider.request_budget(request, context_estimate=1000)
    assert inspect.isawaitable(pending)
    decision = await pending
    assert isinstance(decision, dict)
    assert decision["context_window_tokens"] == 131072
    assert decision["input_limit_tokens"] == 131072 - 4096
    assert mock_client.models.list.await_count == 1

    # get_info() immediately exposes the discovered window and capability
    info = provider.get_info()
    assert info.defaults["context_window"] == 131072
    assert "vision" in info.capabilities

    # Subsequent calls are synchronous and do not re-probe /v1/models
    second = provider.request_budget(request, context_estimate=1200)
    assert not inspect.isawaitable(second)
    assert isinstance(second, dict)
    assert second["context_window_tokens"] == 131072
    assert mock_client.models.list.await_count == 1


@pytest.mark.asyncio
async def test_request_budget_returns_none_for_images_after_probing_metadata() -> None:
    provider = ChatCompletionsProvider(
        config={"base_url": "http://127.0.0.1:8000/v1", "default_model": "Qwen4-35B-A3B"}
    )
    mock_client = MagicMock()
    page = SimpleNamespace(
        data=[SimpleNamespace(id="Qwen4-35B-A3B", meta={"n_ctx": 131072})],
        has_next_page=lambda: False,
    )
    mock_client.models.list = AsyncMock(return_value=page)
    provider._client = mock_client

    image_request = ChatRequest(
        messages=[
            Message(
                role="user",
                content=[
                    TextBlock(text="describe this"),
                    ImageBlock(source={"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}),
                ],
            )
        ]
    )
    pending = provider.request_budget(image_request, context_estimate=1000)
    assert inspect.isawaitable(pending)
    assert await pending is None
    # Endpoint window was still learned for get_info() / overflow recovery
    assert provider.get_info().defaults["context_window"] == 131072


@pytest.mark.asyncio
async def test_request_budget_returns_none_when_probe_fails() -> None:
    provider = ChatCompletionsProvider(
        config={"base_url": "http://127.0.0.1:8000/v1", "default_model": "Qwen4-35B-A3B"}
    )
    mock_client = MagicMock()
    mock_client.models.list = AsyncMock(side_effect=RuntimeError("endpoint down"))
    provider._client = mock_client

    request = ChatRequest(messages=[Message(role="user", content="hello")])
    pending = provider.request_budget(request, context_estimate=500)
    assert inspect.isawaitable(pending)
    assert await pending is None

    # Failed probe is cached so subsequent calls do not stall again
    second = provider.request_budget(request, context_estimate=500)
    assert not inspect.isawaitable(second)
    assert second is None
    assert mock_client.models.list.await_count == 1


@pytest.mark.asyncio
async def test_complete_records_budget_calibration_from_usage() -> None:
    provider = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "Qwen4-35B-A3B",
            "context_window": 131072,
            "use_streaming": False,
        }
    )
    mock_client = MagicMock()
    mock_resp = SimpleNamespace(
        model="Qwen4-35B-A3B",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="ok", tool_calls=None, reasoning_content=None),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=200,
            completion_tokens=10,
            total_tokens=210,
            prompt_tokens_details=None,
        ),
        model_dump=lambda: {},
    )
    mock_client.chat.completions.create = AsyncMock(return_value=mock_resp)
    provider._client = mock_client

    request = ChatRequest(messages=[Message(role="user", content="hello " * 40)])
    await provider.complete(request)
    assert "Qwen4-35B-A3B" in provider._budget_calibration
    decision = provider.request_budget(request, context_estimate=50)
    assert isinstance(decision, dict)
    assert decision["estimated_input_tokens"] >= 200
