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
async def test_request_budget_handles_images_using_text_only_lower_bound_after_probing() -> None:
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

    # Large 2MB base64 PNG payload must NOT be counted as UTF-8 text tokens
    huge_b64 = "A" * 2_000_000
    small_image_request = ChatRequest(
        messages=[
            Message(
                role="user",
                content=[
                    TextBlock(text="describe this"),
                    ImageBlock(
                        source={
                            "type": "base64",
                            "media_type": "image/png",
                            "data": huge_b64,
                        }
                    ),
                ],
            )
        ]
    )
    pending = provider.request_budget(small_image_request, context_estimate=1000)
    assert inspect.isawaitable(pending)
    decision = await pending
    assert isinstance(decision, dict)
    assert decision["context_window_tokens"] == 131072
    assert decision["input_limit_tokens"] == 131072 - 4096
    # Stripped base64 payload does not falsely inflate estimated input tokens
    assert decision["estimated_input_tokens"] == 1000
    assert decision["context_token_budget"] == 1000
    # Endpoint window was learned for get_info() / overflow recovery
    assert provider.get_info().defaults["context_window"] == 131072

    # Long text history (~391 KB JSON) with embedded screenshots must trigger
    # preflight compaction instead of returning None and overflowing llama.cpp
    long_text = "x" * 392_000
    overflow_image_request = ChatRequest(
        messages=[
            Message(
                role="user",
                content=[
                    TextBlock(text="old screenshot"),
                    ImageBlock(
                        source={
                            "type": "base64",
                            "media_type": "image/png",
                            "data": huge_b64,
                        }
                    ),
                ],
            ),
            Message(role="assistant", content=long_text),
            Message(role="user", content="continue"),
        ]
    )
    over = provider.request_budget(overflow_image_request, context_estimate=98_000)
    assert not inspect.isawaitable(over)
    assert isinstance(over, dict)
    assert over["estimated_input_tokens"] > over["input_limit_tokens"]
    assert 0 < over["context_token_budget"] < 98_000

    # Post-compaction follow-up that still retains a recent screenshot returns
    # a concrete fitting decision (never None after a concrete attempt-0 budget)
    post_compact = provider.request_budget(small_image_request, context_estimate=12_000)
    assert isinstance(post_compact, dict)
    assert post_compact["estimated_input_tokens"] <= post_compact["input_limit_tokens"]
    assert post_compact["context_token_budget"] == 12_000


def test_request_budget_uncalibrated_rate_catches_dense_json_overflow() -> None:
    provider = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "Qwen4-35B-A3B",
            "context_window": 131072,
        }
    )
    # 391 KB of dense JSON/code (~120K-130K real tokens, ~98K at naive bytes/4.0)
    # must exceed 131072 - 4096 = 126976 and request compaction on turn 1.
    dense_payload = '{"k":"' + ("a" * 391_000) + '"}'
    request = ChatRequest(messages=[Message(role="user", content=dense_payload)])
    decision = provider.request_budget(request, context_estimate=98_000)
    assert isinstance(decision, dict)
    assert decision["input_limit_tokens"] == 126_976
    assert decision["estimated_input_tokens"] > decision["input_limit_tokens"]
    assert 0 < decision["context_token_budget"] < 98_000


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


@pytest.mark.asyncio
@pytest.mark.parametrize("use_streaming", [False, True])
async def test_request_budget_matches_wire_output_caps_in_both_modes(use_streaming: bool) -> None:
    """extra_request_params and request.max_output_tokens agree between preflight and wire."""
    captured: list[dict] = []

    async def _fake_create(**kwargs):
        captured.append(dict(kwargs))
        if use_streaming:
            async def _gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
                )
            return _gen()
        return SimpleNamespace(
            model="Qwen4-35B-A3B",
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None, reasoning_content=None), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12, prompt_tokens_details=None),
            model_dump=lambda: {},
        )

    # Case 1: extra_request_params.max_completion_tokens governs both budget and wire
    provider_extra = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "Qwen4-35B-A3B",
            "context_window": 32768,
            "use_streaming": use_streaming,
            "extra_request_params": {"max_completion_tokens": 32000},
        }
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=_fake_create)
    provider_extra._client = mock_client

    req = ChatRequest(messages=[Message(role="user", content="hi")], max_output_tokens=2048)
    decision = provider_extra.request_budget(req, context_estimate=100)
    assert isinstance(decision, dict)
    assert decision["max_output_tokens"] == 32000
    assert decision["input_limit_tokens"] == 768
    await provider_extra.complete(req)
    assert captured[-1]["max_completion_tokens"] == 32000
    assert "max_tokens" not in captured[-1]

    # Case 2: request.max_output_tokens governs both budget and wire when extra_request_params unset
    provider_req = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "Qwen4-35B-A3B",
            "context_window": 32768,
            "use_streaming": use_streaming,
        }
    )
    provider_req._client = mock_client
    decision_req = provider_req.request_budget(req, context_estimate=100)
    assert isinstance(decision_req, dict)
    assert decision_req["max_output_tokens"] == 2048
    assert decision_req["input_limit_tokens"] == 32768 - 2048
    await provider_req.complete(req)
    assert captured[-1]["max_tokens"] == 2048
    assert "max_completion_tokens" not in captured[-1]

    # Case 3: request_options / complete kwargs override request.max_output_tokens in both preflight and wire
    decision_opt = provider_req.request_budget(
        req, context_estimate=100, request_options={"max_output_tokens": 1500}
    )
    assert isinstance(decision_opt, dict)
    assert decision_opt["max_output_tokens"] == 1500
    assert decision_opt["input_limit_tokens"] == 32768 - 1500
    await provider_req.complete(req, max_output_tokens=1500)
    assert captured[-1]["max_tokens"] == 1500
    assert "max_completion_tokens" not in captured[-1]


def test_request_budget_equal_context_and_output_ceiling_does_not_reject_trivial_request() -> None:
    # Default reserve when endpoint advertises max_output_tokens == context_window
    provider = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "local-8k",
            "context_window": 8192,
            "max_output_tokens": 8192,
        }
    )
    req = ChatRequest(messages=[Message(role="user", content="hello")])
    decision = provider.request_budget(req, context_estimate=50)
    assert isinstance(decision, dict)
    assert decision["max_output_tokens"] == 2048
    assert decision["input_limit_tokens"] == 6144

    # Configured max_tokens=1024 is honored even when max_output_ceiling == context_window
    provider_cfg = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "local-8k",
            "context_window": 8192,
            "max_output_tokens": 8192,
            "max_tokens": 1024,
        }
    )
    decision_cfg = provider_cfg.request_budget(req, context_estimate=50)
    assert isinstance(decision_cfg, dict)
    assert decision_cfg["max_output_tokens"] == 1024
    assert decision_cfg["input_limit_tokens"] == 7168


def test_request_budget_rejects_zero_and_negative_output_caps() -> None:
    provider = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "Qwen4-35B-A3B",
            "context_window": 131072,
        }
    )
    req = ChatRequest(messages=[Message(role="user", content="hello")])
    for bad in (0, -1, True):
        with pytest.raises(KernelContextLengthError, match="positive integer"):
            provider.request_budget(req, context_estimate=50, request_options={"max_output_tokens": bad})


@pytest.mark.asyncio
async def test_request_budget_concurrent_probe_and_cancellation() -> None:
    import asyncio

    provider = ChatCompletionsProvider(
        config={"base_url": "http://127.0.0.1:8000/v1", "default_model": "Qwen4-35B-A3B"}
    )
    gate = asyncio.Event()
    calls = 0

    async def _slow_list():
        nonlocal calls
        calls += 1
        await gate.wait()
        return SimpleNamespace(
            data=[SimpleNamespace(id="Qwen4-35B-A3B", meta={"n_ctx": 65536})],
            has_next_page=lambda: False,
        )

    mock_client = MagicMock()
    mock_client.models.list = AsyncMock(side_effect=_slow_list)
    provider._client = mock_client

    req = ChatRequest(messages=[Message(role="user", content="hello")])

    # First caller gets cancelled while probing: must NOT permanently suppress probing
    task_cancelled = asyncio.create_task(provider.request_budget(req, context_estimate=100))
    await asyncio.sleep(0)
    task_cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task_cancelled
    assert provider._endpoint_metadata_probed is False

    # Two concurrent callers share one probe and both receive the discovered budget
    t1 = asyncio.create_task(provider.request_budget(req, context_estimate=100))
    t2 = asyncio.create_task(provider.request_budget(req, context_estimate=100))
    await asyncio.sleep(0)
    gate.set()
    d1, d2 = await asyncio.gather(t1, t2)
    assert isinstance(d1, dict) and d1["context_window_tokens"] == 65536
    assert isinstance(d2, dict) and d2["context_window_tokens"] == 65536
    # 1 cancelled attempt + 1 shared probe = 2 total list calls
    assert calls == 2


@pytest.mark.parametrize(
    ("context_window", "expected_output"),
    [
        (131072, 32768),
        (262144, 32768),
        (65536, 16384),
        (32768, 8192),
        (8192, 2048),
    ],
)
def test_get_info_scales_default_max_output_tokens_with_context_window(
    context_window: int, expected_output: int
) -> None:
    provider = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "Qwen4-35B-A3B",
            "context_window": context_window,
        }
    )
    info = provider.get_info()
    assert info.defaults["context_window"] == context_window
    assert info.defaults["max_output_tokens"] == expected_output


def test_get_info_respects_explicit_max_tokens_and_max_output_tokens() -> None:
    provider_max_tokens = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "Qwen4-35B-A3B",
            "context_window": 131072,
            "max_tokens": 6144,
        }
    )
    assert provider_max_tokens.get_info().defaults["max_output_tokens"] == 6144

    provider_max_out = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "Qwen4-35B-A3B",
            "context_window": 131072,
            "max_tokens": 6144,
            "max_output_tokens": 16384,
        }
    )
    assert provider_max_out.get_info().defaults["max_output_tokens"] == 16384


@pytest.mark.asyncio
async def test_request_budget_discovers_llamacpp_tokenize_and_returns_provider_count() -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {
                            "id": "Qwen4-35B-A3B",
                            "meta": {"n_ctx": 131072},
                        }
                    ],
                },
            )
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "<|im_start|>user\nhi<|im_end|>"})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": list(range(420))})
        return httpx.Response(404)

    provider = ChatCompletionsProvider(
        config={
            "base_url": "http://127.0.0.1:8000/v1",
            "default_model": "Qwen4-35B-A3B",
            "api_key": "test-local-key",
        }
    )
    provider._client = openai.AsyncOpenAI(
        base_url="http://127.0.0.1:8000/v1",
        api_key="test-local-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    try:
        req = ChatRequest(messages=[Message(role="user", content="hello world")])
        pending = provider.request_budget(req, context_estimate=50)
        assert inspect.isawaitable(pending)
        decision = await pending
        assert isinstance(decision, dict)
        assert provider._tokenize_mode == "llamacpp"
        assert decision["measurement"] == {
            "kind": "provider_count",
            "source": "chat_completions.llamacpp_tokenize",
            "input_tokens": 420,
        }
        assert decision["estimated_input_tokens"] >= 420 + 64

        # Image requests must NOT falsely claim provider_count since /tokenize
        # does not count vision patches.
        img_req = ChatRequest(
            messages=[
                Message(
                    role="user",
                    content=[
                        TextBlock(text="describe"),
                        ImageBlock(
                            source={
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "A" * 5000,
                            }
                        ),
                    ],
                )
            ]
        )
        img_pending = provider.request_budget(img_req, context_estimate=200)
        img_decision = await img_pending if inspect.isawaitable(img_pending) else img_pending
        assert isinstance(img_decision, dict)
        assert "measurement" not in img_decision
        assert img_decision["estimated_input_tokens"] < 1000
    finally:
        await provider.close()


@pytest.mark.asyncio
async def test_request_budget_discovers_vllm_tokenize_and_caches_unsupported() -> None:
    def vllm_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "llama-3", "max_model_len": 65536}]},
            )
        if request.url.path == "/apply-template":
            return httpx.Response(404)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": 310, "max_model_len": 65536})
        return httpx.Response(404)

    provider = ChatCompletionsProvider(
        config={"base_url": "http://127.0.0.1:8001/v1", "default_model": "llama-3"}
    )
    provider._client = openai.AsyncOpenAI(
        base_url="http://127.0.0.1:8001/v1",
        api_key="not-needed",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(vllm_handler)),
    )
    try:
        req = ChatRequest(messages=[Message(role="user", content="hello vllm")])
        pending = provider.request_budget(req, context_estimate=20)
        assert inspect.isawaitable(pending)
        decision = await pending
        assert isinstance(decision, dict)
        assert provider._tokenize_mode == "vllm_chat"
        assert decision["measurement"] == {
            "kind": "provider_count",
            "source": "chat_completions.vllm_chat_tokenize",
            "input_tokens": 310,
        }
    finally:
        await provider.close()

    # Unsupported backend caches "unsupported" and stays synchronous afterward
    probe_count = 0

    def unsupported_handler(request: httpx.Request) -> httpx.Response:
        nonlocal probe_count
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "remote-m", "context_length": 32768}]},
            )
        probe_count += 1
        return httpx.Response(404)

    remote = ChatCompletionsProvider(
        config={"base_url": "https://api.example.invalid/v1", "default_model": "remote-m"}
    )
    remote._client = openai.AsyncOpenAI(
        base_url="https://api.example.invalid/v1",
        api_key="test-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(unsupported_handler)),
    )
    try:
        req = ChatRequest(messages=[Message(role="user", content="hi")])
        d1 = await remote.request_budget(req, context_estimate=20)
        assert isinstance(d1, dict)
        assert remote._tokenize_mode == "unsupported"
        assert "measurement" not in d1
        first_probes = probe_count
        d2 = remote.request_budget(req, context_estimate=20)
        assert not inspect.isawaitable(d2)
        assert probe_count == first_probes
    finally:
        await remote.close()


@pytest.mark.asyncio
async def test_get_info_advertises_provider_count_for_llamacpp_and_vllm() -> None:
    """get_info() advertises request_budget:provider_count once /tokenize + context_window are confirmed."""

    def llamacpp_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "Qwen4-35B-A3B", "meta": {"n_ctx": 131072}}]},
            )
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "<|im_start|>user\nhi<|im_end|>"})
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3, 4]})
        return httpx.Response(404)

    provider = ChatCompletionsProvider(
        config={"base_url": "http://127.0.0.1:8000/v1", "default_model": "Qwen4-35B-A3B"}
    )
    provider._client = openai.AsyncOpenAI(
        base_url="http://127.0.0.1:8000/v1",
        api_key="not-needed",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(llamacpp_handler)),
    )
    try:
        assert "request_budget:provider_count" not in provider.get_info().capabilities
        models = await provider.list_models()
        assert [m.id for m in models] == ["Qwen4-35B-A3B"]
        assert provider._tokenize_mode == "llamacpp"
        assert "request_budget:provider_count" in provider.get_info().capabilities
    finally:
        await provider.close()

    def vllm_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "llama-3", "max_model_len": 65536}]},
            )
        if request.url.path == "/tokenize":
            import json

            body = json.loads(request.content.decode())
            if body.get("model") == "llama-3":
                return httpx.Response(200, json={"count": 42})
            return httpx.Response(400)
        return httpx.Response(404)

    # Even without an explicit default_model, vLLM /tokenize probe uses the discovered model ID.
    vllm_provider = ChatCompletionsProvider(config={"base_url": "http://127.0.0.1:8001/v1"})
    vllm_provider._client = openai.AsyncOpenAI(
        base_url="http://127.0.0.1:8001/v1",
        api_key="not-needed",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(vllm_handler)),
    )
    try:
        await vllm_provider.list_models()
        assert vllm_provider._tokenize_mode == "vllm_chat"
        assert "request_budget:provider_count" in vllm_provider.get_info().capabilities
    finally:
        await vllm_provider.close()


@pytest.mark.asyncio
async def test_get_info_omits_provider_count_when_unsupported_or_context_unknown() -> None:
    """Generic endpoints without /tokenize or without a known context_window never advertise provider_count."""

    def generic_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "remote-m", "context_length": 32768}]},
            )
        return httpx.Response(404)

    generic = ChatCompletionsProvider(
        config={"base_url": "https://api.example.invalid/v1", "default_model": "remote-m"}
    )
    generic._client = openai.AsyncOpenAI(
        base_url="https://api.example.invalid/v1",
        api_key="test-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(generic_handler)),
    )
    try:
        await generic.list_models()
        assert generic._tokenize_mode == "unsupported"
        assert "request_budget:provider_count" not in generic.get_info().capabilities
    finally:
        await generic.close()

    no_ctx = ChatCompletionsProvider(config={"base_url": "http://127.0.0.1:8000/v1"})
    no_ctx._tokenize_mode = "llamacpp"
    assert "request_budget:provider_count" not in no_ctx.get_info().capabilities
