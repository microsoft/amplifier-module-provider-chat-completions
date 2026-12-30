"""Amplifier provider module for OpenAI-compatible chat completions.

This module mounts a ChatCompletionsProvider into the Amplifier coordinator,
making it available as the 'chat-completions' provider.
"""

import asyncio
import difflib
import json
import logging
import math
import os
import re
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Mapping
from decimal import Decimal
from typing import Any

import openai

from ._cost import compute_cost
from ._model_listing import ModelFilters, selector_schema
from ._images import (
    UNAVAILABLE,
    contains_images,
    diagnostic_copy,
    known_image_values,
    tool_output_text,
    user_image_part,
)

from amplifier_core.utils.retry import RetryConfig, retry_with_backoff
from amplifier_core.utils import redact_secrets
from amplifier_core.llm_errors import AccessDeniedError as KernelAccessDeniedError
from amplifier_core.llm_errors import AuthenticationError as KernelAuthenticationError
from amplifier_core.llm_errors import ContentFilterError as KernelContentFilterError
from amplifier_core.llm_errors import ContextLengthError as KernelContextLengthError
from amplifier_core.llm_errors import InvalidRequestError as KernelInvalidRequestError
from amplifier_core.llm_errors import LLMError as KernelLLMError
from amplifier_core.llm_errors import LLMTimeoutError as KernelLLMTimeoutError
from amplifier_core.llm_errors import NotFoundError as KernelNotFoundError
from amplifier_core.llm_errors import (
    ProviderUnavailableError as KernelProviderUnavailableError,
)
from amplifier_core.llm_errors import RateLimitError as KernelRateLimitError
from amplifier_core.models import ConfigField, ModelInfo, ProviderInfo
from amplifier_core.message_models import (
    ChatRequest,
    ChatResponse,
    ImageBlock,
    Message,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolCallBlock,
    ToolResultBlock,
    ToolSpec,
    Usage,
)
from amplifier_core.content_models import TextContent, ThinkingContent, ToolCallContent

__all__ = ["mount", "ChatCompletionsProvider", "ChatCompletionsChatResponse"]
__amplifier_module_type__ = "provider"

logger = logging.getLogger(__name__)

# Substrings indicating a context-window overflow across OpenAI-compatible
# backends (OpenAI, llama.cpp, vLLM, SGLang, Ollama, LM Studio, OpenRouter).
_CONTEXT_OVERFLOW_MESSAGE_MARKERS: tuple[str, ...] = (
    "context length",
    "too many tokens",
    "maximum context",
    "exceeds the context window",
    "exceeds the available context size",
    "exceeds the context size",
    "exceeds context size",
    "exceeds available context",
    "context_length_exceeded",
    "max_context_length",
    "prompt is too long",
    "input is too long",
)

_REASONING_EFFORT_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:unsupported|invalid|unknown)\s+value\b.{0,80}\breasoning_effort\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\breasoning_effort\b.{0,80}\b(?:"
        r"unsupported\s+value|invalid\s+value|must\s+be\s+one\s+of|"
        r"expected\s+one\s+of|supported\s+values?|allowed\s+values?|"
        r"valid\s+values?|not\s+a\s+valid"
        r")\b",
        re.IGNORECASE,
    ),
)

_REASONING_EFFORT_FIELD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:unrecognized|unknown|unexpected|unsupported|invalid)\s+"
        r"(?:request\s+)?(?:argument|parameter|field|property)s?"
        r"(?:\s+supplied)?\s*[:=]?\s*['\"`]?reasoning_effort['\"`]?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"['\"`]?reasoning_effort['\"`]?\s+(?:"
        r"is\s+(?:not\s+(?:a\s+)?(?:supported|permitted|allowed|recognized|valid)\s*"
        r"(?:parameter|field|argument|property)?|an?\s+(?:unknown|unrecognized|unsupported|unexpected)\s+"
        r"(?:parameter|field|argument|property))"
        r")",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:does\s+not\s+support|extra\s+inputs?\s+are\s+not\s+permitted|"
        r"additional\s+properties\s+are\s+not\s+allowed)\b.{0,40}"
        r"['\"`]?reasoning_effort['\"`]?\b",
        re.IGNORECASE,
    ),
)

_REASONING_EFFORT_PARAM_VALUE_RE = re.compile(
    r"\b(?:unsupported\s+value|invalid\s+value|must\s+be\s+one\s+of|"
    r"expected\s+one\s+of|supported\s+values?|allowed\s+values?|"
    r"valid\s+values?|not\s+a\s+valid)\b",
    re.IGNORECASE,
)

_REASONING_EFFORT_PARAM_FIELD_RE = re.compile(
    r"\b(?:unrecognized|unknown|unexpected|unsupported)\s+"
    r"(?:request\s+)?(?:argument|parameter|field|property)|"
    r"extra\s+inputs?\s+are\s+not\s+permitted|"
    r"additional\s+properties\s+are\s+not\s+allowed|"
    r"does\s+not\s+support\s+['\"`]?reasoning_effort['\"`]?",
    re.IGNORECASE,
)

# Config keys this provider actively reads. `priority` is read by the
# orchestrator's provider-selection logic AND by this module itself
# (self._priority); `extra_request_params` is app-cli-reserved. Both must
# stay allow-listed so users are never told to delete live settings.
_KNOWN_CONFIG_KEYS = frozenset(
    {
        "base_url",
        "api_key",
        "default_model",
        "model",
        "max_tokens",
        "max_output_tokens",
        "context_window",
        "reasoning_effort",
        "temperature",
        "timeout",
        "max_retries",
        "min_retry_delay",
        "max_retry_delay",
        "use_streaming",
        "top_p",
        "stop",
        "seed",
        "parallel_tool_calls",
        "priority",
        "filtered",
        "model_filters",
        "raw",
        "default_headers",
        "instance_id",
        "extra_request_params",
        "close_timeout",
    }
)


def _positive_int(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


# Maximum number of /v1/models pages consumed in a single discovery or metadata
# probe pass before rejecting pagination as non-terminating.
MAX_MODEL_DISCOVERY_PAGES = 100

_OPENAI_UNSET_TYPES: tuple[type[Any], ...] = tuple(
    candidate
    for candidate in (getattr(openai, name, None) for name in ("NotGiven", "Omit"))
    if isinstance(candidate, type)
)

_PAGE_CURSOR_ATTRS: tuple[str, ...] = (
    "next_cursor",
    "cursor",
    "next_page_token",
    "page_token",
    "after",
    "last_id",
    "next_page",
    "next_page_url",
)


class _MalformedModelCatalogError(ValueError):
    """Sanitized non-retryable error for malformed or non-advancing model catalogs."""


def _is_unset_sentinel(value: Any) -> bool:
    return value is None or (
        bool(_OPENAI_UNSET_TYPES) and isinstance(value, _OPENAI_UNSET_TYPES)
    )


def _freeze_pagination_value(value: Any) -> Any:
    """Normalize concrete pagination metadata into a hashable key, or None if absent."""
    if _is_unset_sentinel(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) else value
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    if isinstance(value, bytes):
        return value if value else None
    if type(value).__module__.startswith("httpx") and type(value).__name__ == "URL":
        url_str = str(value).strip()
        return url_str if url_str else None
    if isinstance(value, Mapping):
        items: list[tuple[str, Any]] = []
        for raw_key, raw_val in value.items():
            frozen_val = _freeze_pagination_value(raw_val)
            if frozen_val is not None:
                items.append((str(raw_key), frozen_val))
        if not items:
            return None
        items.sort(key=lambda pair: pair[0])
        return tuple(items)
    if isinstance(value, (list, tuple)):
        frozen_items = tuple(
            frozen
            for item in value
            if (frozen := _freeze_pagination_value(item)) is not None
        )
        return frozen_items if frozen_items else None
    return None


def _freeze_page_info(info: Any) -> Any:
    """Normalize an OpenAI PageInfo (or custom next_page_info return value)."""
    if _is_unset_sentinel(info):
        return None
    direct = _freeze_pagination_value(info)
    if direct is not None:
        return direct
    parts: list[tuple[str, Any]] = []
    for field in ("url", "params", "json"):
        if hasattr(info, field):
            raw = getattr(info, field)
            if callable(raw):
                continue
            frozen = _freeze_pagination_value(raw)
            if frozen is not None:
                parts.append((field, frozen))
    return tuple(parts) if parts else None


def _extract_page_cursor(page: Any) -> Any:
    """Extract a stable, hashable cursor/next-page token from a page, if exposed."""
    next_page_info_fn = getattr(page, "next_page_info", None)
    if callable(next_page_info_fn):
        frozen_info = _freeze_page_info(next_page_info_fn())
        if frozen_info is not None:
            return ("next_page_info", frozen_info)

    for attr in _PAGE_CURSOR_ATTRS:
        if not hasattr(page, attr):
            continue
        raw = getattr(page, attr)
        if callable(raw):
            continue
        if isinstance(raw, bool):
            continue
        frozen = _freeze_pagination_value(raw)
        if frozen is not None:
            return (attr, frozen)

    return None


class _ModelPaginationGuard:
    """Enforce bounded, forward-progressing pagination over /v1/models pages."""

    def __init__(self, max_pages: int = MAX_MODEL_DISCOVERY_PAGES) -> None:
        self._max_pages = max_pages
        self._pages_seen = 0
        self._seen_cursors: set[Any] = set()
        self._seen_page_identities: set[tuple[str, ...]] = set()
        self._seen_empty_without_cursor = False

    def record_page_and_check_next(
        self, page: Any, normalized_ids: tuple[str, ...]
    ) -> bool:
        """Record the current page and validate forward progress before advancing.

        Returns True when the caller should advance via ``await page.get_next_page()``,
        or False when pagination has ended cleanly.
        """
        self._pages_seen += 1
        has_next_fn = getattr(page, "has_next_page", None)
        if not callable(has_next_fn) or not has_next_fn():
            return False

        if not callable(getattr(page, "get_next_page", None)):
            raise _MalformedModelCatalogError(
                "Model discovery pagination missing get_next_page"
            )

        if self._pages_seen >= self._max_pages:
            raise _MalformedModelCatalogError(
                "Model discovery pagination exceeded maximum page limit"
            )

        cursor = _extract_page_cursor(page)
        if cursor is not None:
            if cursor in self._seen_cursors:
                raise _MalformedModelCatalogError(
                    "Model discovery pagination repeated a cursor"
                )
            self._seen_cursors.add(cursor)
        elif normalized_ids:
            if normalized_ids in self._seen_page_identities:
                raise _MalformedModelCatalogError(
                    "Model discovery pagination repeated a page"
                )
            self._seen_page_identities.add(normalized_ids)
        else:
            if self._seen_empty_without_cursor:
                raise _MalformedModelCatalogError(
                    "Model discovery pagination did not advance"
                )
            self._seen_empty_without_cursor = True

        return True


_REASONING_EFFORT_VALUE_CODES: frozenset[str] = frozenset(
    {
        "unsupported_value",
        "invalid_value",
        "invalid_enum_value",
    }
)

_REASONING_EFFORT_FIELD_CODES: frozenset[str] = frozenset(
    {
        "unknown_parameter",
        "unsupported_parameter",
        "unrecognized_request_argument",
    }
)


def _classify_reasoning_effort_error(exc: Exception) -> str | None:
    """Classify a 400/422 error affirmatively attributing rejection to reasoning_effort.

    Returns:
        ``"field"`` if the endpoint affirmatively rejected the ``reasoning_effort``
        parameter itself, ``"value"`` if it rejected the supplied effort value,
        or ``None`` if the error is unrelated or ambiguous. Never classifies from
        echoed request payloads.
    """
    if not isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError)):
        return None

    body = getattr(exc, "body", None)
    structured_msg: str | None = None

    if isinstance(body, Mapping):
        # 1. FastAPI / Pydantic v2 validation error list (`{"detail": [{"loc": ..., "type": ..., "msg": ...}]}`)
        detail = body.get("detail")
        if isinstance(detail, list):
            for item in detail:
                if not isinstance(item, Mapping):
                    continue
                loc = item.get("loc")
                if (
                    isinstance(loc, (list, tuple))
                    and loc
                    and str(loc[-1]).lower() == "reasoning_effort"
                ):
                    err_type = str(item.get("type") or "").lower()
                    if err_type in {"extra_forbidden", "unknown_field"}:
                        return "field"
                    return "value"
            # Structured detail list had no item targeting reasoning_effort.
            return None
        if isinstance(detail, str):
            structured_msg = detail

        # 2. OpenAI-style error object: the OpenAI SDK unwraps `{"error": {...}}`
        #    onto `exc.body` directly, while mock/proxy callers may pass the nested
        #    envelope. Normalize both shapes before reading `param`, `code`, `message`.
        raw_err = body.get("error")
        err_obj: Mapping[str, Any] | None = (
            raw_err if isinstance(raw_err, Mapping) else body
        )
        if err_obj is not None:
            param = err_obj.get("param")
            code = str(err_obj.get("code") or "").strip().lower()
            err_msg = err_obj.get("message")
            if isinstance(param, str) and param.strip():
                if param.strip().lower() != "reasoning_effort":
                    return None
                if code in _REASONING_EFFORT_VALUE_CODES:
                    return "value"
                if code in _REASONING_EFFORT_FIELD_CODES:
                    return "field"
                msg_text = str(err_msg or "")
                if _REASONING_EFFORT_PARAM_VALUE_RE.search(msg_text):
                    return "value"
                if _REASONING_EFFORT_PARAM_FIELD_RE.search(msg_text):
                    return "field"
                return "value"
            if isinstance(err_msg, str):
                structured_msg = err_msg
        if structured_msg is None and isinstance(raw_err, str):
            structured_msg = raw_err

    text = structured_msg if structured_msg is not None else str(exc)
    if "reasoning_effort" not in text.lower():
        return None
    # Check value-rejection patterns BEFORE field-rejection patterns so an error
    # like "Unsupported value: reasoning_effort minimal; supported values low, high"
    # is never misclassified as a model-wide field rejection.
    if any(pattern.search(text) for pattern in _REASONING_EFFORT_VALUE_PATTERNS):
        return "value"
    if any(pattern.search(text) for pattern in _REASONING_EFFORT_FIELD_PATTERNS):
        return "field"
    return None


def _extract_model_metadata(model: Any) -> dict[str, Any]:
    """Extract explicit endpoint-reported limits and capabilities without guessing."""
    if isinstance(model, Mapping):
        raw: dict[str, Any] = dict(model)
    elif hasattr(model, "model_dump") and callable(model.model_dump):
        dumped = model.model_dump()
        raw = dumped if isinstance(dumped, dict) else {}
    elif hasattr(model, "__dict__"):
        raw = dict(vars(model))
    else:
        raw = {}

    meta = raw.get("meta") if isinstance(raw.get("meta"), Mapping) else {}
    top_provider = (
        raw.get("top_provider") if isinstance(raw.get("top_provider"), Mapping) else {}
    )
    architecture = (
        raw.get("architecture") if isinstance(raw.get("architecture"), Mapping) else {}
    )

    context_window = (
        _positive_int(raw.get("context_window"))
        or _positive_int(raw.get("context_length"))
        or _positive_int(raw.get("max_context_length"))
        or _positive_int(raw.get("max_model_len"))
        or _positive_int(meta.get("n_ctx"))
        or 0
    )
    max_output_tokens = (
        _positive_int(raw.get("max_output_tokens"))
        or _positive_int(raw.get("max_completion_tokens"))
        or _positive_int(top_provider.get("max_completion_tokens"))
        or 0
    )

    capabilities: list[str] = []
    input_modalities = architecture.get("input_modalities")
    if isinstance(input_modalities, (list, tuple)) and any(
        isinstance(m, str) and m.lower() == "image" for m in input_modalities
    ):
        capabilities.append("vision")

    raw_caps = raw.get("capabilities")
    if isinstance(raw_caps, Mapping):
        if raw_caps.get("vision") is True and "vision" not in capabilities:
            capabilities.append("vision")
        if raw_caps.get("reasoning") is True and "reasoning" not in capabilities:
            capabilities.append("reasoning")
        if raw_caps.get("tools") is True and "tools" not in capabilities:
            capabilities.append("tools")
    elif isinstance(raw_caps, (list, tuple)):
        lowered = {c.lower() for c in raw_caps if isinstance(c, str)}
        if lowered & {"vision", "multimodal"} and "vision" not in capabilities:
            capabilities.append("vision")
        if lowered & {"reasoning", "thinking"} and "reasoning" not in capabilities:
            capabilities.append("reasoning")
        if (
            lowered & {"tools", "tool_use", "function_calling"}
            and "tools" not in capabilities
        ):
            capabilities.append("tools")

    return {
        "context_window": context_window,
        "max_output_tokens": max_output_tokens,
        "capabilities": capabilities,
    }


def _warn_unknown_config_keys(config: dict[str, Any]) -> None:
    """Warn (never fail) about config keys this provider doesn't recognize,
    with a difflib did-you-mean suggestion for likely typos."""
    for key in config:
        if key in _KNOWN_CONFIG_KEYS:
            continue
        suggestions = difflib.get_close_matches(key, _KNOWN_CONFIG_KEYS, n=1)
        hint = f" Did you mean '{suggestions[0]}'?" if suggestions else ""
        logger.warning("[PROVIDER] Unknown config key '%s' is ignored.%s", key, hint)


class ChatCompletionsChatResponse(ChatResponse):
    """Extended ChatResponse with event-block support for streaming UI."""

    content_blocks: list[TextContent | ThinkingContent | ToolCallContent] | None = None
    text: str | None = None


class ChatCompletionsProvider:
    """Provider for OpenAI-compatible chat completions API."""

    @staticmethod
    def _config_bool(value: Any) -> bool:
        """Parse config booleans from YAML or CLI string values."""
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        return str(value).strip().lower() in ("1", "true", "yes", "on")

    @staticmethod
    def _config_int(value: Any, default: int) -> int:
        """Parse an int config value with a safe fallback."""
        if value is None:
            return default
        try:
            return int(value)
        except (TypeError, ValueError):
            logger.warning(
                "[PROVIDER] Invalid integer config value %r; using default %s",
                value,
                default,
            )
            return default

    @staticmethod
    def _config_float(value: Any, default: float | None) -> float | None:
        """Parse a float config value with a safe fallback."""
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            logger.warning(
                "[PROVIDER] Invalid float config value %r; using default %s",
                value,
                default,
            )
            return default

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        coordinator: Any | None = None,
        add_cost: Any | None = None,
    ) -> None:
        """Initialise the provider with config and coordinator.

        Args:
            config: Provider configuration object.
            coordinator: Amplifier coordinator instance.
            add_cost: Optional callback invoked with the Decimal cost after
                each compute_cost() call.  Provided by mount() to accumulate
                the running session total directly at the compute site.
        """
        self.config = config or {}
        self.coordinator = coordinator
        self._add_cost = add_cost
        _warn_unknown_config_keys(self.config)

        # Name: honor per-instance config so multiple chat-completions providers
        # can be mounted with distinct routing identities. Falls back to the
        # generic "chat-completions" name when not specified.
        self.name: str = str(self.config.get("name", "chat-completions"))

        # base_url: env var takes precedence over config. Intentionally has NO
        # hardcoded default — an absent base_url must remain empty so that the
        # mount() silent-skip guard below fires, and so the ValueError in the
        # `client` property can signal a real misconfiguration at call time.
        # A default of "http://localhost:8080/v1" would mask missing config
        # behind a broken connection to a probably-non-existent local server.
        _configured_base_url = self.config.get("base_url")
        self._base_url: str = os.environ.get(
            "CHAT_COMPLETIONS_BASE_URL",
            str(_configured_base_url) if _configured_base_url else "",
        )

        # Explicit per-instance credentials take precedence over the environment fallback.
        # Empty string is rejected by the OpenAI client library, so we use
        # "not-needed" as a safe placeholder for local/keyless deployments.
        self._api_key: str = (
            self.config.get("api_key")
            or os.environ.get("CHAT_COMPLETIONS_API_KEY")
            or "not-needed"
        )

        # Prefer `default_model` (written by amplifier-app-cli's wizard to match
        # anthropic/openai conventions). Fall back to `model` for settings.yaml
        # files that still use the legacy key. Finally fall back to "default".
        self._model: str = str(
            self.config.get("default_model") or self.config.get("model") or "default"
        )
        self._client: openai.AsyncOpenAI | None = None
        # Silence while a model works is not evidence of a failed request.
        self._timeout: float | None = self._config_float(
            self.config.get("timeout"), None
        )
        self._sdk_timeout = openai.Timeout(self._timeout, connect=5.0, pool=5.0)
        self._temperature: float = self._config_float(
            self.config.get("temperature", 0.7), 0.7
        )
        self._max_tokens: int = self._config_int(
            self.config.get("max_tokens", 4096), 4096
        )
        _ctx_raw = self.config.get("context_window")
        _ctx_val = self._config_int(_ctx_raw, 0) if _ctx_raw is not None else 0
        self._context_window: int | None = _ctx_val if _ctx_val > 0 else None
        _max_out_raw = self.config.get("max_output_tokens")
        _max_out_val = (
            self._config_int(_max_out_raw, 0) if _max_out_raw is not None else 0
        )
        self._max_output_tokens: int | None = _max_out_val if _max_out_val > 0 else None
        _effort_raw = self.config.get("reasoning_effort")
        self._reasoning_effort: str | None = (
            _effort_raw.strip()
            if isinstance(_effort_raw, str) and _effort_raw.strip()
            else None
        )
        self._unsupported_reasoning_effort: set[tuple[str, str]] = set()
        self._endpoint_model_metadata: dict[str, dict[str, Any]] = {}
        self._endpoint_metadata_probed: bool = False
        self._endpoint_metadata_lock: asyncio.Lock | None = None
        self._tokenize_mode: str | None = None
        self._tokenize_lock: asyncio.Lock | None = None
        self._apply_template_supports_tools: bool = True
        self._budget_calibration: dict[str, tuple[float, int, int]] = {}
        # Ceiling on how long close() will wait for the HTTP client to shut
        # down. An httpx transport with a wedged connection can leave
        # AsyncOpenAI.close() pending indefinitely; without a bound, that
        # hangs session cleanup for the whole process. See close().
        self._close_timeout: float = self._config_float(
            self.config.get("close_timeout", 5.0), 5.0
        )
        self._max_retries: int = self._config_int(self.config.get("max_retries", 3), 3)
        self._min_retry_delay: float = self._config_float(
            self.config.get("min_retry_delay", 1.0), 1.0
        )
        self._max_retry_delay: float = self._config_float(
            self.config.get("max_retry_delay", 30.0), 30.0
        )
        self._repaired_tool_ids: set[str] = set()
        self._use_streaming: bool = self._config_bool(
            self.config.get("use_streaming", True)
        )

        # Task 5: Optional generation params
        _top_p_val = self.config.get("top_p")
        self._top_p: float | None = (
            self._config_float(_top_p_val, 0.0) if _top_p_val is not None else None
        )
        self._stop: list[str] | None = self.config.get("stop")
        _seed_val = self.config.get("seed")
        self._seed: int | None = (
            self._config_int(_seed_val, 0) if _seed_val is not None else None
        )
        self._parallel_tool_calls: bool = self._config_bool(
            self.config.get("parallel_tool_calls", True)
        )

        # Task 6: priority
        self._priority: int = self._config_int(self.config.get("priority", 100), 100)

        # All actual endpoint IDs by default. Preserve explicitly configured legacy
        # filtering, but canonical configuration and per-call mappings replace it.
        self._filtered: bool = self._config_bool(self.config.get("filtered", False))
        self._model_filters = ModelFilters.parse(
            self.config["model_filters"]
            if "model_filters" in self.config
            else (
                {"legacy_filtered_model": self._model}
                if self._filtered and self._model != "default"
                else {}
            )
        )

        # Task 8: raw
        self._raw: bool = self._config_bool(self.config.get("raw", False))

        # Optional default HTTP headers forwarded to the OpenAI client
        # constructor (``default_headers=``), applied to every request. Named to
        # match provider-anthropic, which likewise sets
        # ``AsyncAnthropic(default_headers=...)`` from config. Needed to reach
        # endpoints fronted by a WAF that blocks non-browser clients (e.g. a
        # Runpod pod proxy behind Cloudflare returns 403 "error code: 1010"
        # unless a browser-like User-Agent is sent); a User-Agent set here
        # overrides the OpenAI SDK's default.
        _default_headers = self.config.get("default_headers")
        self._default_headers: dict[str, str] | None = (
            {str(k): str(v) for k, v in _default_headers.items()}
            if isinstance(_default_headers, dict)
            else None
        )

        # Arbitrary OpenAI-compatible request params merged in last (after
        # every other param is computed) -- an escape hatch for any
        # chat.completions.create() kwarg this provider doesn't expose a
        # dedicated field for (e.g. presence_penalty, frequency_penalty,
        # logit_bias, response_format).
        _extra_raw = self.config.get("extra_request_params")
        if _extra_raw is not None and not isinstance(_extra_raw, dict):
            logger.warning(
                "[PROVIDER] Config key 'extra_request_params' must be a "
                "dict; got %s. Ignoring.",
                type(_extra_raw).__name__,
            )
            _extra_raw = None
        self._extra_request_params: dict[str, Any] = _extra_raw or {}

    @property
    def client(self) -> openai.AsyncOpenAI:
        """Lazily initialize the OpenAI client on first access."""
        if self._client is None:
            if not self._base_url:
                raise ValueError(
                    "base_url must be configured for API calls. "
                    "Set base_url in config or CHAT_COMPLETIONS_BASE_URL env var."
                )
            self._client = openai.AsyncOpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                timeout=self._sdk_timeout,
                default_headers=self._default_headers,
                max_retries=0,  # Intentional: disables the openai SDK's built-in retry
                # layer. The provider manages retries itself via
                # retry_with_backoff() from amplifier-core.
            )
        return self._client

    def _translate_error(
        self, exc: Exception, *, image_request: bool = False
    ) -> KernelLLMError:
        """Translate an OpenAI SDK exception to a kernel error type.

        Maps OpenAI SDK exceptions to the shared kernel error vocabulary so that
        downstream code can catch rate limits, auth failures, etc. without
        provider-specific knowledge.

        Args:
            exc: The original exception from the OpenAI SDK or asyncio.

        Returns:
            A KernelLLMError subclass with provider, model, and retryable set.
            The __cause__ attribute is set to the original exception.
        """
        provider = self.name
        model = self._model
        err: KernelLLMError
        # Compatible backends can echo entire image requests, including signed
        # URLs and bare base64, in otherwise ordinary SDK exception strings.
        message = (
            "Chat Completions image request failed (backend details omitted)"
            if image_request
            else str(exc)
        )

        # Check specific OpenAI error types before the broader APIStatusError,
        # since many specific errors (RateLimitError, AuthenticationError, etc.)
        # are subclasses of APIStatusError.
        if isinstance(exc, openai.APITimeoutError):
            err = KernelLLMTimeoutError(
                message,
                provider=provider,
                model=model,
                retryable=True,
            )
        elif isinstance(exc, openai.APIConnectionError):
            err = KernelProviderUnavailableError(
                message,
                provider=provider,
                model=model,
                retryable=True,
            )
        elif isinstance(exc, openai.RateLimitError):
            err = KernelRateLimitError(
                message,
                provider=provider,
                model=model,
                retryable=True,
            )
        elif isinstance(exc, openai.BadRequestError):
            msg = str(exc).lower()
            if any(marker in msg for marker in _CONTEXT_OVERFLOW_MESSAGE_MARKERS):
                context_message = (
                    "Chat Completions request exceeded context length (backend details omitted)"
                    if image_request
                    else message
                )
                err = KernelContextLengthError(
                    context_message,
                    provider=provider,
                    model=model,
                    retryable=False,
                )
            elif "content filter" in msg or "safety" in msg or "blocked" in msg:
                err = KernelContentFilterError(
                    message,
                    provider=provider,
                    model=model,
                    retryable=False,
                )
            else:
                err = KernelInvalidRequestError(
                    message,
                    provider=provider,
                    model=model,
                    retryable=False,
                )
        elif isinstance(exc, openai.AuthenticationError):
            err = KernelAuthenticationError(
                message,
                provider=provider,
                model=model,
                retryable=False,
            )
        elif isinstance(exc, openai.PermissionDeniedError):
            err = KernelAccessDeniedError(
                message,
                provider=provider,
                model=model,
                retryable=False,
            )
        elif isinstance(exc, openai.NotFoundError):
            err = KernelNotFoundError(
                message,
                provider=provider,
                model=model,
                retryable=False,
            )
        elif isinstance(exc, openai.APIStatusError):
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code is not None and 500 <= status_code < 600:
                err = KernelProviderUnavailableError(
                    message,
                    provider=provider,
                    model=model,
                    status_code=status_code,
                    retryable=True,
                )
            else:
                err = KernelLLMError(
                    message,
                    provider=provider,
                    model=model,
                )
        elif isinstance(exc, asyncio.TimeoutError):
            err = KernelLLMTimeoutError(
                message,
                provider=provider,
                model=model,
                retryable=True,
            )
        else:
            err = KernelLLMError(
                message,
                provider=provider,
                model=model,
                retryable=True,
            )

        err.__cause__ = None if image_request else exc
        return err

    async def _emit_event(
        self,
        name: str,
        payload: dict[str, Any],
        *,
        image_values: tuple[str, ...] = (),
    ) -> None:
        """Emit an observability event via the coordinator's hooks, if available.

        Safely checks that self.coordinator is not None and has a hooks
        attribute before delegating to coordinator.hooks.emit.  This allows
        the provider to be used without a coordinator (e.g. in unit tests)
        without crashing.

        Args:
            name: The event name (e.g. 'llm:request', 'llm:response').
            payload: The event payload dict.
        """
        if self.coordinator is not None and hasattr(self.coordinator, "hooks"):
            await self.coordinator.hooks.emit(
                name, redact_secrets(diagnostic_copy(payload, image_values))
            )

    def _find_missing_tool_results(
        self, messages: list[Message]
    ) -> list[tuple[int, str, str]]:
        """Find tool calls that have no corresponding tool result.

        Returns list of (msg_idx, call_id, tool_name) tuples for each
        orphaned tool call, skipping already-repaired IDs.
        """
        # Collect all tool_call_ids that already have results
        existing_results: set[str] = set()
        for msg in messages:
            if msg.role == "tool" and msg.tool_call_id:
                existing_results.add(msg.tool_call_id)
            if msg.role == "tool" and isinstance(msg.content, list):
                for block in msg.content:
                    if isinstance(block, ToolResultBlock):
                        existing_results.add(block.tool_call_id)

        orphans: list[tuple[int, str, str]] = []
        for idx, msg in enumerate(messages):
            if msg.role != "assistant" or not isinstance(msg.content, list):
                continue
            for block in msg.content:
                if isinstance(block, ToolCallBlock):
                    call_id = block.id
                    if (
                        call_id
                        and call_id not in existing_results
                        and call_id not in self._repaired_tool_ids
                    ):
                        orphans.append((idx, call_id, block.name or "unknown"))
        return orphans

    def _create_synthetic_result_message(self, call_id: str, tool_name: str) -> Message:
        """Create a synthetic tool result for an orphaned tool call."""
        return Message(
            role="tool",
            tool_call_id=call_id,
            content=(
                f"[Tool '{tool_name}' result not available"
                " \u2014 call was orphaned in conversation history]"
            ),
        )

    def _apply_jit_repair(
        self,
        messages: list[Message],
        orphans: list[tuple[int, str, str]],
    ) -> list[Message]:
        """Insert synthetic tool results and bridging messages.

        Processes orphan groups in REVERSE index order so that insertions
        don't shift indices of earlier groups. For each group of orphans
        at a given assistant message index:
          1. Insert synthetic tool results immediately after the assistant message
          2. If the message following the synthetics is a user message,
             insert a bridging assistant message to maintain valid turn ordering
        """
        result = list(messages)

        # Group orphans by assistant message index
        groups: dict[int, list[tuple[str, str]]] = defaultdict(list)
        for msg_idx, call_id, tool_name in orphans:
            groups[msg_idx].append((call_id, tool_name))

        # Process in reverse index order so insertions don't shift earlier indices
        for msg_idx in sorted(groups.keys(), reverse=True):
            insert_pos = msg_idx + 1
            synthetics: list[Message] = []
            for call_id, tool_name in groups[msg_idx]:
                synthetics.append(
                    self._create_synthetic_result_message(call_id, tool_name)
                )
                self._repaired_tool_ids.add(call_id)

            # Check if next message after insertion point is a user message
            needs_bridge = (
                insert_pos < len(result) and result[insert_pos].role == "user"
            )

            # Insert synthetics
            for i, synthetic in enumerate(synthetics):
                result.insert(insert_pos + i, synthetic)

            # Insert bridging assistant message if needed
            if needs_bridge:
                bridge_pos = insert_pos + len(synthetics)
                result.insert(
                    bridge_pos,
                    Message(
                        role="assistant",
                        content="I'll continue with the next step.",
                    ),
                )

        return result

    async def _repair_tool_sequence(self, messages: list[Message]) -> list[Message]:
        """Repair orphaned tool calls with synthetic results and bridging messages.

        Detects assistant messages with ToolCallBlock entries that have no
        corresponding tool result. For each orphan, inserts a synthetic result
        and optionally a bridging assistant message before the next user message.

        Tracks repaired IDs to prevent duplicate repairs across calls.
        Clears the tracking set when it exceeds 1000 entries to bound memory.

        Args:
            messages: Internal message list to inspect and (possibly) repair.

        Returns:
            The (possibly modified) message list with synthetic results injected.
        """
        # Bound memory: clear tracking set if it has grown too large
        if len(self._repaired_tool_ids) > 1000:
            self._repaired_tool_ids.clear()

        orphans = self._find_missing_tool_results(messages)
        if not orphans:
            return messages

        result = self._apply_jit_repair(messages, orphans)

        # Emit repair event
        repaired_ids = [orphan[1] for orphan in orphans]
        if self.coordinator is not None and hasattr(self.coordinator, "hooks"):
            await self.coordinator.hooks.emit(
                "provider:tool_sequence_repaired",
                {
                    "provider": self.name,
                    "model": self._model,
                    "repaired_count": len(repaired_ids),
                    "repaired_tool_ids": repaired_ids,
                },
            )

        return result

    def _convert_messages_to_wire(
        self, messages: list[Message]
    ) -> list[dict[str, Any]]:
        """Convert internal Message list to OpenAI-compatible wire format.

        Maps roles, joins text blocks, drops thinking blocks, converts tool
        call blocks to the ``tool_calls`` array, and converts tool result blocks
        to ``role: 'tool'`` messages.  Images are converted to ``image_url``
        content items.

        Developer messages are wrapped in <context_file> XML and mapped to
        user role (matching the Anthropic provider convention).

        Args:
            messages: Internal message list from the ChatRequest.

        Returns:
            List of dicts suitable for ``client.chat.completions.create``.
        """
        wire: list[dict[str, Any]] = []

        # Prepend developer messages before user messages in wire format.
        ordered = [m for m in messages if m.role == "developer"] + [
            m for m in messages if m.role != "developer"
        ]

        for message in ordered:
            # Task 9: developer role -> user role with <context_file> XML wrapping
            if message.role == "developer":
                text = message.content if isinstance(message.content, str) else ""
                if isinstance(message.content, list):
                    text_parts_dev: list[str] = []
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            text_parts_dev.append(block.text)
                        elif isinstance(block, ImageBlock):
                            text_parts_dev.append(UNAVAILABLE)
                    text = "\n".join(text_parts_dev)
                wire.append(
                    {
                        "role": "user",
                        "content": f"<context_file>\n{text}\n</context_file>",
                    }
                )
                continue

            role = message.role
            content = message.content

            if isinstance(content, str):
                msg = {"role": role, "content": content}
                if role == "tool":
                    if not message.tool_call_id:
                        raise ValueError("A string tool result requires tool_call_id")
                    msg["tool_call_id"] = message.tool_call_id
                    msg["content"] = self._tool_status_text(message, content)
                wire.append(msg)
                continue

            # Canonical direct role=tool content is not a user multimodal turn.
            # Chat Completions tool.content permits text, not image_url parts.
            if role == "tool" and not any(
                isinstance(block, ToolResultBlock) for block in content
            ):
                if not message.tool_call_id:
                    raise ValueError("A tool result requires tool_call_id")
                if contains_images(content):
                    self._validate_image_tool_result(wire, message.tool_call_id)
                    text = tool_output_text(content)
                else:
                    text = "\n".join(
                        block.text for block in content if isinstance(block, TextBlock)
                    )
                msg = {
                    "role": "tool",
                    "tool_call_id": message.tool_call_id,
                    "content": self._tool_status_text(message, text),
                }
                if message.name:
                    msg["name"] = message.name
                wire.append(msg)
                continue

            # List of content blocks — iterate and classify.
            text_parts: list[str] = []
            tool_calls_wire: list[dict[str, Any]] = []
            ordered_parts: list[dict[str, Any]] = []
            has_image = False
            tool_result_blocks: list[ToolResultBlock] = []

            for block in content:
                if isinstance(block, TextBlock):
                    text_parts.append(block.text)
                    ordered_parts.append({"type": "text", "text": block.text})
                elif isinstance(block, ThinkingBlock):
                    pass  # Silently drop thinking blocks
                elif isinstance(block, ToolCallBlock):
                    tool_calls_wire.append(
                        {
                            "id": block.id,
                            "type": "function",
                            "function": {
                                "name": block.name,
                                "arguments": json.dumps(block.input),
                            },
                        }
                    )
                elif isinstance(block, ToolResultBlock):
                    tool_result_blocks.append(block)
                elif isinstance(block, ImageBlock):
                    has_image = True
                    part = (
                        user_image_part(block)
                        if role == "user"
                        else {"type": "text", "text": UNAVAILABLE}
                    )
                    ordered_parts.append(part)
                    if part["type"] == "text":
                        text_parts.append(part["text"])

            if tool_result_blocks:
                # Chat Completions needs one correlated tool message per result.
                # Mixed content cannot be silently overridden by a result block.
                if any(not isinstance(block, ToolResultBlock) for block in content):
                    raise ValueError(
                        "Tool results cannot be mixed with other content blocks"
                    )
                for block in tool_result_blocks:
                    if not block.tool_call_id:
                        raise ValueError("A tool result requires tool_call_id")
                    if contains_images(block.output):
                        if (
                            message.tool_call_id
                            and message.tool_call_id != block.tool_call_id
                        ):
                            raise ValueError("Image tool result IDs disagree")
                        self._validate_image_tool_result(wire, block.tool_call_id)
                    wire.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.tool_call_id,
                            "content": self._tool_status_text(
                                message,
                                self._tool_status_text(
                                    block, tool_output_text(block.output)
                                ),
                            ),
                        }
                    )
                continue

            msg: dict[str, Any] = {"role": role}

            if has_image and any(p["type"] == "image_url" for p in ordered_parts):
                msg["content"] = ordered_parts
            elif text_parts:
                msg["content"] = "\n".join(text_parts)
            else:
                msg["content"] = None

            if tool_calls_wire:
                msg["tool_calls"] = tool_calls_wire

            wire.append(msg)

        # Coalesce system messages, mirroring provider-anthropic and
        # provider-openai: both extract every system message regardless of
        # position and join them with "\n\n". Those providers route the result
        # to a top-level param (Anthropic ``system=``, OpenAI Responses
        # ``instructions=``); the Chat Completions API has no such param, so the
        # equivalent is a single LEADING system message. This also fixes the
        # opaque HTTP 500 that strict chat templates (e.g. Qwen3 on vLLM) return
        # when a system message appears after user/assistant turns.
        return self._coalesce_system_messages(wire)

    @staticmethod
    def _tool_status_text(result: Message | ToolResultBlock, text: str) -> str:
        """Chat Completions has no is_error field; preserve explicit Core status."""
        extras = result.model_extra or {}
        if "is_error" not in extras:
            return text
        is_error = extras["is_error"]
        if not isinstance(is_error, bool):
            raise ValueError("Tool result is_error status must be boolean")
        return f"[Tool result is_error={is_error}]\n{text}"

    @staticmethod
    def _validate_image_tool_result(wire: list[dict[str, Any]], call_id: str) -> None:
        """Do not attribute unavailable visual evidence to an unrelated call."""
        seen: set[str] = set()
        for previous in reversed(wire):
            # The existing final coalescer moves all system reminders to the
            # beginning; they do not interrupt the final call/result pair.
            if previous["role"] == "system":
                continue
            if previous["role"] == "tool":
                seen.add(previous["tool_call_id"])
                continue
            pending = (
                {call["id"] for call in previous.get("tool_calls", [])}
                if previous["role"] == "assistant"
                else set()
            )
            if call_id in pending and call_id not in seen:
                return
            break
        raise ValueError("Image tool result requires a preceding unmatched tool call")

    @staticmethod
    def _coalesce_system_messages(
        wire: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Merge all system messages into one leading system message.

        Some OpenAI-compatible servers (notably vLLM serving models whose chat
        template only permits a leading system prompt, such as Qwen3) return an
        opaque 500 when a ``system`` message appears after user/assistant turns.
        Amplifier legitimately injects trailing system reminders, so we relocate
        and concatenate them into a single leading system message.
        """
        system_texts: list[str] = []
        rest: list[dict[str, Any]] = []
        for msg in wire:
            if msg.get("role") == "system":
                content = msg.get("content")
                if isinstance(content, str):
                    if content:
                        system_texts.append(content)
                elif content is not None:
                    system_texts.append(str(content))
            else:
                rest.append(msg)
        if not system_texts:
            return wire
        merged: dict[str, Any] = {
            "role": "system",
            "content": "\n\n".join(system_texts),
        }
        return [merged, *rest]

    def _convert_tools_to_wire(self, tools: list[ToolSpec]) -> list[dict[str, Any]]:
        """Convert internal ToolSpec list to OpenAI function-calling wire format.

        Args:
            tools: List of ToolSpec from the ChatRequest.

        Returns:
            List of ``{type: 'function', function: {name, description, parameters}}``
            dicts.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

    def _build_response(self, response: Any) -> ChatCompletionsChatResponse:
        """Build a ChatCompletionsChatResponse from an OpenAI ChatCompletion object.

        Args:
            response: The ChatCompletion returned by the OpenAI SDK.

        Returns:
            A ChatCompletionsChatResponse with content blocks, tool calls, usage,
            content_blocks (for streaming UI), and text.
        """
        choice = response.choices[0]
        message = choice.message

        content: list[Any] = []
        event_blocks: list[TextContent | ThinkingContent | ToolCallContent] = []
        text_parts: list[str] = []

        # Preserve any extended reasoning content as a ThinkingBlock.
        reasoning_content = getattr(message, "reasoning_content", None)
        if reasoning_content:
            content.append(ThinkingBlock(thinking=reasoning_content))
            event_blocks.append(ThinkingContent(text=reasoning_content))

        # Text content → TextBlock.
        if message.content:
            content.append(TextBlock(text=message.content))
            event_blocks.append(TextContent(text=message.content))
            text_parts.append(message.content)

        # Tool calls → ToolCallBlock in content + ToolCall in tool_calls.
        tool_calls: list[ToolCall] | None = None
        if message.tool_calls:
            tool_calls = []
            for tc in message.tool_calls:
                arguments = json.loads(tc.function.arguments)
                content.append(
                    ToolCallBlock(
                        id=tc.id,
                        name=tc.function.name,
                        input=arguments,
                    )
                )
                event_blocks.append(
                    ToolCallContent(
                        id=tc.id, name=tc.function.name, arguments=arguments
                    )
                )
                tool_calls.append(
                    ToolCall(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=arguments,
                    )
                )

        # Usage mapping: OpenAI prompt/completion → kernel input/output.
        usage: Usage | None = None
        if response.usage:
            usage_obj = response.usage
            prompt_tokens = usage_obj.prompt_tokens
            completion_tokens = usage_obj.completion_tokens
            cached = None
            if (
                hasattr(usage_obj, "prompt_tokens_details")
                and usage_obj.prompt_tokens_details
            ):
                cached = (
                    getattr(usage_obj.prompt_tokens_details, "cached_tokens", None)
                )
            usage = Usage(
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                total_tokens=getattr(
                    usage_obj, "total_tokens", prompt_tokens + completion_tokens
                ),
                cache_read_tokens=cached,
            )
            _cost = compute_cost(
                response.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached or 0,
            )
            if _cost is not None:
                usage = usage.model_copy(update={"cost_usd": _cost})
                if self._add_cost is not None:
                    self._add_cost(_cost)

        return ChatCompletionsChatResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=choice.finish_reason,
            content_blocks=event_blocks if event_blocks else None,
            text="".join(text_parts) if text_parts else None,
        )

    @property
    def default_model(self) -> str:
        """Configured default model ID (matches other Amplifier providers)."""
        return self._model

    @default_model.setter
    def default_model(self, value: str) -> None:
        self._model = str(value)

    async def _create_completion_with_effort_fallback(
        self,
        params: dict[str, Any],
        *,
        wire_model: str,
        auto_effort: str | None,
    ) -> Any:
        """Send chat.completions.create(), stripping auto-attached reasoning_effort once if rejected."""
        try:
            return await self.client.chat.completions.create(**params)
        except Exception as exc:
            if auto_effort is None or "reasoning_effort" not in params:
                raise
            rejection = _classify_reasoning_effort_error(exc)
            if rejection is None:
                raise
            retry_params = {k: v for k, v in params.items() if k != "reasoning_effort"}
            try:
                result = await self.client.chat.completions.create(**retry_params)
            except Exception:
                # Only cache when omitting reasoning_effort actually resolves the
                # failure; preserve the original error when fallback also fails.
                raise exc from None
            cache_key = (wire_model, "*" if rejection == "field" else auto_effort)
            self._unsupported_reasoning_effort.add(cache_key)
            logger.debug(
                "[PROVIDER] %s: endpoint rejected reasoning_effort for model=%s (%s); "
                "cached fallback without reasoning_effort",
                self.name,
                wire_model,
                rejection,
            )
            return result

    async def _complete_non_streaming(
        self,
        wire_messages: list[dict[str, Any]],
        wire_tools: list[dict[str, Any]] | None,
        request: "ChatRequest",
        request_options: Mapping[str, Any] | None = None,
    ) -> "tuple[ChatCompletionsChatResponse, Any]":
        """Execute a non-streaming chat completion and return a ChatCompletionsChatResponse.

        Args:
            wire_messages: Messages already converted to OpenAI wire format.
            wire_tools: Tools already converted to OpenAI wire format, or None.
            request: The original ChatRequest (used to resolve model).

        Returns:
            A tuple of (ChatCompletionsChatResponse, raw_api_response).
        """
        model = request.model or self._model
        params: dict[str, Any] = dict(
            model=model,
            messages=wire_messages,
            tools=wire_tools,
            stream=False,
        )
        # Task 5: Add optional generation params when configured
        if self._top_p is not None:
            params["top_p"] = self._top_p
        if self._stop is not None:
            params["stop"] = self._stop
        if self._seed is not None:
            params["seed"] = self._seed
        if wire_tools and self._parallel_tool_calls is not None:
            params["parallel_tool_calls"] = self._parallel_tool_calls
        if self._extra_request_params:
            params.update(self._extra_request_params)
        wire_model = str(params.get("model") or model)
        cap_field, cap_value = self._resolve_wire_output_cap(request, request_options)
        if cap_field is not None and cap_field not in params:
            params[cap_field] = cap_value
        effort, effort_from_extra = self._resolve_reasoning_effort(
            request, request_options
        )
        auto_effort: str | None = None
        if (
            effort is not None
            and not effort_from_extra
            and "reasoning_effort" not in params
            and (wire_model, "*") not in self._unsupported_reasoning_effort
            and (wire_model, effort) not in self._unsupported_reasoning_effort
        ):
            params["reasoning_effort"] = effort
            auto_effort = effort

        params.setdefault("timeout", self._sdk_timeout)
        response = await self._create_completion_with_effort_fallback(
            params, wire_model=wire_model, auto_effort=auto_effort
        )
        return self._build_response(response), response

    async def _complete_streaming(
        self,
        wire_messages: list[dict[str, Any]],
        wire_tools: list[dict[str, Any]] | None,
        request: "ChatRequest",
        request_options: Mapping[str, Any] | None = None,
    ) -> "tuple[ChatCompletionsChatResponse, None]":
        """Execute a streaming chat completion and accumulate chunks into a ChatCompletionsChatResponse.

        Calls the API with ``stream=True``, iterates the async chunk stream, and
        accumulates:
        - ``delta.content`` into a text buffer
        - ``delta.tool_calls`` by index (first chunk per index carries ``id`` and
          ``function.name``; subsequent chunks append to ``function.arguments``)
        - ``reasoning_content`` into a thinking buffer (via ``getattr`` for safety)
        - ``finish_reason`` from the last non-empty choice
        - ``usage`` from the final chunk if present

        Args:
            wire_messages: Messages already converted to OpenAI wire format.
            wire_tools: Tools already converted to OpenAI wire format, or None.
            request: The original ChatRequest (used to resolve model).

        Returns:
            A tuple of (ChatCompletionsChatResponse, None). Streaming has no
            single raw response object to dump, so the second element is always None.
        """
        model = request.model or self._model

        text_buffer: str = ""
        thinking_buffer: str = ""
        # Maps chunk index -> accumulated tool call data
        tool_call_accum: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage: Any = None

        params: dict[str, Any] = dict(
            model=model,
            messages=wire_messages,
            tools=wire_tools,
            stream=True,
            stream_options={"include_usage": True},
        )
        # Task 5: Add optional generation params when configured
        if self._top_p is not None:
            params["top_p"] = self._top_p
        if self._stop is not None:
            params["stop"] = self._stop
        if self._seed is not None:
            params["seed"] = self._seed
        if wire_tools and self._parallel_tool_calls is not None:
            params["parallel_tool_calls"] = self._parallel_tool_calls
        if self._extra_request_params:
            params.update(self._extra_request_params)
        wire_model = str(params.get("model") or model)
        cap_field, cap_value = self._resolve_wire_output_cap(request, request_options)
        if cap_field is not None and cap_field not in params:
            params[cap_field] = cap_value
        effort, effort_from_extra = self._resolve_reasoning_effort(
            request, request_options
        )
        auto_effort: str | None = None
        if (
            effort is not None
            and not effort_from_extra
            and "reasoning_effort" not in params
            and (wire_model, "*") not in self._unsupported_reasoning_effort
            and (wire_model, effort) not in self._unsupported_reasoning_effort
        ):
            params["reasoning_effort"] = effort
            auto_effort = effort

        params.setdefault("timeout", self._sdk_timeout)
        stream = await self._create_completion_with_effort_fallback(
            params, wire_model=wire_model, auto_effort=auto_effort
        )

        # ── Streaming event state ────────────────────────────────────────────
        # One request_id per call; shared across all llm:stream_* events.
        request_id: str = str(uuid.uuid4())
        # block_index -> next sequence number for deltas within that block
        seq: dict[int, int] = {}
        # block_index -> block_type string (for block_end lookup)
        block_types: dict[int, str] = {}
        # "thinking" | "text" | "tool_use:<tc_idx>" -> assigned block_index
        block_index_map: dict[str, int] = {}
        next_block_index: int = 0
        # True once any llm:stream_* event has been emitted (guards stream_aborted)
        partial_emitted: bool = False
        # Evaluate coordinator guard once outside the hot loop
        hooks_available: bool = self.coordinator is not None and hasattr(
            self.coordinator, "hooks"
        )

        try:
            async for chunk in stream:
                # Capture usage if present on any chunk (typically the final one).
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = chunk_usage

                if not chunk.choices:
                    continue

                choice = chunk.choices[0]
                delta = choice.delta

                # Track finish_reason from the last chunk that has one.
                if choice.finish_reason:
                    finish_reason = choice.finish_reason

                # ── Reasoning / thinking deltas ──────────────────────────────
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    thinking_buffer += reasoning
                    if "thinking" not in block_index_map:
                        bidx = next_block_index
                        block_index_map["thinking"] = bidx
                        block_types[bidx] = "thinking"
                        seq[bidx] = 0
                        next_block_index += 1
                        if hooks_available:
                            await self.coordinator.hooks.emit(
                                "llm:stream_block_start",
                                {
                                    "request_id": request_id,
                                    "block_index": bidx,
                                    "block_type": "thinking",
                                },
                            )
                            partial_emitted = True
                    bidx = block_index_map["thinking"]
                    if hooks_available:
                        await self.coordinator.hooks.emit(
                            "llm:stream_block_delta",
                            {
                                "request_id": request_id,
                                "block_index": bidx,
                                "block_type": "thinking",
                                "sequence": seq[bidx],
                                "text": reasoning,
                            },
                        )
                        seq[bidx] += 1
                        partial_emitted = True

                # ── Text deltas ──────────────────────────────────────────────
                if delta.content:
                    text_buffer += delta.content
                    if "text" not in block_index_map:
                        bidx = next_block_index
                        block_index_map["text"] = bidx
                        block_types[bidx] = "text"
                        seq[bidx] = 0
                        next_block_index += 1
                        if hooks_available:
                            await self.coordinator.hooks.emit(
                                "llm:stream_block_start",
                                {
                                    "request_id": request_id,
                                    "block_index": bidx,
                                    "block_type": "text",
                                },
                            )
                            partial_emitted = True
                    bidx = block_index_map["text"]
                    if hooks_available:
                        await self.coordinator.hooks.emit(
                            "llm:stream_block_delta",
                            {
                                "request_id": request_id,
                                "block_index": bidx,
                                "block_type": "text",
                                "sequence": seq[bidx],
                                "text": delta.content,
                            },
                        )
                        seq[bidx] += 1
                        partial_emitted = True

                # ── Tool-call deltas ─────────────────────────────────────────
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        if idx not in tool_call_accum:
                            # First chunk for this tc index: capture id and name.
                            tool_call_accum[idx] = {
                                "id": tc_delta.id,
                                "name": tc_delta.function.name,
                                "arguments": "",
                            }
                            # Emit block_start for this tool_use block.
                            key = f"tool_use:{idx}"
                            bidx = next_block_index
                            block_index_map[key] = bidx
                            block_types[bidx] = "tool_use"
                            seq[bidx] = 0
                            next_block_index += 1
                            if hooks_available:
                                start_payload: dict[str, Any] = {
                                    "request_id": request_id,
                                    "block_index": bidx,
                                    "block_type": "tool_use",
                                }
                                fn_name = (
                                    tc_delta.function.name
                                    if tc_delta.function
                                    else None
                                )
                                if fn_name:
                                    start_payload["name"] = fn_name
                                await self.coordinator.hooks.emit(
                                    "llm:stream_block_start", start_payload
                                )
                                partial_emitted = True
                        # All chunks: append to arguments.
                        if tc_delta.function.arguments:
                            tool_call_accum[idx]["arguments"] += (
                                tc_delta.function.arguments
                            )

            # ── After loop: emit block_end for every started block ───────────
            if hooks_available:
                for bidx in sorted(block_types.keys()):
                    await self.coordinator.hooks.emit(
                        "llm:stream_block_end",
                        {
                            "request_id": request_id,
                            "block_index": bidx,
                            "block_type": block_types[bidx],
                        },
                    )

        except Exception as _stream_exc:
            if partial_emitted and hooks_available:
                await self.coordinator.hooks.emit(
                    "llm:stream_aborted",
                    {
                        "request_id": request_id,
                        "error": {
                            "type": type(_stream_exc).__name__,
                            "msg": (
                                "Image request stream failed (backend details omitted)"
                                if contains_images(request.messages)
                                else str(_stream_exc)
                            ),
                        },
                    },
                )
            raise

        # Build content blocks from accumulated buffers.
        content: list[Any] = []
        event_blocks: list[TextContent | ThinkingContent | ToolCallContent] = []

        if thinking_buffer:
            content.append(ThinkingBlock(thinking=thinking_buffer))
            event_blocks.append(ThinkingContent(text=thinking_buffer))

        if text_buffer:
            content.append(TextBlock(text=text_buffer))
            event_blocks.append(TextContent(text=text_buffer))

        # Build tool calls from accumulated data (ordered by index).
        tool_calls: list[ToolCall] | None = None
        if tool_call_accum:
            tool_calls = []
            for idx in sorted(tool_call_accum.keys()):
                tc_data = tool_call_accum[idx]
                arguments = json.loads(tc_data["arguments"])
                content.append(
                    ToolCallBlock(
                        id=tc_data["id"],
                        name=tc_data["name"],
                        input=arguments,
                    )
                )
                event_blocks.append(
                    ToolCallContent(
                        id=tc_data["id"],
                        name=tc_data["name"],
                        arguments=arguments,
                    )
                )
                tool_calls.append(
                    ToolCall(
                        id=tc_data["id"],
                        name=tc_data["name"],
                        arguments=arguments,
                    )
                )

        # Map usage if captured from the stream.
        usage_obj: Usage | None = None
        if usage is not None:
            s_prompt = getattr(usage, "prompt_tokens", 0)
            s_completion = getattr(usage, "completion_tokens", 0)
            s_cached = None
            if hasattr(usage, "prompt_tokens_details") and usage.prompt_tokens_details:
                s_cached = getattr(usage.prompt_tokens_details, "cached_tokens", None)
            usage_obj = Usage(
                input_tokens=s_prompt,
                output_tokens=s_completion,
                total_tokens=getattr(usage, "total_tokens", s_prompt + s_completion),
                cache_read_tokens=s_cached,
            )
            _s_cost = compute_cost(
                model,
                prompt_tokens=s_prompt,
                completion_tokens=s_completion,
                cached_tokens=s_cached or 0,
            )
            if _s_cost is not None:
                usage_obj = usage_obj.model_copy(update={"cost_usd": _s_cost})
                if self._add_cost is not None:
                    self._add_cost(_s_cost)

        chat_response = ChatCompletionsChatResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage_obj,
            finish_reason=finish_reason,
            content_blocks=event_blocks if event_blocks else None,
            text=text_buffer if text_buffer else None,
        )
        return chat_response, None

    def _model_info(
        self, model_id: str, metadata: Mapping[str, Any] | None = None
    ) -> ModelInfo:
        """Annotate an endpoint-supplied model ID using explicit endpoint metadata."""
        meta = metadata or {}
        return ModelInfo(
            id=model_id,
            display_name=model_id,
            context_window=meta.get("context_window", 0),
            max_output_tokens=meta.get("max_output_tokens", 0),
            capabilities=list(meta.get("capabilities", [])),
        )

    def get_model_list_info(self) -> dict[str, Any]:
        """Describe listing policy without contacting the endpoint."""
        return {
            "version": 1,
            "source": "provider-api",
            "filters_keyword": "filters",
            "filters_schema": selector_schema(),
            "default_filters": self._model_filters.as_dict(),
            "unfiltered": {},
            "override": "replace",
        }

    async def list_models(
        self, *, filters: Mapping[str, object] | None = None
    ) -> list[ModelInfo]:
        """Fetch the current bound endpoint catalog, with no fabricated fallback.

        None uses immutable configured defaults; a mapping replaces them and {}
        is unfiltered. Filters affect recommendations, never explicit inference.
        Empty success and typed failure remain distinct; all pages are consumed.
        """
        policy = self._model_filters if filters is None else ModelFilters.parse(filters)

        async def _fetch() -> list[tuple[ModelInfo, dict[str, Any]]]:
            try:
                page = await self.client.models.list()
                models: list[tuple[ModelInfo, dict[str, Any]]] = []
                guard = _ModelPaginationGuard()
                while True:
                    data = getattr(page, "data", None)
                    if not isinstance(data, list):
                        raise _MalformedModelCatalogError(
                            "Model discovery response requires a data list"
                        )
                    page_ids: list[str] = []
                    for model in data:
                        model_id = getattr(model, "id", None)
                        if not isinstance(model_id, str) or not model_id.strip():
                            raise _MalformedModelCatalogError(
                                "Model discovery requires non-empty string IDs"
                            )
                        page_ids.append(model_id.strip())
                        meta = _extract_model_metadata(model)
                        models.append((self._model_info(model_id, meta), meta))
                    if not guard.record_page_and_check_next(page, tuple(page_ids)):
                        return models
                    page = await page.get_next_page()
            except _MalformedModelCatalogError:
                raise KernelLLMError(
                    "Endpoint model listing failed",
                    provider=self.name,
                    retryable=False,
                ) from None
            except Exception as exc:
                translated = self._translate_error(exc)
                # SDK error bodies can contain credentials or endpoint details.
                raise type(translated)(
                    "Endpoint model listing failed",
                    provider=self.name,
                    retryable=translated.retryable,
                    status_code=getattr(translated, "status_code", None),
                ) from None

        async def _on_retry(attempt: int, delay: float, error: Any) -> None:
            await self._emit_event(
                "provider:retry",
                {
                    "provider": self.name,
                    "attempt": attempt,
                    "delay": delay,
                    "max_retries": self._max_retries,
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                },
            )

        rows = await retry_with_backoff(
            _fetch,
            config=RetryConfig(
                max_retries=self._max_retries,
                initial_delay=self._min_retry_delay,
                max_delay=self._max_retry_delay,
            ),
            on_retry=_on_retry,
        )
        models_by_id: dict[str, ModelInfo] = {}
        for info, meta in rows:
            models_by_id[info.id] = info
            if (
                meta["context_window"]
                or meta["max_output_tokens"]
                or meta["capabilities"]
            ):
                self._endpoint_model_metadata[info.id] = meta
            else:
                self._endpoint_model_metadata.pop(info.id, None)
        selected = set(policy.select(list(models_by_id)))
        return [models_by_id[model_id] for model_id in sorted(selected)]

    def _effective_model_limits(
        self, model: str
    ) -> tuple[int | None, int | None, int]:
        """Return (context_window, max_output_ceiling, default_output_tokens)."""
        discovered = self._endpoint_model_metadata.get(model, {})
        context_window = (
            self._context_window or discovered.get("context_window") or None
        )
        max_output_ceiling = (
            self._max_output_tokens or discovered.get("max_output_tokens") or None
        )
        if "max_tokens" in self.config:
            base_default = self._max_tokens
        elif context_window:
            base_default = min(
                max(self._max_tokens, 4096), max(1, context_window // 4)
            )
        else:
            base_default = self._max_tokens
        if max_output_ceiling:
            default_output = min(base_default, max_output_ceiling)
        else:
            default_output = base_default
        if (
            context_window
            and "max_tokens" not in self.config
            and default_output >= context_window
        ):
            default_output = max(1, context_window // 4)
        return context_window, max_output_ceiling, default_output

    def _advertised_model_limits(self, model: str) -> dict[str, Any]:
        """Return model-bound context_window and advertised max_output_tokens for ``model``."""
        discovered = self._endpoint_model_metadata.get(model, {})
        effective_context = (
            self._context_window or discovered.get("context_window") or None
        )
        effective_max_output = (
            self._max_output_tokens or discovered.get("max_output_tokens") or None
        )
        advertised_output: int | None = None
        if effective_context:
            if effective_max_output:
                advertised_output = effective_max_output
            elif "max_tokens" in self.config:
                advertised_output = self._max_tokens
            else:
                # Scale the advertised output allowance with the model's context
                # window (up to 32,768) so reasoning models on large-context
                # endpoints are not starved at 4,096 tokens during compaction
                # summarization when /v1/models omits max_output_tokens.
                advertised_output = min(32768, max(1, effective_context // 4))
        elif effective_max_output:
            advertised_output = effective_max_output
        return {
            "model": model,
            "context_window": effective_context,
            "max_output_tokens": advertised_output,
        }

    async def refresh_model_metadata(self, model: str | None = None) -> dict[str, Any]:
        """Warm endpoint /v1/models metadata once and return model-bound limits."""
        target = model or self._model
        await self._ensure_endpoint_metadata(target)
        return self._advertised_model_limits(target)

    async def _ensure_endpoint_metadata(self, model: str) -> None:
        """Lazily probe /v1/models once when context_window is not yet known."""
        if (
            self._context_window is not None
            or self._endpoint_model_metadata.get(model, {}).get("context_window")
            or self._endpoint_metadata_probed
            or not self._base_url
        ):
            return
        if self._endpoint_metadata_lock is None:
            self._endpoint_metadata_lock = asyncio.Lock()
        async with self._endpoint_metadata_lock:
            if (
                self._context_window is not None
                or self._endpoint_model_metadata.get(model, {}).get("context_window")
                or self._endpoint_metadata_probed
                or not self._base_url
            ):
                return
            probe_timeout = (
                min(self._timeout, 5.0) if self._timeout is not None else 5.0
            )
            try:
                async with asyncio.timeout(probe_timeout):
                    page = await self.client.models.list()
                    guard = _ModelPaginationGuard()
                    discovered: dict[str, dict[str, Any]] = {}
                    while True:
                        data = getattr(page, "data", None)
                        if not isinstance(data, list):
                            raise _MalformedModelCatalogError(
                                "Model discovery response requires a data list"
                            )
                        page_ids: list[str] = []
                        for item in data:
                            item_id = getattr(item, "id", None)
                            if not isinstance(item_id, str) or not item_id.strip():
                                continue
                            page_ids.append(item_id.strip())
                            meta = _extract_model_metadata(item)
                            if (
                                meta["context_window"]
                                or meta["max_output_tokens"]
                                or meta["capabilities"]
                            ):
                                discovered[item_id] = meta
                        if not guard.record_page_and_check_next(page, tuple(page_ids)):
                            break
                        page = await page.get_next_page()
                    self._endpoint_model_metadata.update(discovered)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._endpoint_metadata_probed = True
                logger.debug(
                    "[PROVIDER] %s: skipped lazy /v1/models metadata probe (%s)",
                    self.name,
                    type(exc).__name__,
                )
            else:
                self._endpoint_metadata_probed = True
        await self._probe_tokenize_mode()

    @staticmethod
    def _endpoint_origin(base_url: str) -> str:
        """Return server origin suitable for /tokenize & /apply-template endpoints."""
        stripped = base_url.rstrip("/")
        if stripped.endswith("/v1"):
            return stripped[:-3]
        return stripped

    async def _probe_tokenize_mode(self) -> str:
        """Lazily detect once whether the backend exposes llama.cpp or vLLM /tokenize."""
        if self._tokenize_mode is not None:
            return self._tokenize_mode
        if not self._base_url:
            self._tokenize_mode = "unsupported"
            return self._tokenize_mode
        if self._tokenize_lock is None:
            self._tokenize_lock = asyncio.Lock()
        async with self._tokenize_lock:
            if self._tokenize_mode is not None:
                return self._tokenize_mode
            origin = self._endpoint_origin(self._base_url)
            probe_timeout = (
                min(self._timeout, 3.0) if self._timeout is not None else 3.0
            )
            headers: dict[str, str] = {"Content-Type": "application/json"}
            if self._api_key and self._api_key != "not-needed":
                headers["Authorization"] = f"Bearer {self._api_key}"
            http_client = getattr(self.client, "_client", None)
            if http_client is None or not hasattr(http_client, "post"):
                self._tokenize_mode = "unsupported"
                return self._tokenize_mode
            try:
                async with asyncio.timeout(probe_timeout):
                    # 1) llama.cpp: POST /apply-template + POST /tokenize
                    tmpl_resp = await http_client.post(
                        f"{origin}/apply-template",
                        json={"messages": [{"role": "user", "content": "hi"}]},
                        headers=headers,
                    )
                    if tmpl_resp.status_code == 200:
                        tmpl_data = tmpl_resp.json()
                        if isinstance(tmpl_data, dict) and isinstance(
                            tmpl_data.get("prompt"), str
                        ):
                            tok_resp = await http_client.post(
                                f"{origin}/tokenize",
                                json={"content": "hi"},
                                headers=headers,
                            )
                            if tok_resp.status_code == 200:
                                tok_data = tok_resp.json()
                                if isinstance(tok_data, dict) and isinstance(
                                    tok_data.get("tokens"), list
                                ):
                                    self._tokenize_mode = "llamacpp"
                                    return self._tokenize_mode
                    # 2) vLLM / SGLang: POST /tokenize with chat messages
                    vllm_resp = await http_client.post(
                        f"{origin}/tokenize",
                        json={
                            "model": self._model,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                        headers=headers,
                    )
                    if vllm_resp.status_code == 200:
                        vllm_data = vllm_resp.json()
                        if isinstance(vllm_data, dict) and (
                            isinstance(vllm_data.get("count"), int)
                            or isinstance(vllm_data.get("tokens"), list)
                        ):
                            self._tokenize_mode = "vllm_chat"
                            return self._tokenize_mode
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug(
                    "[PROVIDER] %s: /tokenize probe unsupported (%s)",
                    self.name,
                    type(exc).__name__,
                )
            self._tokenize_mode = "unsupported"
            return self._tokenize_mode

    async def _count_tokens_via_endpoint(
        self,
        model: str,
        wire_messages: list[dict[str, Any]],
        wire_tools: list[dict[str, Any]] | None,
    ) -> int | None:
        """Count exact tokens for a text-only chat payload via /tokenize when supported."""
        mode = self._tokenize_mode
        if mode not in {"llamacpp", "vllm_chat"} or not self._base_url:
            return None
        origin = self._endpoint_origin(self._base_url)
        count_timeout = (
            min(self._timeout, 5.0) if self._timeout is not None else 5.0
        )
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key and self._api_key != "not-needed":
            headers["Authorization"] = f"Bearer {self._api_key}"
        http_client = getattr(self.client, "_client", None)
        if http_client is None or not hasattr(http_client, "post"):
            return None
        try:
            async with asyncio.timeout(count_timeout):
                if mode == "llamacpp":
                    if wire_tools and not self._apply_template_supports_tools:
                        # Server previously rejected tools on /apply-template; fall back
                        # immediately to the full serialized estimate (which includes tools)
                        # instead of repeating a failing POST or undercounting tools.
                        return None
                    tmpl_payload: dict[str, Any] = {"messages": wire_messages}
                    if wire_tools:
                        tmpl_payload["tools"] = wire_tools
                    tmpl_resp = await http_client.post(
                        f"{origin}/apply-template",
                        json=tmpl_payload,
                        headers=headers,
                    )
                    if tmpl_resp.status_code != 200:
                        if wire_tools and tmpl_resp.status_code in {400, 422}:
                            # llama.cpp without --jinja rejects tools on /apply-template;
                            # cache only explicit client rejection (never transient 5xx)
                            # and fall back to the full serialized estimate.
                            self._apply_template_supports_tools = False
                        return None
                    tmpl_data = tmpl_resp.json()
                    prompt = (
                        tmpl_data.get("prompt")
                        if isinstance(tmpl_data, dict)
                        else None
                    )
                    if not isinstance(prompt, str):
                        return None
                    tok_resp = await http_client.post(
                        f"{origin}/tokenize",
                        json={"content": prompt, "add_special": False},
                        headers=headers,
                    )
                    if tok_resp.status_code != 200:
                        return None
                    tok_data = tok_resp.json()
                    tokens = (
                        tok_data.get("tokens") if isinstance(tok_data, dict) else None
                    )
                    if isinstance(tokens, list) and (len(tokens) > 0 or not wire_messages):
                        return len(tokens)
                    return None
                # vllm_chat
                vllm_payload: dict[str, Any] = {
                    "model": model,
                    "messages": wire_messages,
                }
                if wire_tools:
                    vllm_payload["tools"] = wire_tools
                vllm_resp = await http_client.post(
                    f"{origin}/tokenize",
                    json=vllm_payload,
                    headers=headers,
                )
                if vllm_resp.status_code != 200:
                    return None
                vllm_data = vllm_resp.json()
                if not isinstance(vllm_data, dict):
                    return None
                if isinstance(vllm_data.get("count"), int) and not isinstance(
                    vllm_data.get("count"), bool
                ):
                    raw_count = vllm_data["count"]
                    if raw_count > 0 or (raw_count == 0 and not wire_messages):
                        return raw_count
                    return None
                if isinstance(vllm_data.get("tokens"), list):
                    tok_len = len(vllm_data["tokens"])
                    if tok_len > 0 or not wire_messages:
                        return tok_len
                    return None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(
                "[PROVIDER] %s: /tokenize count failed (%s), falling back to estimate",
                self.name,
                type(exc).__name__,
            )
        return None

    @staticmethod
    def _count_wire_images(wire_messages: list[dict[str, Any]]) -> int:
        count = 0
        for msg in wire_messages:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        count += 1
        return count

    @staticmethod
    def _strip_image_payloads_for_budget(
        wire_messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return a non-mutating copy of wire_messages with image data URIs omitted.

        Base64 image strings can be megabytes long and are tokenized as vision
        patches rather than UTF-8 text; excluding them keeps text+tool byte
        estimation honest without fabricating image token counts.
        """
        stripped: list[dict[str, Any]] = []
        for msg in wire_messages:
            content = msg.get("content")
            if isinstance(content, list):
                new_parts: list[Any] = []
                changed = False
                for part in content:
                    if (
                        isinstance(part, dict)
                        and part.get("type") == "image_url"
                        and "image_url" in part
                    ):
                        new_parts.append({"type": "image_url"})
                        changed = True
                    else:
                        new_parts.append(part)
                if changed:
                    msg = {**msg, "content": new_parts}
            stripped.append(msg)
        return stripped

    @staticmethod
    def _serialized_budget_bytes(
        wire_messages: list[dict[str, Any]],
        wire_tools: list[dict[str, Any]] | None,
    ) -> int:
        payload: dict[str, Any] = {
            "messages": ChatCompletionsProvider._strip_image_payloads_for_budget(
                wire_messages
            )
        }
        if wire_tools:
            payload["tools"] = wire_tools
        return len(
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            )
        )

    def _estimate_input_tokens(
        self,
        model: str,
        serialized_bytes: int,
        *,
        context_estimate: int,
    ) -> int:
        calibration = self._budget_calibration.get(model)
        if calibration is None:
            # Agentic requests carry dense JSON tool schemas, paths, and code
            # (~3.0-3.3 bytes/token), so bytes/4.0 can severely underestimate on
            # turn 1 before real prompt_tokens usage calibrates the ratio.
            return max(context_estimate, math.ceil(serialized_bytes / 3.0))
        ratio, previous_bytes, previous_input = calibration
        estimated = math.ceil(serialized_bytes * max(ratio, 0.25) * 1.10)
        if serialized_bytes > previous_bytes:
            delta_rate = max(ratio * 1.10, 0.55)
            estimated = max(
                estimated,
                previous_input
                + math.ceil((serialized_bytes - previous_bytes) * delta_rate),
            )
        return max(0, int(estimated))

    def _record_budget_calibration(
        self,
        model: str,
        wire_messages: list[dict[str, Any]],
        wire_tools: list[dict[str, Any]] | None,
        response: ChatCompletionsChatResponse,
        *,
        image_request: bool,
    ) -> None:
        if image_request or response.usage is None:
            return
        input_tokens = getattr(response.usage, "input_tokens", None)
        if type(input_tokens) is not int or input_tokens <= 0:
            return
        serialized_bytes = self._serialized_budget_bytes(wire_messages, wire_tools)
        if serialized_bytes <= 0:
            return
        ratio = max(0.1, min(2.0, input_tokens / serialized_bytes))
        self._budget_calibration[model] = (ratio, serialized_bytes, input_tokens)

    def _resolve_wire_output_cap(
        self,
        request: ChatRequest,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[str | None, Any]:
        """Resolve the single effective wire output-cap field and value."""
        extra = self._extra_request_params or {}
        if extra.get("max_completion_tokens") is not None:
            return "max_completion_tokens", extra["max_completion_tokens"]
        if extra.get("max_tokens") is not None:
            return "max_tokens", extra["max_tokens"]
        opts = options or {}
        for candidate in (
            opts.get("max_output_tokens"),
            opts.get("max_tokens"),
            getattr(request, "max_output_tokens", None),
            getattr(request, "max_tokens", None),
        ):
            if candidate is not None:
                return "max_tokens", candidate
        return None, None

    def _resolve_reasoning_effort(
        self,
        request: ChatRequest,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[str | None, bool]:
        """Resolve effective reasoning_effort and whether extra_request_params owns it."""
        extra = self._extra_request_params or {}
        if "reasoning_effort" in extra:
            val = extra.get("reasoning_effort")
            return (
                val.strip() if isinstance(val, str) and val.strip() else None,
                True,
            )
        opts = options or {}
        for candidate in (
            opts.get("reasoning_effort"),
            getattr(request, "reasoning_effort", None),
            self._reasoning_effort,
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip(), False
        return None, False

    def _resolve_output_reserve(
        self,
        request: ChatRequest,
        options: Mapping[str, Any],
        default_output: int,
    ) -> int:
        # Match actual dispatch precedence via the single shared wire-cap helper.
        _, wire_cap = self._resolve_wire_output_cap(request, options)
        candidate = wire_cap if wire_cap is not None else default_output
        if (
            isinstance(candidate, bool)
            or not isinstance(candidate, int)
            or candidate <= 0
        ):
            raise KernelContextLengthError(
                "Chat Completions request budget requires a positive integer max_tokens.",
                provider=self.name,
                retryable=False,
            )
        return candidate

    def _build_budget_decision(
        self,
        request: ChatRequest,
        *,
        model: str,
        context_estimate: int,
        options: Mapping[str, Any],
        counted_input_tokens: int | None = None,
        count_source: str | None = None,
    ) -> dict[str, Any] | None:
        context_window, max_output_ceiling, default_output = (
            self._effective_model_limits(model)
        )
        if context_window is None:
            return None
        output_reserve = self._resolve_output_reserve(request, options, default_output)
        if max_output_ceiling and output_reserve > max_output_ceiling:
            raise KernelContextLengthError(
                f"Chat Completions max_output_tokens={output_reserve} exceeds "
                f"the model output ceiling ({max_output_ceiling}, model={model}).",
                provider=self.name,
                model=model,
                retryable=False,
            )
        allowance = context_window - output_reserve
        if allowance <= 0:
            raise KernelContextLengthError(
                "Chat Completions request has no input allowance after its output "
                f"reserve (model={model}, context={context_window}, output={output_reserve}).",
                provider=self.name,
                model=model,
                retryable=False,
            )
        wire_messages = self._convert_messages_to_wire(list(request.messages))
        wire_tools = (
            self._convert_tools_to_wire(request.tools) if request.tools else None
        )
        image_count = self._count_wire_images(wire_messages)
        measurement: dict[str, Any] | None = None
        if (
            counted_input_tokens is not None
            and image_count == 0
            and isinstance(counted_input_tokens, int)
            and not isinstance(counted_input_tokens, bool)
            and counted_input_tokens >= 0
        ):
            safety_margin = max(64, math.ceil(counted_input_tokens * 0.03))
            estimated = counted_input_tokens + safety_margin
            measurement = {
                "kind": "provider_count",
                "source": count_source or "chat_completions.tokenize",
                "input_tokens": int(counted_input_tokens),
            }
        else:
            serialized_bytes = self._serialized_budget_bytes(wire_messages, wire_tools)
            estimated = self._estimate_input_tokens(
                model, serialized_bytes, context_estimate=context_estimate
            )
        if estimated <= allowance:
            target = context_estimate
        elif context_estimate <= 0:
            target = 0
        else:
            target = min(
                context_estimate - 1,
                max(1, math.floor(context_estimate * allowance / estimated) - 1),
            )
        decision: dict[str, Any] = {
            "estimated_input_tokens": max(0, int(estimated)),
            "input_limit_tokens": int(allowance),
            "max_output_tokens": int(output_reserve),
            "context_token_budget": max(0, int(target)),
            "context_window_tokens": int(context_window),
        }
        if measurement is not None:
            decision["measurement"] = measurement
        return decision

    def request_budget(
        self,
        request: ChatRequest,
        *,
        context_estimate: int,
        request_options: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | Awaitable[dict[str, Any] | None] | None:
        """Return a preflight input budget decision when the model window is known.

        Returns synchronously when limits are configured locally and no live
        tokenizer endpoint has been discovered; lazily probes ``/v1/models``
        and ``/tokenize`` once via an awaitable when metadata is unknown, and
        uses exact ``/tokenize`` counts (``provider_count``) on text-only
        requests once a llama.cpp or vLLM tokenizer is confirmed.
        """
        if isinstance(context_estimate, bool) or not isinstance(context_estimate, int):
            raise ValueError("context_estimate must be a nonnegative integer")
        if context_estimate < 0:
            raise ValueError("context_estimate must be a nonnegative integer")

        options: dict[str, Any] = dict(request_options or {})
        options.update(kwargs)
        model = str(request.model or options.get("model") or self._model)

        context_window, _, _ = self._effective_model_limits(model)
        needs_metadata_probe = (
            context_window is None
            and not self._endpoint_metadata_probed
            and bool(self._base_url)
        )
        # If list_models() already populated endpoint metadata before the first
        # request_budget() call, still run the one-time /tokenize capability probe.
        needs_tokenize_probe = (
            self._tokenize_mode is None
            and bool(self._endpoint_model_metadata)
            and bool(self._base_url)
        )
        can_tokenize = (
            self._tokenize_mode in {"llamacpp", "vllm_chat"}
            and bool(self._base_url)
        )
        if needs_metadata_probe or needs_tokenize_probe or can_tokenize:

            async def _probe_and_decide() -> dict[str, Any] | None:
                if needs_metadata_probe:
                    await self._ensure_endpoint_metadata(model)
                elif needs_tokenize_probe:
                    await self._probe_tokenize_mode()
                counted: int | None = None
                source: str | None = None
                if self._tokenize_mode in {"llamacpp", "vllm_chat"}:
                    wire_messages = self._convert_messages_to_wire(list(request.messages))
                    if self._count_wire_images(wire_messages) == 0:
                        wire_tools = (
                            self._convert_tools_to_wire(request.tools)
                            if request.tools
                            else None
                        )
                        counted = await self._count_tokens_via_endpoint(
                            model, wire_messages, wire_tools
                        )
                        if counted is not None:
                            source = f"chat_completions.{self._tokenize_mode}_tokenize"
                return self._build_budget_decision(
                    request,
                    model=model,
                    context_estimate=context_estimate,
                    options=options,
                    counted_input_tokens=counted,
                    count_source=source,
                )

            return _probe_and_decide()

        return self._build_budget_decision(
            request,
            model=model,
            context_estimate=context_estimate,
            options=options,
        )

    async def complete(
        self, request: ChatRequest, **kwargs: Any
    ) -> ChatCompletionsChatResponse:
        """Send a chat request and return a ChatCompletionsChatResponse.

        Lazily initialises the AsyncOpenAI client via the `client` property on
        the first call.  Wraps each individual attempt in ``asyncio.timeout`` and
        retries retryable errors with exponential backoff via ``retry_with_backoff``.

        Args:
            request: The unified ChatRequest to execute.

        Returns:
            A ChatCompletionsChatResponse with content, tool calls, and usage.

        Raises:
            KernelLLMError subclass on any provider failure.
        """
        messages = await self._repair_tool_sequence(request.messages)
        wire_messages = self._convert_messages_to_wire(messages)
        image_request = contains_images(request.messages)
        image_values = known_image_values(request.messages)
        wire_tools = (
            self._convert_tools_to_wire(request.tools) if request.tools else None
        )

        retry_config = RetryConfig(
            max_retries=self._max_retries,
            initial_delay=self._min_retry_delay,
            max_delay=self._max_retry_delay,
        )

        async def _on_retry(attempt: int, delay: float, error: Any) -> None:
            if self.coordinator is not None and hasattr(self.coordinator, "hooks"):
                await self.coordinator.hooks.emit(
                    "provider:retry",
                    {
                        "provider": self.name,
                        "attempt": attempt,
                        "delay": delay,
                        "max_retries": self._max_retries,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                    },
                )

        async def _single_attempt() -> ChatCompletionsChatResponse:
            start_time = time.monotonic()

            # Per-request stream override: metadata={"stream": False} forces the
            # non-streaming path for this call only.  Uses an identity check (`is
            # False`) so falsy-but-not-False values (e.g. 0) do NOT suppress
            # streaming.  Must NOT mutate self._use_streaming.
            _meta = getattr(request, "metadata", None)
            _use_streaming = self._use_streaming
            if isinstance(_meta, dict) and _meta.get("stream") is False:
                _use_streaming = False

            # Task 8: Build llm:request event payload, include raw params when raw=True
            _effective_model = str(
                (self._extra_request_params or {}).get("model")
                or request.model
                or self._model
            )
            request_payload: dict[str, Any] = {
                "provider": self.name,
                "model": _effective_model,
            }
            if self._raw:
                raw_params: dict[str, Any] = {
                    "model": _effective_model,
                    "messages": wire_messages,
                    "stream": _use_streaming,
                }
                if wire_tools:
                    raw_params["tools"] = wire_tools
                _cap_field, _cap_value = self._resolve_wire_output_cap(request, kwargs)
                if _cap_field is not None:
                    raw_params[_cap_field] = _cap_value
                _effort, _effort_from_extra = self._resolve_reasoning_effort(
                    request, kwargs
                )
                if _effort is not None and (
                    _effort_from_extra
                    or (
                        (_effective_model, "*") not in self._unsupported_reasoning_effort
                        and (_effective_model, _effort)
                        not in self._unsupported_reasoning_effort
                    )
                ):
                    raw_params["reasoning_effort"] = _effort
                request_payload["raw"] = redact_secrets(raw_params)

            await self._emit_event(
                "llm:request", request_payload, image_values=image_values
            )

            try:
                async with asyncio.timeout(self._timeout):
                    if _use_streaming:
                        (
                            chat_response,
                            raw_api_response,
                        ) = await self._complete_streaming(
                            wire_messages, wire_tools, request, request_options=kwargs
                        )
                    else:
                        (
                            chat_response,
                            raw_api_response,
                        ) = await self._complete_non_streaming(
                            wire_messages, wire_tools, request, request_options=kwargs
                        )
            except Exception as exc:
                duration_ms = (time.monotonic() - start_time) * 1000
                kernel_error = self._translate_error(exc, image_request=image_request)
                await self._emit_event(
                    "llm:response",
                    {
                        "provider": self.name,
                        "status": "error",
                        "duration_ms": duration_ms,
                        "error_type": type(exc).__name__,
                    },
                )
                if image_request:
                    raise kernel_error from None
                raise kernel_error from exc

            duration_ms = (time.monotonic() - start_time) * 1000
            self._record_budget_calibration(
                request.model or self._model,
                wire_messages,
                wire_tools,
                chat_response,
                image_request=image_request,
            )
            usage_dict: dict[str, Any] = {}
            if chat_response.usage:
                usage_dict = {
                    "input_tokens": chat_response.usage.input_tokens,
                    "output_tokens": chat_response.usage.output_tokens,
                    "total_tokens": chat_response.usage.total_tokens,
                }
                if chat_response.usage.cache_read_tokens is not None:
                    usage_dict["cache_read_tokens"] = (
                        chat_response.usage.cache_read_tokens
                    )
                if chat_response.usage.cache_write_tokens is not None:
                    usage_dict["cache_write_tokens"] = (
                        chat_response.usage.cache_write_tokens
                    )
                _cost_usd = getattr(chat_response.usage, "cost_usd", None)
                usage_dict["cost_usd"] = (
                    str(_cost_usd) if _cost_usd is not None else None
                )

            # Task 8: Build llm:response event payload, include raw response when raw=True
            response_payload: dict[str, Any] = {
                "provider": self.name,
                "usage": usage_dict,
                "duration_ms": duration_ms,
                "stop_reason": chat_response.finish_reason,
            }
            if self._raw and raw_api_response is not None:
                try:
                    response_payload["raw"] = redact_secrets(
                        raw_api_response.model_dump()
                    )
                except Exception:
                    pass  # Don't crash on model_dump failure

            await self._emit_event(
                "llm:response", response_payload, image_values=image_values
            )
            return chat_response

        return await retry_with_backoff(
            _single_attempt, config=retry_config, on_retry=_on_retry
        )

    def parse_tool_calls(self, response: ChatResponse) -> list[ToolCall]:
        """Extract tool calls from a ChatResponse.

        Args:
            response: The ChatResponse returned by complete().

        Returns:
            The list of ToolCall objects, or an empty list if none present.
        """
        return response.tool_calls or []

    def get_info(self) -> ProviderInfo:
        """Return metadata describing this provider's capabilities and configuration.

        Returns:
            A ProviderInfo instance with the provider's id, display name,
            credential environment variables, capabilities, defaults, and
            all config field declarations.
        """
        discovered = self._endpoint_model_metadata.get(self._model, {})
        capabilities = ["tools", "streaming", "json_mode"]
        for cap in discovered.get("capabilities", []):
            if cap not in capabilities:
                capabilities.append(cap)
        defaults: dict[str, Any] = {
            "model": self._model,
            "max_tokens": 4096,
            "temperature": 0.7,
            "timeout": None,
        }
        if self._reasoning_effort is not None:
            defaults["reasoning_effort"] = self._reasoning_effort
        limits = self._advertised_model_limits(self._model)
        if limits["context_window"] is not None:
            defaults["context_window"] = limits["context_window"]
        if limits["max_output_tokens"] is not None:
            defaults["max_output_tokens"] = limits["max_output_tokens"]
        return ProviderInfo(
            id=self.name,
            display_name=f"OpenAI-Compatible ({self.name})"
            if self.name != "chat-completions"
            else "OpenAI-Compatible",
            credential_env_vars=["CHAT_COMPLETIONS_API_KEY"],
            capabilities=capabilities,
            defaults=defaults,
            # Wizard exposes only the fields a real user has to think about
            # the first time they add this provider: api_key, base_url.
            #
            # `priority` is deliberately NOT declared here. The app-cli write
            # path (amplifier_app_cli/commands/provider.py) unconditionally
            # computes and overwrites `config["priority"]` on every
            # add/update, so any value entered via this field would be
            # discarded 100% of the time — the user's answer is silently
            # thrown away. No other provider module declares `priority` as a
            # wizard field. The `priority` *config key* itself is still read
            # normally (see `self._priority` above); it's just not solicited
            # from the user through the wizard.
            #
            # `model` is deliberately NOT declared here. app-cli's wizard has a
            # dedicated "Default Model" phase (provider_config_utils.configure_provider
            # phase 2) that calls our list_models() and presents an interactive
            # picker of whatever the server's /v1/models returns, falling back
            # to a free-text prompt when the server is unreachable. Declaring
            # `model` here would produce a duplicate text prompt *before* the
            # picker. Matches the pattern in amplifier-module-provider-anthropic.
            #
            # All other fields (max_tokens, temperature, timeout, max_retries,
            # min_retry_delay, max_retry_delay, use_streaming,
            # parallel_tool_calls, filtered, raw, top_p, stop, seed,
            # close_timeout) keep their in-code defaults and remain
            # overridable via settings.yaml for power users.
            config_fields=[
                ConfigField(
                    id="api_key",
                    display_name="API Key",
                    field_type="secret",
                    prompt="Enter your API key (leave blank for local/keyless servers)",
                    env_var="CHAT_COMPLETIONS_API_KEY",
                    required=False,
                ),
                ConfigField(
                    id="base_url",
                    display_name="Base URL",
                    field_type="text",
                    # No `default`: the constructor deliberately resolves a
                    # missing base_url to "" (see __init__ above) so that the
                    # mount() silent-skip guard and the client property's
                    # ValueError can signal real misconfiguration. A field
                    # default here would silently write
                    # "http://localhost:8080/v1" into every config that left
                    # this blank, masking that exact missing-config case
                    # behind a broken connection to a probably-non-existent
                    # local server. app-cli's wizard (app-cli#284) omits the
                    # key entirely on an empty answer for None-default text
                    # fields, so leaving this unset is safe end-to-end.
                    prompt="Enter the API base URL (e.g. http://localhost:8080/v1)",
                    env_var="CHAT_COMPLETIONS_BASE_URL",
                    required=False,
                ),
            ],
        )

    async def close(self) -> None:
        """Release any resources held by this provider, within a time bound.

        ``asyncio.shield`` keeps the client cleanup running to completion
        even if the *enclosing* task is cancelled (the original reason it
        was here).  ``asyncio.wait_for`` puts a ceiling on how long we are
        willing to wait for it: an httpx transport with a wedged connection
        can leave ``AsyncOpenAI.close()`` pending forever, and an unbounded
        await here hangs session cleanup for the whole process.  On timeout
        we log a WARNING naming this provider instance and the abandoned
        client, then return.  close() never raises.

        ``self._client`` is cleared on every path so the ``client``
        property's lazy-init contract still holds: that property only
        constructs a client when ``self._client is None``, so leaving a
        closed -- or abandoned, still-hanging -- client in place would make
        every subsequent call reuse it.  Clearing it lets the next use
        lazily rebuild a fresh client, and makes close() idempotent.
        """
        client = self._client
        if client is None:
            return
        self._client = None
        try:
            await asyncio.wait_for(
                asyncio.shield(client.close()), timeout=self._close_timeout
            )
        except TimeoutError:
            logger.warning(
                "[PROVIDER] %s: HTTP client close did not complete within "
                "%.1fs; abandoning client %r. Its transport may leak until "
                "the process exits. Raise 'close_timeout' in this provider's "
                "config if a slow close is expected.",
                self.name,
                self._close_timeout,
                client,
            )
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.debug(
                "[PROVIDER] %s: suppressed error while closing HTTP client",
                self.name,
                exc_info=True,
            )


async def mount(coordinator: Any, config: dict[str, Any] | None = None) -> Any:
    """Mount the chat-completions provider into the coordinator.

    Returns None (silent non-mount) when base_url is not configured in
    either config or the CHAT_COMPLETIONS_BASE_URL environment variable.

    Args:
        coordinator: Amplifier coordinator instance (first arg per amplifier-core convention).
        config: Provider configuration dict, or None for defaults.

    Returns:
        An async cleanup function that closes the provider, or None if skipped.
    """
    config = config or {}

    _provider_name = str(config.get("name", "chat-completions"))

    _totals: dict = {"cost_usd": None, "has_data": False}

    def _add_cost(cost) -> None:
        if cost is not None:
            _totals["cost_usd"] = (_totals["cost_usd"] or Decimal("0")) + cost
            _totals["has_data"] = True

    # Resolve base_url: config takes precedence, then env var
    base_url = config.get("base_url") or os.environ.get("CHAT_COMPLETIONS_BASE_URL", "")
    if not base_url:
        logger.info("chat-completions provider: no base_url configured, skipping mount")
        return None

    provider = ChatCompletionsProvider(
        config=config, coordinator=coordinator, add_cost=_add_cost
    )
    if provider.name != "chat-completions":
        logger.warning(
            "chat-completions provider mounted with custom name %r; this overrides the "
            "coordinator's default-name remap and any configured 'instance_id' will not "
            "take effect for this provider. See mod docs for details.",
            provider.name,
        )
    await coordinator.mount("providers", provider, name=provider.name)
    coordinator.register_contributor(
        "session.cost",
        f"provider-{_provider_name}",
        lambda: (
            {
                "cost_usd": str(_totals["cost_usd"])
                if _totals["cost_usd"] is not None
                else None
            }
            if _totals["has_data"]
            else None
        ),
    )
    logger.info(
        "chat-completions provider mounted (name=%s, base_url=%s)",
        provider.name,
        base_url,
    )

    async def cleanup() -> None:
        await provider.close()

    return cleanup
