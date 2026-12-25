"""Dependency-light multi-provider LLM REST client (Local LLM / Gemini / OpenAI / OpenRouter / Anthropic)."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Optional

import requests

from src.config import Config

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_LLM_MODEL = "qwen4:35b-a3b"
DEFAULT_LOCAL_REASONING_EFFORT = "none"
DEFAULT_LOCAL_CONNECT_TIMEOUT = 4.0
DEFAULT_LOCAL_READ_TIMEOUT = 300.0

DEFAULT_CLOUD_CONNECT_TIMEOUT = 8.0
DEFAULT_CLOUD_READ_TIMEOUT = 25.0
DEFAULT_OPENROUTER_ATTEMPT_WALL_TIMEOUT = 35.0
DEFAULT_CALL_BUDGET_SECONDS = 90.0
DEFAULT_TOTAL_BUDGET_SECONDS = 240.0
MIN_ATTEMPT_TIMEOUT_SECONDS = 1.0

DEFAULT_OPENROUTER_FREE_MODELS: tuple[str, ...] = (
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3.5-lightning:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "z-ai/glm-5.3:free",
    "recursive/flint-v1.1:free",
    "openrouter/free",
)


def _resolve_local_chat_url(raw_base_url: str) -> str:
    base = raw_base_url.strip().rstrip("/")
    if not base:
        return ""
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _parse_timeout_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val > 0 else default
    except ValueError:
        logger.warning("Invalid %s=%r; using default %.1fs.", name, raw, default)
        return default


def _build_local_headers() -> dict[str, str]:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    api_key = os.getenv("LOCAL_LLM_API_KEY", "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    cf_id = os.getenv("CF_ACCESS_CLIENT_ID", "").strip()
    cf_secret = os.getenv("CF_ACCESS_CLIENT_SECRET", "").strip()
    if cf_id:
        headers["CF-Access-Client-Id"] = cf_id
    if cf_secret:
        headers["CF-Access-Client-Secret"] = cf_secret
    return headers


def _extract_choice_text(data: dict) -> tuple[str, str, bool]:
    """Return (content, finish_reason, has_reasoning) from an OpenAI-compatible response."""
    choices = data.get("choices") or []
    if not choices:
        return "", "", False
    choice = choices[0] or {}
    message = choice.get("message") or {}
    text = (message.get("content") or "").strip()
    finish_reason = str(choice.get("finish_reason") or "")
    has_reasoning = bool(message.get("reasoning") or message.get("reasoning_content"))
    return text, finish_reason, has_reasoning


def _build_openrouter_body(
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    *,
    stream: bool = True,
) -> dict[str, object]:
    """Build OpenRouter chat payload with per-model reasoning controls to avoid empty length-capped replies."""
    lower = (model_id or "").lower()
    reasoning: dict[str, object] | None = None
    if "nemotron" in lower:
        # Nemotron 3.5 supports disabling reasoning; avoids burning token budget & cuts latency to ~2-5s.
        reasoning = {"effort": "none"}
        effective_max_tokens = max(max_tokens, 2000)
    elif any(k in lower for k in ("flint", "glm-5", "glm-latest", "deepseek-r1", "qwq")):
        # Mandatory-reasoning endpoints reject effort="none" with HTTP 400; use low effort + generous cap.
        reasoning = {"effort": "low"}
        effective_max_tokens = max(max_tokens, 3500)
    elif lower.endswith(":free") or lower == "openrouter/free":
        effective_max_tokens = max(max_tokens, 2500)
    else:
        effective_max_tokens = max_tokens

    body: dict[str, object] = {
        "model": model_id,
        "temperature": temperature,
        "max_tokens": effective_max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if reasoning is not None:
        body["reasoning"] = reasoning
    if stream:
        body["stream"] = True
    return body


def _read_chat_response(
    resp: object,
    *,
    attempt_deadline: float | None,
    fallback_model: str,
) -> tuple[str, str, bool, str, bool]:
    """Read either an SSE streaming response (with hard wall-clock enforcement) or a JSON response.

    Returns (text, finish_reason, has_reasoning, actual_model, timed_out).
    """
    headers = getattr(resp, "headers", None) or {}
    content_type = ""
    if hasattr(headers, "get"):
        content_type = str(headers.get("content-type") or headers.get("Content-Type") or "").lower()

    if "text/event-stream" in content_type and hasattr(resp, "iter_lines"):
        content_parts: list[str] = []
        finish_reason = ""
        has_reasoning = False
        actual_model = fallback_model
        timed_out = False
        for raw_line in resp.iter_lines(decode_unicode=False):
            if attempt_deadline is not None and time.monotonic() >= attempt_deadline:
                timed_out = True
                break
            if not raw_line:
                continue
            line = (
                raw_line.decode("utf-8", errors="replace").strip()
                if isinstance(raw_line, (bytes, bytearray))
                else str(raw_line).strip()
            )
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if chunk.get("model"):
                actual_model = str(chunk["model"])
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0] or {}
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content_parts.append(str(delta["content"]))
            if delta.get("reasoning") or delta.get("reasoning_content"):
                has_reasoning = True
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
        text = "" if timed_out else "".join(content_parts).strip()
        return text, finish_reason, has_reasoning, actual_model, timed_out

    data = resp.json()
    text, finish_reason, has_reasoning = _extract_choice_text(data)
    actual_model = str(data.get("model") or fallback_model)
    return text, finish_reason, has_reasoning, actual_model, False


class _NonRetryableCloudError(RuntimeError):
    """Raised when a cloud provider error should trip the per-run circuit breaker."""


def format_generation_footer(
    llm: "LLMClient | None",
    *,
    used_llm: bool,
    fallback_label: str = "基礎模板（LLM 暫不可用）",
) -> str:
    """Build a concise Discord Embed footer showing which model generated the card or fallback template."""
    label = llm.last_model_label if (llm is not None and used_llm) else None
    if label:
        return f"🤖 生成模型：{label}"
    return f"⚙️ 生成來源：{fallback_label}"


class LLMClient:
    """Unified REST client for Local LLM (Cloudflare Tunnel), Gemini, OpenAI (or compatible), and Anthropic."""

    def __init__(
        self,
        config: Config,
        timeout: int | float | None = None,
        *,
        call_budget_seconds: float | None = None,
        total_budget_seconds: float | None = None,
    ) -> None:
        self.config = config
        self.timeout = (
            float(timeout)
            if timeout is not None
            else _parse_timeout_env("LLM_TIMEOUT_SECONDS", DEFAULT_CLOUD_READ_TIMEOUT)
        )
        self.call_budget_seconds = (
            float(call_budget_seconds)
            if call_budget_seconds is not None
            else _parse_timeout_env("LLM_CALL_BUDGET_SECONDS", DEFAULT_CALL_BUDGET_SECONDS)
        )
        self.total_budget_seconds = (
            float(total_budget_seconds)
            if total_budget_seconds is not None
            else _parse_timeout_env("LLM_TOTAL_BUDGET_SECONDS", DEFAULT_TOTAL_BUDGET_SECONDS)
        )
        self.provider, self.model = self._resolve_provider()

        # Thread-safe per-run circuit breakers, wall-clock budget, and per-thread last model label
        self._state_lock = threading.Lock()
        self._local_disabled = False
        self._primary_cloud_disabled = False
        self._openrouter_skip_models: set[str] = set()
        self._run_deadline: float | None = None
        self._thread_local = threading.local()

    @property
    def last_model_label(self) -> Optional[str]:
        """Provider/model label from the most recent generate() call on this thread, or None if fallback."""
        return getattr(self._thread_local, "last_model_label", None)

    def _set_last_source(self, label: Optional[str]) -> None:
        self._thread_local.last_model_label = label

    def _resolve_provider(self) -> tuple[Optional[str], Optional[str]]:
        explicit = self.config.llm_provider
        model_override = self.config.llm_model

        if explicit == "openrouter" and self.config.openrouter_api_key:
            return "openrouter", model_override or self.config.openrouter_model
        if explicit == "gemini" and self.config.gemini_api_key:
            return "gemini", model_override or "gemini-2.5-flash"
        if explicit == "openai" and self.config.openai_api_key:
            return "openai", model_override or "gpt-4o-mini"
        if explicit == "anthropic" and self.config.anthropic_api_key:
            return "anthropic", model_override or "claude-3-5-haiku-latest"

        if self.config.gemini_api_key:
            return "gemini", model_override or "gemini-2.5-flash"
        if self.config.openai_api_key:
            return "openai", model_override or "gpt-4o-mini"
        if self.config.openrouter_api_key:
            return "openrouter", model_override or self.config.openrouter_model
        if self.config.anthropic_api_key:
            return "anthropic", model_override or "claude-3-5-haiku-latest"

        return None, None

    @property
    def is_available(self) -> bool:
        return bool(os.getenv("LOCAL_LLM_BASE_URL", "").strip() or self.provider is not None)

    def _start_call_deadline(self) -> Optional[float]:
        """Compute the wall-clock deadline for a generate() call under the per-run total budget."""
        now = time.monotonic()
        with self._state_lock:
            if self._run_deadline is None:
                self._run_deadline = now + self.total_budget_seconds
            remaining_total = self._run_deadline - now
        if remaining_total < MIN_ATTEMPT_TIMEOUT_SECONDS:
            return None
        return now + min(self.call_budget_seconds, remaining_total)

    def _effective_timeout(
        self,
        deadline: float | None,
        max_read_timeout: float | None = None,
    ) -> Optional[tuple[float, float]]:
        read_cap = float(max_read_timeout if max_read_timeout is not None else self.timeout)
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining < MIN_ATTEMPT_TIMEOUT_SECONDS:
                return None
            read_timeout = min(read_cap, remaining)
        else:
            read_timeout = read_cap
        connect_timeout = min(DEFAULT_CLOUD_CONNECT_TIMEOUT, read_timeout)
        return (connect_timeout, read_timeout)

    def _is_local_disabled(self) -> bool:
        with self._state_lock:
            return self._local_disabled

    def _trip_local_breaker(self, reason: str) -> None:
        with self._state_lock:
            already = self._local_disabled
            self._local_disabled = True
        if not already:
            logger.warning(
                "Local LLM circuit breaker tripped for this run (%s); skipping subsequent local attempts.",
                reason,
            )

    def _is_primary_cloud_disabled(self) -> bool:
        with self._state_lock:
            return self._primary_cloud_disabled

    def _trip_primary_cloud_breaker(self, reason: str) -> None:
        with self._state_lock:
            already = self._primary_cloud_disabled
            self._primary_cloud_disabled = True
        if not already:
            logger.warning(
                "Primary cloud LLM (%s/%s) circuit breaker tripped for this run (%s); "
                "skipping subsequent attempts to this provider.",
                self.provider,
                self.model,
                reason,
            )

    def _is_openrouter_model_skipped(self, model_id: str) -> bool:
        with self._state_lock:
            return model_id in self._openrouter_skip_models

    def _skip_openrouter_model(self, model_id: str, reason: str) -> None:
        with self._state_lock:
            already = model_id in self._openrouter_skip_models
            self._openrouter_skip_models.add(model_id)
        if not already:
            logger.warning(
                "OpenRouter model %s skipped for remainder of this run (%s).",
                model_id,
                reason,
            )

    def _call_local_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Optional[str]:
        raw_base = os.getenv("LOCAL_LLM_BASE_URL", "").strip()
        if not raw_base:
            return None
        if self._is_local_disabled():
            logger.debug("Skipping Local LLM because per-run circuit breaker is open.")
            return None

        url = _resolve_local_chat_url(raw_base)
        model_id = os.getenv("LOCAL_LLM_MODEL", "").strip() or DEFAULT_LOCAL_LLM_MODEL
        connect_timeout = _parse_timeout_env("LOCAL_LLM_CONNECT_TIMEOUT", DEFAULT_LOCAL_CONNECT_TIMEOUT)
        read_timeout = _parse_timeout_env("LOCAL_LLM_TIMEOUT", DEFAULT_LOCAL_READ_TIMEOUT)
        headers = _build_local_headers()
        body: dict[str, object] = {
            "model": model_id,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        reasoning_effort = os.getenv("LOCAL_LLM_REASONING_EFFORT", DEFAULT_LOCAL_REASONING_EFFORT).strip()
        if reasoning_effort and reasoning_effort.lower() != "omit":
            body["reasoning_effort"] = reasoning_effort
        for attempt in range(1, 3):
            try:
                resp = requests.post(
                    url,
                    headers=headers,
                    json=body,
                    timeout=(connect_timeout, read_timeout),
                )
                if resp.status_code >= 400:
                    detail = (getattr(resp, "text", "") or "").strip().replace("\n", " ")[:300]
                    is_cold_load_crash = (
                        resp.status_code == 500
                        and (
                            "shared object initialization failed" in detail
                            or "0xc0000409" in detail
                            or "llama-server process has terminated" in detail
                        )
                    )
                    if is_cold_load_crash and attempt == 1:
                        logger.warning(
                            "Local LLM (%s) hit transient HTTP 500 cold-load crash (%s); retrying once...",
                            model_id,
                            detail[:140],
                        )
                        time.sleep(3.0)
                        continue
                    logger.warning(
                        "Local LLM (%s) returned HTTP %d: %s; falling back to cloud LLM.",
                        model_id,
                        resp.status_code,
                        detail or getattr(resp, "reason", ""),
                    )
                    self._trip_local_breaker(f"HTTP {resp.status_code}")
                    return None
                data = resp.json()
                text, finish_reason, has_reasoning = _extract_choice_text(data)
                if text:
                    actual = data.get("model") or model_id
                    self._set_last_source(f"Local LLM ({actual})")
                    logger.info("Generated copy via Local LLM (%s, %d chars).", actual, len(text))
                    return text
                logger.warning(
                    "Local LLM (%s) returned empty content (finish_reason=%r, has_reasoning=%s); "
                    "falling back to cloud LLM.",
                    model_id,
                    finish_reason,
                    has_reasoning,
                )
                return None
            except Exception as exc:
                logger.warning("Local LLM (%s) unavailable, falling back to cloud LLM: %s", model_id, exc)
                self._trip_local_breaker(type(exc).__name__)
                return None
        return None

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.25,
        max_tokens: int = 1600,
    ) -> Optional[str]:
        """Generate text from Local LLM first, then configured cloud LLM, returning None on error."""
        self._set_last_source(None)
        if not self.is_available:
            logger.info("No LOCAL_LLM_BASE_URL or LLM API key configured; using deterministic fallback copy.")
            return None

        deadline = self._start_call_deadline()
        if deadline is None:
            logger.warning(
                "Total LLM wall-clock budget (%.1fs) exhausted for this run; using deterministic fallback copy.",
                self.total_budget_seconds,
            )
            return None

        # 0. Priority: Local LLM via Tailscale/Tunnel (fast-fail + per-run circuit breaker when PC is off)
        local_text = self._call_local_llm(system_prompt, user_prompt, temperature, max_tokens)
        if local_text:
            return local_text

        if self.provider is None:
            logger.info("No cloud LLM API key configured; using deterministic fallback copy.")
            return None

        if time.monotonic() >= deadline - MIN_ATTEMPT_TIMEOUT_SECONDS:
            logger.warning("LLM call budget exhausted before cloud fallback; using deterministic fallback copy.")
            return None

        if not self._is_primary_cloud_disabled():
            try:
                if self.provider == "gemini":
                    res = self._call_gemini(system_prompt, user_prompt, temperature, max_tokens, deadline=deadline)
                elif self.provider == "openai":
                    res = self._call_openai(system_prompt, user_prompt, temperature, max_tokens, deadline=deadline)
                elif self.provider == "openrouter":
                    res = self._call_openrouter(
                        system_prompt,
                        user_prompt,
                        temperature,
                        max_tokens,
                        deadline=deadline,
                    )
                elif self.provider == "anthropic":
                    res = self._call_anthropic(system_prompt, user_prompt, temperature, max_tokens, deadline=deadline)
                else:
                    res = None
                if res:
                    return res
            except _NonRetryableCloudError as exc:
                logger.warning("LLM request (%s/%s) failed: %s", self.provider, self.model, exc)
                self._trip_primary_cloud_breaker(str(exc)[:120])
            except requests.exceptions.RequestException as exc:
                logger.warning("LLM request (%s/%s) failed: %s", self.provider, self.model, exc)
                if self.provider != "openrouter":
                    self._trip_primary_cloud_breaker(type(exc).__name__)
            except Exception as exc:
                logger.warning("LLM request (%s/%s) failed: %s", self.provider, self.model, exc)
        else:
            logger.debug(
                "Skipping primary cloud LLM (%s/%s) because per-run circuit breaker is open.",
                self.provider,
                self.model,
            )

        # Automatic fallback to OpenRouter if primary provider failed/rate-limited/tripped
        if self.provider != "openrouter" and self.config.openrouter_api_key:
            if time.monotonic() >= deadline - MIN_ATTEMPT_TIMEOUT_SECONDS:
                logger.warning(
                    "LLM call budget (%.1fs) exhausted before OpenRouter fallback; using deterministic fallback copy.",
                    self.call_budget_seconds,
                )
                return None
            try:
                logger.info("Falling back to OpenRouter (%s)...", self.config.openrouter_model)
                return self._call_openrouter(
                    system_prompt,
                    user_prompt,
                    temperature,
                    max_tokens,
                    override_model=self.config.openrouter_model,
                    deadline=deadline,
                )
            except Exception as exc:
                logger.warning("OpenRouter fallback also failed: %s", exc)
        return None

    def _call_openrouter(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        *,
        override_model: str | None = None,
        deadline: float | None = None,
    ) -> Optional[str]:
        """Call OpenRouter with automatic fallback to openrouter_fallback_model and :free tier."""
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/JamesssssW/us-market-brief-bot",
            "X-Title": "US Market Brief Bot",
        }
        free_raw = os.getenv("OPENROUTER_FREE_MODELS", "").strip()
        free_models = (
            [m.strip() for m in free_raw.split(",") if m.strip()]
            if free_raw
            else list(DEFAULT_OPENROUTER_FREE_MODELS)
        )
        models_to_try: list[str] = []
        for candidate in (
            override_model or self.model or self.config.openrouter_model,
            self.config.openrouter_fallback_model,
            *free_models,
        ):
            if candidate and candidate not in models_to_try:
                models_to_try.append(candidate)

        attempt_wall_cap = _parse_timeout_env(
            "OPENROUTER_ATTEMPT_TIMEOUT_SECONDS",
            DEFAULT_OPENROUTER_ATTEMPT_WALL_TIMEOUT,
        )
        last_err: Exception | None = None
        for model_id in models_to_try:
            if self._is_openrouter_model_skipped(model_id):
                continue
            timeout = self._effective_timeout(deadline)
            if timeout is None:
                logger.warning("LLM call budget exhausted during OpenRouter fallback (before %s).", model_id)
                break
            t0 = time.monotonic()
            attempt_deadline = t0 + attempt_wall_cap
            if deadline is not None:
                attempt_deadline = min(attempt_deadline, deadline)
            resp = None
            try:
                body = _build_openrouter_body(
                    model_id,
                    system_prompt,
                    user_prompt,
                    temperature,
                    max_tokens,
                    stream=True,
                )
                resp = requests.post(url, headers=headers, json=body, timeout=timeout, stream=True)
                status = getattr(resp, "status_code", 200)
                if status >= 400:
                    body_text = (getattr(resp, "text", "") or "")
                    if status in (401, 402, 403, 404):
                        self._skip_openrouter_model(model_id, f"HTTP {status}")
                    elif status == 429 and "free-models-per-day" in body_text:
                        self._skip_openrouter_model(model_id, "daily free quota exhausted")
                    resp.raise_for_status()
                text, finish_reason, has_reasoning, actual_model, timed_out = _read_chat_response(
                    resp,
                    attempt_deadline=attempt_deadline,
                    fallback_model=model_id,
                )
                elapsed = time.monotonic() - t0
                if text:
                    used_model = actual_model or model_id
                    self._set_last_source(f"OpenRouter ({used_model})")
                    logger.info(
                        "Generated copy via OpenRouter (%s, %d chars, %.1fs).",
                        used_model,
                        len(text),
                        elapsed,
                    )
                    return text
                if timed_out:
                    logger.warning(
                        "OpenRouter model %s aborted after %.1fs wall-clock limit while streaming "
                        "(has_reasoning=%s).",
                        model_id,
                        elapsed,
                        has_reasoning,
                    )
                else:
                    logger.warning(
                        "OpenRouter model %s returned empty content in %.1fs "
                        "(finish_reason=%r, has_reasoning=%s).",
                        model_id,
                        elapsed,
                        finish_reason,
                        has_reasoning,
                    )
            except Exception as exc:
                logger.warning("OpenRouter model %s failed: %s", model_id, exc)
                last_err = exc
            finally:
                if resp is not None and hasattr(resp, "close"):
                    resp.close()
        if last_err:
            raise last_err
        return None

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        *,
        deadline: float | None = None,
    ) -> Optional[str]:
        timeout = self._effective_timeout(deadline)
        if timeout is None:
            logger.warning("LLM call budget exhausted before Gemini request.")
            return None
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.config.gemini_api_key}"
        )
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        resp = requests.post(url, json=body, timeout=timeout)
        if resp.status_code in (401, 402, 403):
            raise _NonRetryableCloudError(f"HTTP {resp.status_code}: {(resp.text or '')[:200]}")
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(part.get("text", "") for part in parts).strip()
        if text:
            self._set_last_source(f"Gemini ({self.model})")
            return text
        return None

    def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        *,
        deadline: float | None = None,
    ) -> Optional[str]:
        base = (self.config.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base}/chat/completions"
        is_openrouter = "openrouter.ai" in base
        headers = {
            "Authorization": f"Bearer {self.config.openai_api_key}",
            "Content-Type": "application/json",
        }
        if is_openrouter:
            headers["HTTP-Referer"] = "https://github.com/JamesssssW/us-stock-discord-bot"
            headers["X-Title"] = "US Stock Discord Bot"
            body = _build_openrouter_body(
                self.model or "",
                system_prompt,
                user_prompt,
                temperature,
                max_tokens,
                stream=True,
            )
        else:
            body = {
                "model": self.model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }

        attempt_wall_cap = _parse_timeout_env(
            "OPENROUTER_ATTEMPT_TIMEOUT_SECONDS",
            DEFAULT_OPENROUTER_ATTEMPT_WALL_TIMEOUT,
        )
        max_attempts = 2
        last_err: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            timeout = self._effective_timeout(deadline)
            if timeout is None:
                logger.warning("LLM call budget exhausted before OpenAI-compatible attempt %d/%d.", attempt, max_attempts)
                break
            t0 = time.monotonic()
            attempt_deadline = t0 + attempt_wall_cap
            if deadline is not None:
                attempt_deadline = min(attempt_deadline, deadline)
            resp = None
            try:
                if is_openrouter:
                    resp = requests.post(url, headers=headers, json=body, timeout=timeout, stream=True)
                else:
                    resp = requests.post(url, headers=headers, json=body, timeout=timeout)
                status = getattr(resp, "status_code", 200)
                if status in (401, 402, 403, 404):
                    raise _NonRetryableCloudError(f"HTTP {status}: {(getattr(resp, 'text', '') or '')[:300]}")
                if status == 429 and "free-models-per-day" in (getattr(resp, "text", "") or ""):
                    raise _NonRetryableCloudError(f"HTTP 429 daily limit: {(getattr(resp, 'text', '') or '')[:300]}")
                if status in (429, 502, 503, 504):
                    elapsed = time.monotonic() - t0
                    last_err = RuntimeError(f"HTTP {status}: {(getattr(resp, 'text', '') or '')[:300]}")
                    logger.warning(
                        "OpenAI-compatible endpoint (%s) returned HTTP %d in %.1fs (attempt %d/%d).",
                        self.model,
                        status,
                        elapsed,
                        attempt,
                        max_attempts,
                    )
                    if attempt < max_attempts:
                        sleep_s = 2.0 * attempt
                        if deadline is None or time.monotonic() + sleep_s < deadline - MIN_ATTEMPT_TIMEOUT_SECONDS:
                            time.sleep(sleep_s)
                            continue
                    break
                if not getattr(resp, "ok", status < 400):
                    elapsed = time.monotonic() - t0
                    err_text = (getattr(resp, "text", "") or "")[:300]
                    last_err = RuntimeError(f"HTTP {status}: {err_text}")
                    logger.warning(
                        "OpenAI-compatible endpoint (%s) returned HTTP %d in %.1fs: %s",
                        self.model,
                        status,
                        elapsed,
                        err_text[:200],
                    )
                    break
                text, finish_reason, has_reasoning, actual_model, timed_out = _read_chat_response(
                    resp,
                    attempt_deadline=attempt_deadline if is_openrouter else deadline,
                    fallback_model=self.model or "",
                )
                elapsed = time.monotonic() - t0
                if text:
                    used_model = actual_model or self.model
                    provider_label = "OpenRouter" if is_openrouter else "OpenAI"
                    self._set_last_source(f"{provider_label} ({used_model})")
                    logger.info(
                        "Generated copy via LLM (%s / %s, %d chars, %.1fs).",
                        self.provider,
                        used_model,
                        len(text),
                        elapsed,
                    )
                    return text
                if timed_out:
                    logger.warning(
                        "OpenAI-compatible endpoint (%s) aborted after %.1fs wall-clock limit while streaming "
                        "(attempt %d/%d, has_reasoning=%s).",
                        self.model,
                        elapsed,
                        attempt,
                        max_attempts,
                        has_reasoning,
                    )
                    self._trip_primary_cloud_breaker("streaming wall-clock timeout")
                    break
                logger.warning(
                    "OpenAI-compatible endpoint (%s) returned empty content in %.1fs "
                    "(attempt %d/%d, finish_reason=%r, has_reasoning=%s).",
                    self.model,
                    elapsed,
                    attempt,
                    max_attempts,
                    finish_reason,
                    has_reasoning,
                )
                if finish_reason == "length":
                    # Retrying with identical max_tokens will hit the same length cap
                    self._trip_primary_cloud_breaker("empty content due to finish_reason=length")
                    break
                if attempt < max_attempts:
                    sleep_s = 1.5
                    if deadline is None or time.monotonic() + sleep_s < deadline - MIN_ATTEMPT_TIMEOUT_SECONDS:
                        time.sleep(sleep_s)
                        continue
                else:
                    self._trip_primary_cloud_breaker("repeated empty content")
            finally:
                if resp is not None and hasattr(resp, "close"):
                    resp.close()

        if last_err:
            raise last_err
        return None

    def _call_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        *,
        deadline: float | None = None,
    ) -> Optional[str]:
        timeout = self._effective_timeout(deadline)
        if timeout is None:
            logger.warning("LLM call budget exhausted before Anthropic request.")
            return None
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.config.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = requests.post(url, headers=headers, json=body, timeout=timeout)
        if resp.status_code in (401, 402, 403):
            raise _NonRetryableCloudError(f"HTTP {resp.status_code}: {(resp.text or '')[:200]}")
        resp.raise_for_status()
        data = resp.json()
        content = data.get("content") or []
        text = "".join(
            block.get("text", "") for block in content if block.get("type") == "text"
        ).strip()
        if text:
            self._set_last_source(f"Anthropic ({self.model})")
            return text
        return None
