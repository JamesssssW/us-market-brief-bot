"""Dependency-light multi-provider LLM REST client (Local LLM / Gemini / OpenAI / OpenRouter / Anthropic)."""

from __future__ import annotations

import logging
import os
from typing import Optional

import requests

from src.config import Config

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_LLM_MODEL = "qwen4:35b-a3b"
DEFAULT_LOCAL_REASONING_EFFORT = "none"
DEFAULT_LOCAL_CONNECT_TIMEOUT = 4.0
DEFAULT_LOCAL_READ_TIMEOUT = 300.0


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


class LLMClient:
    """Unified REST client for Local LLM (Cloudflare Tunnel), Gemini, OpenAI (or compatible), and Anthropic."""

    def __init__(self, config: Config, timeout: int = 45) -> None:
        self.config = config
        self.timeout = timeout
        self.provider, self.model = self._resolve_provider()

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
                        import time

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
                    return None
                data = resp.json()
                choices = data.get("choices") or []
                if choices:
                    text = (choices[0].get("message", {}).get("content") or "").strip()
                    if text:
                        actual = data.get("model") or model_id
                        logger.info("Generated copy via Local LLM (%s, %d chars).", actual, len(text))
                        return text
                logger.warning("Local LLM (%s) returned empty content; falling back to cloud LLM.", model_id)
                return None
            except Exception as exc:
                logger.warning("Local LLM (%s) unavailable, falling back to cloud LLM: %s", model_id, exc)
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
        if not self.is_available:
            logger.info("No LOCAL_LLM_BASE_URL or LLM API key configured; using deterministic fallback copy.")
            return None

        # 0. Priority: Local LLM via Cloudflare Tunnel (fast-fail when PC is off)
        local_text = self._call_local_llm(system_prompt, user_prompt, temperature, max_tokens)
        if local_text:
            return local_text

        if self.provider is None:
            logger.info("No cloud LLM API key configured; using deterministic fallback copy.")
            return None

        try:
            if self.provider == "gemini":
                res = self._call_gemini(system_prompt, user_prompt, temperature, max_tokens)
            elif self.provider == "openai":
                res = self._call_openai(system_prompt, user_prompt, temperature, max_tokens)
            elif self.provider == "openrouter":
                res = self._call_openrouter(system_prompt, user_prompt, temperature, max_tokens)
            elif self.provider == "anthropic":
                res = self._call_anthropic(system_prompt, user_prompt, temperature, max_tokens)
            else:
                res = None
            if res:
                return res
        except Exception as exc:
            logger.warning("LLM request (%s/%s) failed: %s", self.provider, self.model, exc)

        # Automatic fallback to OpenRouter (e.g. openai/gpt-4o-mini) if primary provider failed/rate-limited
        if self.provider != "openrouter" and self.config.openrouter_api_key:
            try:
                logger.info("Falling back to OpenRouter (%s)...", self.config.openrouter_model)
                return self._call_openrouter(
                    system_prompt,
                    user_prompt,
                    temperature,
                    max_tokens,
                    override_model=self.config.openrouter_model,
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
    ) -> Optional[str]:
        """Call OpenRouter with automatic fallback to openrouter_fallback_model and :free tier."""
        import os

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
            else ["z-ai/glm-5.3:free", "google/gemma-4-31b-it:free", "openrouter/free"]
        )
        models_to_try: list[str] = []
        for candidate in (
            override_model or self.model or self.config.openrouter_model,
            self.config.openrouter_fallback_model,
            *free_models,
        ):
            if candidate and candidate not in models_to_try:
                models_to_try.append(candidate)

        last_err: Exception | None = None
        for model_id in models_to_try:
            try:
                body = {
                    "model": model_id,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                resp = requests.post(url, headers=headers, json=body, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices") or []
                if choices:
                    text = (choices[0].get("message", {}).get("content") or "").strip()
                    if text:
                        logger.info("Generated copy via OpenRouter (%s, %d chars).", model_id, len(text))
                        return text
            except Exception as exc:
                logger.warning("OpenRouter model %s failed: %s", model_id, exc)
                last_err = exc
        if last_err:
            raise last_err
        return None

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Optional[str]:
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
        resp = requests.post(url, json=body, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(part.get("text", "") for part in parts).strip()
        return text or None

    def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Optional[str]:
        import time

        base = (self.config.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.config.openai_api_key}",
            "Content-Type": "application/json",
        }
        if "openrouter.ai" in base:
            headers["HTTP-Referer"] = "https://github.com/JamesssssW/us-stock-discord-bot"
            headers["X-Title"] = "US Stock Discord Bot"

        body: dict[str, object] = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max(max_tokens, 2000) if "openrouter.ai" in base else max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        last_err: Exception | None = None
        for attempt in range(1, 4):
            resp = requests.post(url, headers=headers, json=body, timeout=self.timeout)
            if resp.status_code == 429 and "free-models-per-day" in resp.text:
                last_err = RuntimeError(f"HTTP 429: {resp.text[:300]}")
                break
            if resp.status_code in (429, 502, 503, 504) and attempt < 3:
                logger.warning(
                    "OpenAI-compatible endpoint returned HTTP %d (attempt %d/3), retrying...",
                    resp.status_code,
                    attempt,
                )
                time.sleep(2.0 * attempt)
                continue
            if not resp.ok:
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                break
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return None
            text = (choices[0].get("message", {}).get("content") or "").strip()
            if text:
                actual_model = data.get("model") or self.model
                logger.info(
                    "Generated copy via LLM (%s / %s, %d chars).",
                    self.provider,
                    actual_model,
                    len(text),
                )
                return text
            if attempt < 3:
                time.sleep(1.5)

        if last_err:
            raise last_err
        return None

    def _call_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> Optional[str]:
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
        resp = requests.post(url, headers=headers, json=body, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("content") or []
        text = "".join(
            block.get("text", "") for block in content if block.get("type") == "text"
        ).strip()
        return text or None
