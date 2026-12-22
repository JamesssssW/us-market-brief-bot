"""Dependency-light multi-provider LLM REST client (Gemini / OpenAI / Anthropic)."""

from __future__ import annotations

import logging
from typing import Optional

import requests

from src.config import Config

logger = logging.getLogger(__name__)


class LLMClient:
    """Unified REST client for Gemini, OpenAI (or compatible), and Anthropic."""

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
        return self.provider is not None

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.25,
        max_tokens: int = 1600,
    ) -> Optional[str]:
        """Generate text from the configured LLM, returning None on unavailability or error."""
        if not self.is_available:
            logger.info("No LLM API key configured; using deterministic fallback copy.")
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
