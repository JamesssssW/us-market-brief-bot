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

        if explicit == "gemini" and self.config.gemini_api_key:
            return "gemini", model_override or "gemini-2.5-flash"
        if explicit == "openai" and self.config.openai_api_key:
            return "openai", model_override or "gpt-4o-mini"
        if explicit == "anthropic" and self.config.anthropic_api_key:
            return "anthropic", model_override or "claude-3-5-haiku-latest"
        if explicit in ("github", "github_models") and self.config.github_models_token:
            return "github_models", model_override or "openai/gpt-4o-mini"

        if self.config.gemini_api_key:
            return "gemini", model_override or "gemini-2.5-flash"
        if self.config.openai_api_key:
            return "openai", model_override or "gpt-4o-mini"
        if self.config.anthropic_api_key:
            return "anthropic", model_override or "claude-3-5-haiku-latest"
        if self.config.github_models_token:
            return "github_models", model_override or "openai/gpt-4o-mini"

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
            text: Optional[str] = None
            if self.provider == "gemini":
                text = self._call_gemini(system_prompt, user_prompt, temperature, max_tokens)
            elif self.provider == "openai":
                text = self._call_openai(
                    system_prompt,
                    user_prompt,
                    temperature,
                    max_tokens,
                    api_key=self.config.openai_api_key,
                    base_url=self.config.openai_base_url or "https://api.openai.com/v1",
                )
            elif self.provider == "github_models":
                text = self._call_openai(
                    system_prompt,
                    user_prompt,
                    temperature,
                    max_tokens,
                    api_key=self.config.github_models_token,
                    base_url="https://models.github.ai/inference",
                )
            elif self.provider == "anthropic":
                text = self._call_anthropic(system_prompt, user_prompt, temperature, max_tokens)

            if text:
                logger.info("Generated copy via LLM (%s / %s, %d chars).", self.provider, self.model, len(text))
            return text
        except Exception as exc:
            logger.warning("LLM request (%s/%s) failed, using fallback: %s", self.provider, self.model, exc)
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
        *,
        api_key: str,
        base_url: str,
    ) -> Optional[str]:
        base = base_url.rstrip("/")
        url = f"{base}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = requests.post(url, headers=headers, json=body, timeout=self.timeout)
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return None
        text = choices[0].get("message", {}).get("content", "").strip()
        return text or None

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
