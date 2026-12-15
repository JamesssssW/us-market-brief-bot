"""Discord Webhook client with multipart attachments, 429 retry, and dry-run export."""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)


class DiscordClient:
    """Posts messages, embeds, and PNG attachments to a Discord Webhook URL."""

    def __init__(
        self,
        webhook_url: str,
        *,
        dry_run: bool = False,
        output_dir: Path | str = "output",
        job_name: str = "default",
        username: str = "Alert",
        timeout: int = 30,
    ) -> None:
        self.webhook_url = webhook_url.strip()
        self.dry_run = dry_run
        self.output_dir = Path(output_dir) / job_name
        self.username = username
        self.timeout = timeout
        self._msg_counter = 0

        if not self.dry_run and not self.webhook_url:
            raise ValueError(
                f"Discord Webhook URL is missing for job '{job_name}'. "
                "Set the corresponding DISCORD_WEBHOOK_* env var or run with --dry-run."
            )

    def send(
        self,
        *,
        content: str | None = None,
        embeds: list[dict[str, Any]] | None = None,
        attachments: list[Path | str] | None = None,
        username: str | None = None,
    ) -> dict[str, Any]:
        """Send one message (optional text, embeds, and PNG file attachments)."""
        self._msg_counter += 1
        payload: dict[str, Any] = {
            "username": username or self.username,
        }
        if content:
            payload["content"] = content[:2000]
        if embeds:
            payload["embeds"] = embeds

        attachment_paths = [Path(p) for p in (attachments or []) if Path(p).exists()]

        if self.dry_run:
            return self._write_dry_run(payload, attachment_paths)

        return self._post_webhook(payload, attachment_paths)

    def _write_dry_run(
        self,
        payload: dict[str, Any],
        attachment_paths: list[Path],
    ) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        copied_files: list[str] = []
        for src in attachment_paths:
            dst = self.output_dir / src.name
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            copied_files.append(str(dst))

        payload_path = self.output_dir / f"payload_{self._msg_counter:02d}.json"
        record = {
            "payload": payload,
            "attachments": copied_files,
        }
        payload_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("[DRY-RUN] Saved Discord payload to %s", payload_path)
        return record

    def _post_webhook(
        self,
        payload: dict[str, Any],
        attachment_paths: list[Path],
    ) -> dict[str, Any]:
        max_attempts = 4
        for attempt in range(1, max_attempts + 1):
            if attachment_paths:
                opened = []
                try:
                    files: dict[str, tuple[str, Any, str]] = {}
                    for idx, path in enumerate(attachment_paths):
                        fh = path.open("rb")
                        opened.append(fh)
                        files[f"files[{idx}]"] = (path.name, fh, "image/png")

                    resp = requests.post(
                        self.webhook_url,
                        data={"payload_json": json.dumps(payload, ensure_ascii=False)},
                        files=files,
                        timeout=self.timeout,
                    )
                finally:
                    for fh in opened:
                        fh.close()
            else:
                resp = requests.post(
                    self.webhook_url,
                    json=payload,
                    timeout=self.timeout,
                )

            if resp.status_code in (200, 204):
                logger.info("Sent Discord webhook message #%d (status %d)", self._msg_counter, resp.status_code)
                if resp.text:
                    try:
                        return resp.json()
                    except ValueError:
                        return {"status": resp.status_code}
                return {"status": resp.status_code}

            if resp.status_code == 429:
                retry_after = 2.0
                try:
                    retry_after = float(resp.json().get("retry_after", 2.0))
                except Exception:
                    pass
                sleep_s = min(max(retry_after, 0.5), 15.0) + 0.25
                logger.warning("Discord rate-limited (429); sleeping %.2fs (attempt %d/%d)", sleep_s, attempt, max_attempts)
                time.sleep(sleep_s)
                continue

            raise RuntimeError(
                f"Discord webhook failed with HTTP {resp.status_code}: {resp.text[:500]}"
            )

        raise RuntimeError("Discord webhook failed after repeated 429 rate-limit retries.")
