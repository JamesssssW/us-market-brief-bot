"""Discord Webhook client with multipart attachments, 429 retry, and dry-run export."""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)


class DiscordClient:
    """Posts messages, embeds, and PNG attachments to one or more Discord Webhook URLs."""

    def __init__(
        self,
        webhook_url: str | Sequence[str],
        *,
        dry_run: bool = False,
        output_dir: Path | str = "output",
        job_name: str = "default",
        username: str = "Alert",
        timeout: int = 30,
    ) -> None:
        raw_list = [webhook_url] if isinstance(webhook_url, str) else list(webhook_url)
        urls: list[str] = []
        for item in raw_list:
            for part in str(item).split(","):
                u = part.strip()
                if u and u not in urls:
                    urls.append(u)

        self.webhook_urls = urls
        self.webhook_url = urls[0] if urls else ""
        self.dry_run = dry_run
        self.output_dir = Path(output_dir) / job_name
        self.username = username
        self.timeout = timeout
        self._msg_counter = 0

        if not self.dry_run and not self.webhook_urls:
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

        results = [
            self._post_webhook(url, payload, attachment_paths, target_idx=i + 1)
            for i, url in enumerate(self.webhook_urls)
        ]
        if len(results) == 1:
            return results[0]
        return {"targets": len(results), "results": results}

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
            "webhook_targets": len(self.webhook_urls),
        }
        payload_path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("[DRY-RUN] Saved Discord payload to %s", payload_path)
        return record

    def _post_webhook(
        self,
        webhook_url: str,
        payload: dict[str, Any],
        attachment_paths: list[Path],
        *,
        target_idx: int = 1,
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
                        webhook_url,
                        data={"payload_json": json.dumps(payload, ensure_ascii=False)},
                        files=files,
                        timeout=self.timeout,
                    )
                finally:
                    for fh in opened:
                        fh.close()
            else:
                resp = requests.post(
                    webhook_url,
                    json=payload,
                    timeout=self.timeout,
                )

            if resp.status_code in (200, 204):
                logger.info(
                    "Sent Discord webhook message #%d to target %d/%d (status %d)",
                    self._msg_counter,
                    target_idx,
                    len(self.webhook_urls),
                    resp.status_code,
                )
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
