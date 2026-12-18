"""Jin10 Data MCP client for macro quote fallback, 7x24 flash news, and economic calendar."""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from src.data.market_data import BRIEF_TICKERS, TickerSnapshot

logger = logging.getLogger(__name__)

JIN10_MCP_URL = "https://mcp.jin10.com/mcp"
JIN10_PROTOCOL_VERSION = "2025-11-25"
BEIJING_TZ = ZoneInfo("Asia/Shanghai")

# Yahoo symbol -> Jin10 MCP quote code
YAHOO_TO_JIN10_QUOTE: dict[str, str] = {
    "^GSPC": "SPX",
    "^DJI": "DJI",
    "GC=F": "XAUUSD",
    "SI=F": "XAGUSD",
    "CL=F": "USOIL",
}

_MACRO_FLASH_KEYWORDS = (
    "美联储", "美聯儲", "美股", "标普", "標普", "纳指", "納指", "道指",
    "美债", "美債", "CPI", "PCE", "非农", "非農", "失业", "失業", "GDP",
    "降息", "加息", "鲍威尔", "鮑威爾", "特朗普", "关税", "關稅",
    "英伟达", "英偉達", "苹果", "蘋果", "特斯拉", "原油", "黄金", "黃金", "比特币", "比特幣",
)


def _strip_html(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", "", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


class Jin10McpClient:
    """Minimal Streamable HTTP MCP client for https://mcp.jin10.com/mcp."""

    def __init__(
        self,
        token: str | None = None,
        server_url: str = JIN10_MCP_URL,
        timeout: int = 15,
    ) -> None:
        self.token = (token if token is not None else os.getenv("JIN10_MCP_TOKEN", "")).strip()
        self.server_url = server_url
        self.timeout = timeout
        self.session_id: str | None = None
        self._req_id = 0
        self._initialized = False

    @property
    def is_available(self) -> bool:
        return bool(self.token)

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.token}",
            "MCP-Protocol-Version": JIN10_PROTOCOL_VERSION,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    @staticmethod
    def _parse_response(content_type: str, raw_body: str) -> dict[str, Any] | None:
        text = raw_body.strip()
        if not text:
            return None
        if (
            "text/event-stream" in content_type.lower()
            or text.startswith("event:")
            or text.startswith("data:")
        ):
            messages: list[dict[str, Any]] = []
            data_lines: list[str] = []
            for line in text.splitlines():
                if line.startswith("data:"):
                    data_lines.append(line[5:].strip())
                elif line == "" and data_lines:
                    payload = "\n".join(data_lines)
                    data_lines = []
                    if payload and payload != "[DONE]":
                        try:
                            messages.append(json.loads(payload))
                        except json.JSONDecodeError:
                            pass
            if data_lines:
                payload = "\n".join(data_lines)
                if payload and payload != "[DONE]":
                    try:
                        messages.append(json.loads(payload))
                    except json.JSONDecodeError:
                        pass
            for msg in reversed(messages):
                if isinstance(msg, dict) and ("result" in msg or "error" in msg):
                    return msg
            return messages[-1] if messages else None
        return json.loads(text)

    def _post(self, payload: dict[str, Any], *, expect_response: bool = True) -> dict[str, Any] | None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.server_url,
            data=data,
            headers=self._headers(),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
            if sid:
                self.session_id = sid
            content_type = resp.headers.get("Content-Type", "")
            body = resp.read().decode("utf-8", errors="replace")

        if not expect_response:
            return None
        parsed = self._parse_response(content_type, body)
        if parsed is None:
            raise RuntimeError("Empty response from Jin10 MCP server.")
        if "error" in parsed:
            raise RuntimeError(f"Jin10 MCP error: {parsed['error']}")
        return parsed

    def ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._post(
            {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "initialize",
                "params": {
                    "protocolVersion": JIN10_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "us-stock-discord-bot", "version": "1.0.0"},
                },
            },
            expect_response=True,
        )
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, expect_response=False)
        self._initialized = True

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        self.ensure_initialized()
        clean_args = {k: v for k, v in (arguments or {}).items() if v is not None}
        resp = self._post(
            {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "tools/call",
                "params": {"name": name, "arguments": clean_args},
            },
            expect_response=True,
        )
        assert resp is not None
        result = resp.get("result") or {}
        if result.get("isError") is True:
            raise RuntimeError(f"Jin10 tool '{name}' returned error: {result}")

        sc = result.get("structuredContent")
        if isinstance(sc, dict):
            return sc

        # Fallback: parse JSON embedded in content[0].text
        for item in result.get("content") or []:
            if isinstance(item, dict) and item.get("type") == "text":
                txt = (item.get("text") or "").strip()
                if txt.startswith("{") or txt.startswith("["):
                    try:
                        parsed = json.loads(txt)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        pass
        return result


def fetch_jin10_macro_fallback(
    missing_tickers: list[str],
    *,
    token: str | None = None,
) -> dict[str, TickerSnapshot]:
    """Fetch fallback macro snapshots from Jin10 MCP for supported symbols missing from Yahoo."""
    client = Jin10McpClient(token=token)
    if not client.is_available:
        return {}

    targets = [t for t in missing_tickers if t in YAHOO_TO_JIN10_QUOTE]
    if not targets:
        return {}

    recovered: dict[str, TickerSnapshot] = {}
    for yahoo_sym in targets:
        j_code = YAHOO_TO_JIN10_QUOTE[yahoo_sym]
        try:
            res = client.call_tool("get_quote", {"code": j_code})
            d = res.get("data") if isinstance(res, dict) else None
            if not isinstance(d, dict):
                continue
            close = float(d["close"])
            high = float(d.get("high") or close)
            low = float(d.get("low") or close)
            chg = float(d.get("ups_price") or 0.0)
            chg_pct = float(d.get("ups_percent") or 0.0)
            prev_close = close - chg if close != chg else close
            intraday_low_pts = low - prev_close
            intraday_low_pct = (intraday_low_pts / prev_close * 100.0) if prev_close else 0.0
            dt_str = str(d.get("time") or "")[:10] or datetime.now(BEIJING_TZ).strftime("%Y-%m-%d")

            recovered[yahoo_sym] = TickerSnapshot(
                ticker=yahoo_sym,
                name=BRIEF_TICKERS.get(yahoo_sym, str(d.get("name") or yahoo_sym)),
                date=dt_str,
                close=close,
                prev_close=prev_close,
                change=chg,
                change_pct=chg_pct,
                high=high,
                low=low,
                intraday_low_pct=intraday_low_pct,
                intraday_low_pts=intraday_low_pts,
                wtd_pct=None,
                prev_week_close_date=None,
            )
            logger.info("Jin10 fallback recovered macro quote %s (%s) = %.2f", yahoo_sym, j_code, close)
        except Exception as exc:
            logger.warning("Jin10 quote fallback failed for %s (%s): %s", yahoo_sym, j_code, exc)

    return recovered


def fetch_jin10_brief_context(
    *,
    max_flash: int = 8,
    max_calendar: int = 6,
    token: str | None = None,
) -> dict[str, Any]:
    """
    Fetch recent US/macro 7x24 flash news and high-impact weekly economic calendar
    events from Jin10 MCP to enrich #daily-brief. Always fails safely to empty lists.
    """
    client = Jin10McpClient(token=token)
    if not client.is_available:
        return {"flash": [], "calendar": []}

    flash_out: list[dict[str, str]] = []
    cal_out: list[dict[str, Any]] = []

    try:
        fl_res = client.call_tool("list_flash", {})
        items = (fl_res.get("data") or {}).get("items") or []
        prioritized: list[dict[str, str]] = []
        general: list[dict[str, str]] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            content = _strip_html(str(it.get("content") or it.get("title") or ""))
            if not content or len(content) < 12:
                continue
            entry = {
                "time": str(it.get("time") or ""),
                "content": content[:220],
            }
            if any(kw in content for kw in _MACRO_FLASH_KEYWORDS):
                prioritized.append(entry)
            else:
                general.append(entry)
        flash_out = (prioritized + general)[:max_flash]
    except Exception as exc:
        logger.warning("Jin10 list_flash failed (continuing without Jin10 flash): %s", exc)

    try:
        cal_res = client.call_tool("list_calendar", {})
        raw_events = cal_res.get("data") or []
        now_bj = datetime.now(BEIJING_TZ)
        window_start = (now_bj - timedelta(days=1)).strftime("%Y-%m-%d")
        window_end = (now_bj + timedelta(days=3)).strftime("%Y-%m-%d")

        high_impact: list[dict[str, Any]] = []
        for ev in raw_events:
            if not isinstance(ev, dict):
                continue
            star = int(ev.get("star") or 0)
            if star < 3:
                continue
            pub_time = str(ev.get("pub_time") or "")
            pub_day = pub_time[:10]
            if pub_day and not (window_start <= pub_day <= window_end):
                continue
            title = _strip_html(str(ev.get("title") or ""))
            if not title:
                continue
            high_impact.append(
                {
                    "pub_time": pub_time,
                    "star": star,
                    "title": title,
                    "previous": ev.get("previous"),
                    "consensus": ev.get("consensus"),
                    "actual": ev.get("actual"),
                    "affect_txt": ev.get("affect_txt"),
                }
            )
        # Prefer US / major events first, then chronological
        high_impact.sort(
            key=lambda e: (0 if "美国" in e["title"] or "美联储" in e["title"] else 1, -e["star"], e["pub_time"])
        )
        cal_out = high_impact[:max_calendar]
    except Exception as exc:
        logger.warning("Jin10 list_calendar failed (continuing without Jin10 calendar): %s", exc)

    if flash_out or cal_out:
        logger.info("Jin10 context loaded: %d flash items, %d high-impact calendar events.", len(flash_out), len(cal_out))
    return {"flash": flash_out, "calendar": cal_out}
