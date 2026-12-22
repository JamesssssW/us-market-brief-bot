# US & HK Stock Market Discord Bot (`us-stock-discord-bot`)

自動化美股盤前速報、盤後總結（Aftermarket）、美港指數技術分析與觀察名單掃描 Discord Bot，由 GitHub Actions（＋可選 Cloudflare Worker 準時觸發）驅動。

## 排程與模組總覽（香港／澳門時間 HKT）

| Workflow | 排程時間（HKT） | CLI 指令 | 推送內容 |
| :--- | :--- | :--- | :--- |
| `premarket.yml` | **21:00**（美東夏令）／**22:00**（美東冬令）<br>星期一至五，自動跳過 NYSE 休市 | `python main.py premarket` | **2 張獨立卡片**：<br>① 美股盤前速報（ES/NQ 期指＋過去 12 小時焦點）<br>② **盤前異動股**（市值 ≥ \$50億，±5% 急升／急跌＋原因） |
| `aftermarket.yml` | **06:07**（星期二至六） | `python main.py aftermarket`<br>`python main.py index` | **4 張盤後卡片**＋美港指數技術分析：<br>① 盤後短報 ② 跨資產與板塊 ETF＋金十日曆<br>③ **盤後異動股**（市值 ≥ \$50億，±5% 急升／急跌＋原因）<br>④ Fear & Greed／VIX 情緒指標圖 |
| `watchlist-stock.yml` | **06:37**（星期二至六） | `python main.py watchlist` | 觀察名單強勢股形態與技術指標掃描 |
| `index.yml` | 手動觸發 | `python main.py index` | 美股指數（SPY/QQQ/DIA）技術分析（`^HSI` 與 `3033.HK` 已移至 `hk-market-brief-bot`） |

## 本地安裝與測試

```bash
pip install -r requirements.txt

# 執行單元測試
pytest -v

# Dry-run 測試（輸出 Discord JSON 與圖表到 output/，不推送到 Discord）
python main.py premarket --dry-run --force
python main.py aftermarket --dry-run --force
```

## GitHub Actions Secrets 設定

| Secret | 說明 |
| :--- | :--- |
| `DISCORD_WEBHOOK_DAILY_BRIEF` | `#daily-brief` 主頻道 Webhook（盤前＋盤後速報） |
| `DISCORD_WEBHOOK_DAILY_BRIEF_2` | 第二組同步頻道 Webhook（選填） |
| `DISCORD_WEBHOOK_WATCHLIST` | `#watchlist-stock` 頻道 Webhook |
| `DISCORD_WEBHOOK_INDEX` | 指數技術分析頻道 Webhook |
| `OPENROUTER_API_KEY` | OpenRouter API Key（預設 `openai/gpt-4o-mini` → `google/gemini-2.5-flash-lite` → `:free` 免費層；亦支援 `GEMINI_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`） |
| `LOCAL_LLM_BASE_URL` | 選填：優先使用之本機 LLM 網址（**推薦 Tailscale 內網**：如 `http://100.x.y.z:11434`，連唔到即 4 秒 fast-fail 退回雲端／`:free`） |
| `LOCAL_LLM_MODEL` | 選填（GitHub **Variable**）：本機模型名稱（預設 `qwen3.6`，如 `gemma4:12b`、`qwen3.6:35b-a3b`） |
| `TS_OAUTH_CLIENT_ID` / `TS_OAUTH_SECRET` | 選填：**Tailscale OAuth Client**（免費、免域名、免信用卡；預設 tag `tag:ci`，可用 Variable `TS_TAGS` 覆寫） |
| `LOCAL_LLM_API_KEY` | 選填：若使用 ngrok Traffic Policy 或反代 Bearer Token 時填寫 |
| `CF_ACCESS_CLIENT_ID` / `CF_ACCESS_CLIENT_SECRET` | 選填：若改用 Cloudflare Tunnel + Access Service Token 時填寫 |
| `JIN10_MCP_TOKEN` | 金十數據 MCP Token（7×24 快訊與財經日曆） |
