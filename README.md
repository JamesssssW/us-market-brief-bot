# US Stock Discord Alert Bot

一套可透過 **GitHub Actions** 免費定時執行、並透過 **Discord Webhook** 自動推送三個專業美股分析頻道嘅自動化系統：

1. **`#daily-brief`（美股每日速報）**：港式財經繁體收市短報（指數、美債、焦點板塊與個股）＋ **跨資產指標（TLT、10年債息、DXY、黃金、白銀、WTI原油、BTC、ETH）與 11 大板塊／細分主題 ETF 強弱排行** ＋ CNN Fear & Greed 暗黑儀表盤圖表與 VIX 波動率剖析。
2. **`#watchlist-stock`（動能回踩／突破掃股雷達）**：每日收市後掃描 **S&P 500 + Nasdaq-100 + 羅素 2000 + 熱門 AI 股 + 大小板塊 ETF**（約 1,700+ 隻），篩選 IBD 相對強弱領先且 10/20/50/200 EMA 多頭排列嘅縮量回踩或放量突破標的，按英文字母順序推送暗黑 K 線圖與一句英文短評。
3. **`#usspy`（SPY 每日／每週交易觀察）**：程式自動計算 EMA、MACD 動能柱狀態、波段高低點下降／上升趨勢線（白色斜虛線）及支持／阻力區間（水平點線），輸出圖文一致嘅交易劇本。

---

## 系統架構

```
GitHub Actions (Cron 定時)
   ├── TradingView Scan + Yahoo v8 ──▶ 指數 / 跨資產 / 大小板塊 ETF / 1,700+ 美股池 OHLCV
   ├── CNN JSON API ──▶ Fear & Greed 原始讀數及歷史對比
   ├── RSS 聚合 (CNBC / MarketWatch / Google News) ──▶ 當日財經頭條
   ├── Python 技術分析與選股引擎 ──▶ EMA / MACD / Pivot 趨勢線 / RS 排名
   ├── Matplotlib 暗黑繪圖引擎 ──▶ K 線圖、趨勢線標註、Fear & Greed 儀表盤
   ├── (可選) LLM REST API ──▶ Gemini / OpenAI / DeepSeek / Claude 生成自然分析文案
   └── Discord Webhook ──▶ 自動發送 Embed 卡片 + PNG 高清圖表
```

> **提示**：就算暫時唔填入任何 LLM API Key，系統亦內置完整嘅**確定性規則文案引擎**，開箱即用，唔會斷線或報錯。

---

## 快速部署教學（GitHub Actions + Discord Webhook）

### 步驟 1：喺 Discord 建立 3 條 Webhook URL
喺你嘅 Discord Server 入面，分別進入以下三個頻道：
1. `#daily-brief` → **編輯頻道** → **整合 (Integrations)** → **Webhooks** → **新 Webhook** → **複製 Webhook URL**
2. `#watchlist-stock` → 重複以上步驟取得第 2 條 Webhook URL
3. `#usspy` → 重複以上步驟取得第 3 條 Webhook URL

*(建議 Webhook 名稱都改做 `Alert`，就會同原版一樣顯示 `Alert [APP]`。)*

---

### 步驟 2：將專案上傳到你嘅 GitHub Repo
將 `us-stock-discord-bot/` 推送到你嘅 GitHub（Public 或 Private Repo 皆可，GitHub Actions 對 Public Repo 完全免費無限用量；Private Repo 每月亦有 2,000 分鐘免費額度，遠超每日幾分鐘所需）。

---

### 步驟 3：喺 GitHub 設定 Secrets
打開你嘅 GitHub Repo → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**：

| Secret 名稱 | 必填？ | 說明 |
| :--- | :--- | :--- |
| `DISCORD_WEBHOOK_DAILY_BRIEF` | 必填 | `#daily-brief` 頻道嘅 Webhook URL |
| `DISCORD_WEBHOOK_WATCHLIST` | 必填 | `#watchlist-stock` 頻道嘅 Webhook URL |
| `DISCORD_WEBHOOK_USSPY` | 必填 | `#usspy` 頻道嘅 Webhook URL |
| `GEMINI_API_KEY` | 選填（推薦） | Google Gemini API Key（用嚟潤飾 `#daily-brief` 港式財經短報、`#watchlist-stock` 短評同 `#usspy` 劇本） |
| `OPENAI_API_KEY` | 選填 | 如果想改用 OpenAI / DeepSeek / OpenRouter，填呢個即可 |
| `OPENAI_BASE_URL` | 選填 | 配合 OpenAI 相容端點用（例如 `https://api.deepseek.com/v1`） |
| `ANTHROPIC_API_KEY` | 選填 | 如果想改用 Claude API |
| `LLM_PROVIDER` | 選填 | 強制指定 `gemini` / `openai` / `anthropic` |
| `LLM_MODEL` | 選填 | 自訂模型名稱（預設為 `gemini-2.5-flash` / `gpt-4o-mini` / `claude-3-5-haiku-latest`） |

---

### 步驟 4：喺 GitHub Actions 測試運行
進入 Repo 嘅 **Actions** 分頁：
1. 揀選 `Daily Brief (#daily-brief)`、`Watchlist Screener (#watchlist-stock)` 或 `SPY Analysis (#usspy)`。
2. 點擊右邊 **Run workflow**：
   - **想先試效果唔發去 Discord**：勾選 `dry_run = true`，執行完可以喺頁面底部嘅 **Artifacts** 下載返生成嘅 PNG 圖表同 JSON 睇！
   - **想即刻發去 Discord**：保持 `dry_run = false`，`force = true`，點擊 **Run workflow** 即可喺頻道見到訊息！

---

## 自動排程時間（香港／澳門時間 HKT）

- **Daily Brief**：週一至五 `22:00 UTC`（即香港時間週二至六 `06:00`）
- **SPY Analysis**：每週一收市後 `22:15 UTC`（即香港時間週二 `06:15`；如果想改做每日跑，打開 `.github/workflows/usspy.yml` 將 cron 改為 `15 22 * * 1-5` 即可）
- **Watchlist Screener**：週一至五 `22:30 UTC`（即香港時間週二至六 `06:30`）

*(系統內置美國假期檢查：若當日係美國公眾假期無開市，排程會自動跳過，唔會重覆推送。)*

---

## 本機執行方式（可選）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # 填入你的 Webhook 與 API Key

# Dry-run 測試（只生成圖表與 JSON 至 output/，唔會發送至 Discord）
python main.py daily-brief --dry-run --force
python main.py usspy --dry-run --force --mode weekly
python main.py watchlist --dry-run --force --max-stocks 6

# 實際發送至 Discord
python main.py all
```

運行單元測試：
```bash
pytest tests/test_core.py
```
