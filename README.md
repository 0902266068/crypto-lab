# 全市場量化分析與模擬複盤系統 (Crypto / 美股 / 台股)

整合 **TradingView 圖表**、**幣安 WebSocket 即時串流**、**美股/台股行情**、**斐波那契與技術指標**、**策略回測**、以及 **鉅亨網 / 金十數據 / 幣圈新聞 + FreeLLMAPI AI 模擬操盤** 的量化研究與複盤系統。

## 本機啟動方式

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

開啟瀏覽器前往 `http://127.0.0.1:8000`。

## 環境變數設定（選填，用於 FreeLLMAPI）

在專案根目錄建立 `.env` 檔案（請勿上傳至 GitHub）：

```env
FREELLMAPI_KEY=your_key_here
FREELLMAPI_BASE_URL=
FREELLMAPI_MODEL=auto:fast
```

## 雲端部署（從 GitHub 一鍵上線）

可將此 GitHub 倉庫直接連結至 **Render** 或 **Railway**：
- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
