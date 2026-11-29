# Taiwan LSTM All Listed V4.0

Windows 11 / Python 3.12。全市場功能預設使用現行 TWSE 普通股 ISIN 清單，四碼股票代號、上市市場、CFI ES，不含 ETF、權證、特別股、存託憑證、上櫃或興櫃。中文網頁失敗會嘗試英文網頁及 TWSE 公司簡稱。清單若少於 500 檔拒絕建立工作，不能保證來源完整性。

## 安裝
在包含 app.py 的資料夾開啟 PowerShell：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

不要用 `python app.py`。若啟動虛擬環境受限，可直接使用 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` 及 `.\.venv\Scripts\python.exe -m streamlit run app.py`。

## 操作
1. 開啟 http://localhost:8501，選全上市 AI 掃描。
2. 建立工作（自動抓官方普通股清單與 Yahoo ^TWII 參考日）。初始設定 2019-01-01、30 日視窗、20 epochs、batch size 64。
3. 先跑 10 或 20 檔驗證，再選「全部剩餘標的」。每檔結果與錯誤獨立寫入 SQLite。掃描期間請保持終端機開啟；若中斷，重開同一工作繼續。勿同時多視窗執行同一工作。
4. 排行榜只列與市場參考日相同的成功結果。其他成功、失敗、待處理均列於執行紀錄。可重試失敗或下載 CSV。
5. 個股圖表選擇已完成股票。單一股票分析保留 V3 功能。

## 資料與限制
- market_runs/*.sqlite 為每次工作的結果；新工作固定截止日（不含當日）、名單及設定。不同工作不混排。股票逐檔下載，歷史還原價格可能在供應商端修訂，並非不可變快照。
- 模型採 70/15/15 時間切分、訓練集標準化、驗證集早停與選閾值；每股至少 200 個有效樣本。日線模型不表示有可獲利策略。不同股票測試期間可能不同。
- 不保存每檔模型權重，只保存預測、K 線、訓練歷史、績效及工作狀態。新交易日建立新工作。現行名單回看歷史有存活者偏誤。
- TensorFlow 原生 Windows 預設 CPU；大量股票逐檔訓練成本高。無交易回測、交易成本、投資組合配置，未實際下單。
- 網路資料及完整 TensorFlow/Streamlit 執行需於使用者電腦驗證。
