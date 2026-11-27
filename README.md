# Age Oracle 世代觀測站

以生活記憶推論年齡的網頁研究原型。內層使用 Bayesian inference 更新年齡機率，以資訊增益、多樣性與回答成本自適應選題；外層使用 BoTorch 離線最佳化多樣性與成本權重。正式遊戲固定採用 BO 策略、95% 模型信心門檻與最多 40 題。

包含 React／TypeScript 介面、FastAPI 本機服務、120 題臺灣文化題庫、GP／Log EI 最佳化與五個 seeds 的實驗結果。所有題目機率皆為人工假設，尚未以真人資料校準。

## 網站與報告

- **[直接體驗 Age Oracle](https://jacksou06.github.io/age-oracle/)**：免安裝，直接在瀏覽器作答。
- [完整實驗報告與圖表](https://jacksou06.github.io/age-oracle/report.html)
- [實驗原始結果](results/benchmark.json) · [部署策略與驗證紀錄](results/deployed_policy.json)

## 實驗簡要報告

### 問題與研究目標

固定題序可能問到與個人無關的生活經驗，也難以兼顧猜測誤差與作答負擔。本專案研究能否透過 Bayesian Optimization（BO）調整提問策略，以較少問題取得可接受的年齡預測。若每次策略評估需要多位真人完成遊戲，招募、時間與疲勞都會形成成本；本次先以模擬受試者驗證流程。

### 方法與最佳化設定

內層遊戲以 10–70 歲均勻先驗開始，根據回答作貝葉斯更新，以後驗中位數預測年齡。選題分數結合正規化的預期資訊增益、近期題目類別多樣性及人工設定的回答成本。外層 BO 搜尋兩個參數：多樣性權重 **β ∈ [0,1]** 與成本權重 **γ ∈ [0,1]**，最小化 **J = MAE + 0.2 × 平均題數**，其中 0.2 歲／題是設計取捨。

每次搜尋先評估 5 組 Sobol 初始點，再以 Gaussian Process（`SingleTaskGP`）與最小化版本的 `LogExpectedImprovement` 反覆推薦、評估及更新，共 30 次候選評估。預測年齡 ±2 歲的模型機率達 95% 時可提早停止；40 題仍未達標則標記未合格。門檻及題數上限固定，BO 不會降低門檻。

### 實驗設計

題庫共 120 題、六類，版本為 2026.2。使用五個 seeds（11、22、33、44、55），比較 BO、隨機搜尋與網格搜尋，各 30 次候選評估，合計 **450 次**，且共用每個 seed 的 5 個初始點。每 seed 以 300 位模擬受試者搜尋，兩種情境各以另外 200 人測試；同一人的各題答案預先抽樣，供各策略共用。

- **模型相符（matched）**：依推論模型產生答案，加入 8% 略過。
- **分布偏移（shifted）**：另加入記憶位移、類別偏好、回答噪聲與 15% 略過。

正式遊戲僅提供 BO 自適應選題；隨機選題與其他搜尋方法都是離線實驗對照。

### 結果摘要

| 情境 | 策略 | MAE（歲） | 平均題數 | ±2 歲命中率 | J |
|---|---|---:|---:|---:|---:|
| 模型相符 | 固定題序 | 1.71 ± 0.08 | 38.44 | 78.3% | 9.40 |
| 模型相符 | 純資訊增益 | 1.27 ± 0.16 | 32.28 | 89.5% | 7.72 |
| 模型相符 | BO 策略 | 1.25 ± 0.17 | 32.32 | 89.0% | 7.72 |
| 分布偏移 | 固定題序 | 3.61 ± 0.45 | 39.29 | 52.6% | 11.47 |
| 分布偏移 | 純資訊增益 | 2.64 ± 0.23 | 34.55 | 60.9% | 9.55 |
| 分布偏移 | BO 策略 | 2.57 ± 0.11 | 34.44 | 61.8% | 9.46 |

數值為五個 seed 的平均；MAE 的 ± 表示 seed 間樣本標準差。BO 列使用每個 seed 各自搜尋後的最佳已觀測策略，並非單一部署策略的實測成績。

![BO、隨機搜尋與網格搜尋的收斂曲線](results/convergence.png)

收斂圖來自搜尋資料，曲線為五個 seed 的平均，陰影是標準差，並非信賴區間；上表來自獨立測試資料。

### 判讀與限制

在模型相符情境，BO 相較固定題序的 MAE 由 1.71 降至 1.25 歲，平均題數由 38.44 降至 32.32 題。但 BO 與其他策略搜尋方法表現接近：相對網格搜尋的平均 ΔJ 在相符與偏移情境分別為 −0.003、+0.080，配對 seed bootstrap 的 95% 區間分別為 [−0.040, 0.036]、[−0.026, 0.183]，均跨過 0。只有五個 seeds，目前不能宣稱 BO 普遍較佳。

部署策略由另外 300 位模擬受試者（seed 90001）驗證後選出，權重為 **β = 0.1198、γ = 0.3610**，未使用最終測試集挑參數。BO 策略在兩種測試情境達 95% 模型信心的比例為 50.1% 與 41.4%；**95% 是模型的停止門檻，不代表已達 95% 真人準確率**。

題目機率、回答成本與條件獨立假設仍需真人資料驗證；文化差異與相關記憶可能造成過度自信。下一步應先校準 likelihood 與信心，再評估真人測試成本；Multi-objective BO 與 Transfer BO 仍是後續延伸，目前未實作。

## 啟動遊戲

從 GitHub 下載原始碼後，請先建置本機版前端：

```bash
cd frontend
npm ci
npm run build
cd ..
```

接著 macOS 可在終端機執行，或雙擊 `run.command`：

```bash
./run.command
```

在瀏覽器開啟 http://127.0.0.1:8000 。完成上述前端建置後即可啟動。原工作區會使用既有的隔離 Python 環境；搬到其他資料夾後，腳本會建立 `.venv` 並依鎖定檔安裝依賴，首次啟動需要網路。按 Control-C 停止服務。可用 `AGE_ORACLE_PORT=8001 ./run.command` 更換連接埠。

Windows／Linux 或手動設定：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Windows 使用 `.venv\Scripts\activate` 啟用環境。此版本實際驗證環境為 macOS arm64、Python 3.14；跨平台安裝尚未驗證。PyTorch 在 Python 3.14 會發出其 JIT 相容性提醒，本專案的 GP 流程不使用 JIT。

## 95% 合格規則

合格是「預測年齡 ±2 歲的模型機率至少 95%」，不是已驗證的真人準確率。達標可提早結束；40 題後未達標，仍顯示預測但明確標記未合格，全部略過則不猜年齡。模型可信區間顯示為 95%。

BO 固定 threshold=0.95，最佳化 diversity 與 cost 兩個權重，範圍均為 0–1；沒有降低門檻的權限。所有基準實驗使用相同的 95% 停止條件和 40 題上限。

## 操作

遊戲自動使用 results/deployed_policy.json 中的 BO 已觀測最佳策略，固定最多 40 題。玩家只需回答「有／沒有／不知道」，不用設定任何策略，也無隨機出題選項。

- 每次回答更新年齡 posterior，依資訊增益、多樣性權重與回答成本挑選下一題，不重複提問。
- 達到模型信心門檻可提早結束；40 題是上限，不保證每局問滿。
- 鍵盤 1／2／3 可回答；回上一題修改會重算機率。
- 研究模式只切換分布、entropy、資訊增益的顯示，不影響策略。
- 結果顯示預測、95% 模型可信區間、±2 歲機率及停止原因，可匯出 JSON。
- 全部略過時顯示資訊不足。
- 實驗室保留隨機／固定順序／純 IG 等研究基準；這些不是玩家可選的遊戲模式。

策略來源：五個 seeds 各執行真實 BO，固定 40 題上限，固定95%門檻，搜尋多樣性與回答成本權重。從五個實際觀測到的 BO 勝出策略中，以額外 300 位獨立驗證使用者選出部署策略；不使用最終測試集挑參數。策略檔保存參數、候選分數、種子與題庫 SHA256。題庫版本不符或缺少策略時，服務回 503，不會偷偷退回隨機或手寫策略。

Session 保存在單一服務行程的記憶體中，最多 1,000 局、每局一小時。重啟服務後舊局失效；MVP 請以單一 worker 啟動。

## 重跑實驗

在已安裝依賴的 Python 環境，於專案根目錄執行：

```bash
python -m experiments.run_benchmark --budget 30 --seeds 11 22 33 44 55
python -m experiments.render_report
```

若沿用本次工作區環境，可將 `python` 換成 `../../work/age-oracle-venv/bin/python`。快速流程檢查可使用 `--budget 6 --seeds 11 --train-users 60 --test-users 60 --output results/smoke`，避免覆蓋正式結果。

每個 seed 使用 300 位搜尋使用者、兩個情境各 200 位獨立測試使用者。答案在開始搜尋前逐人逐題抽樣並固定。年齡分層後，餘數年齡隨機選取，避免固定偏向較年輕族群。搜尋與測試使用 `seed*100+1/2/3` 的不同亂數種子。沒有擬合題目 likelihood 的訓練階段；未來若擬合題庫，須再增設獨立訓練資料。

搜尋空間為 β∈[0,1]、γ∈[0,1]；固定 τ=0.95、最大 40 題。最小化 J=MAE+0.2×平均題數；0.2 的單位為歲／題，是設計假設。

BO、random search、grid search 各評估 30 組策略，共用五個初始 Sobol 點。BO 剩餘 25 次使用 Gaussian process 與最小化版本的 LogExpectedImprovement；GP 以雙精度擬合實際評估的 J。相同 cohort 使評估在固定 seed 下可重現，因此使用小的固定觀測雜訊。若連續 acquisition 最佳化重複選到同點，改在隨機候選池上選 acquisition 最大值，仍依據 GP，並記錄來源。

共比較九種策略：隨機、固定順序、純 IG（median）、純 IG（MAP）、BO／random search／grid search 各自的最佳策略，以及沿用 BO 停止設定的 IG／隨機控制組。三種搜尋方法選出的策略都在相同獨立測試使用者上評估，並輸出以 seed 為單位的成對差異與 95% percentile bootstrap 區間。預設只有五個 seeds，區間僅描述不確定性，不代表普遍優勢。MAP／median 基準的停止路徑可能不同；users.csv 額外保存每個最終 posterior 上兩種規則的誤差，方便分開比較。

新版固定順序採六類輪流交錯；原始 48 題的 ID／文字／參數保留，新增 72 題並使用較保守的未校準 likelihood。新版結果同時受到題庫、固定題序及預測規則變更影響，不可只歸因於題數增加。選題分數每輪將 IG 除以剩餘題目的最大 IG；多樣性是最近五題中不同類別的比例；成本為題庫中 0–1 的人工設定值。第一題的多樣性項對所有題目相同。

`matched` 根據推論 likelihood 抽樣並加入 8% 略過；`shifted` 加入每人 -3～+3 歲的記憶位移、共用的類別偏好、額外回答雜訊與 15% 略過。略過事件假設與題目、年齡獨立；畫面 IG 是在有／沒有條件下的二元資訊增益，未乘上回答率。類別共用偏好會使測試回答相關，故偏差情境更具挑戰性。

## 結果檔

- `results/report.html`：可離線閱讀的結果摘要與圖表。
- `results/deployed_policy.json`：遊戲實際採用的策略及獨立驗證來源。
- `results/benchmark.json`：全部設定、五個 seeds、搜尋軌跡、最佳策略、測試指標、環境與題庫 SHA256。
- `results/search_<seed>_<method>.json`：逐次候選、目標值、目前最佳值、耗時及最佳化警告。
- `results/users.csv`：每位測試使用者的誤差、題數、信心與有效回答數。
- `results/summary.csv`：跨 seeds 的指標平均與樣本標準差。
- `results/paired_comparisons.json`：成對 seed 差異與 bootstrap 區間。
- `results/convergence.*`、`tradeoff.*`、`calibration.*`、`paired_differences.*`：可獨立使用的 PNG／SVG。

圖表中收斂成績來自搜尋集，策略表現來自獨立測試集。誤差帶為 seeds 間標準差，並非信賴區間。校準圖採五個固定寬度區間，空區間不顯示。模擬全部略過時，以先驗中央年齡 40 計入評估，另報無資訊比例，避免排除困難案例造成偏差。

## 測試與前端開發

```bash
python -m pytest -q
cd frontend
npm ci
npm run build
```

開發時分別啟動 FastAPI 與 `npm run dev`；Vite 代理 `/api` 至 8000 埠。修改正式建置後重新載入瀏覽器；初次產生 `dist` 後需重啟 FastAPI。

測試涵蓋 Bayesian update 手算、IG 完整列舉核對、posterior 有效性、不重複提問、全部略過、停止原因、過期請求、API 完整遊戲、模擬與遊戲一致性，以及真實 GP 建議／評估迴圈。測試不依賴外部 API。

## API

所有回應以 `/api` 為前綴；OpenAPI 文件位於 `/docs`。

| 方法 | 路徑 | 功能 |
|---|---|---|
| GET | `/api/health` | 題庫版本與服務狀態 |
| POST | `/api/game/start` | 建立 BO 遊戲，傳空 JSON `{}`，固定使用 BO 策略 |
| GET | `/api/game/{id}` | 讀取目前狀態與續玩 |
| POST | `/api/game/{id}/answer` | 傳 `question_id`、`answer`、`version` |
| POST | `/api/game/{id}/undo` | 傳當前 `version` 撤回上一個答案 |
| GET | `/api/game/{id}/result` | 讀取完成結果；未完成回 409 |
| GET | `/api/experiments/results` | 讀取實際離線實驗結果 |

建立遊戲端點拒絕玩家傳入 policy／selection 等額外欄位（422）。答案只接受 yes、no、unknown；版本或題目不符回 409，不修改狀態。失效 session 回 404。實驗程式內仍可設定研究策略，不對玩家開放。

## 限制與後續

此原型適用於娛樂與研究展示。±2 歲信心為模型估計，並非已驗證的真人命中率。題目給定年齡後的條件獨立假設可能導致過度自信；題庫固定為 2026 年臺灣文化快照。尚未建立真人回饋資料庫、跨地區模型、校準器、Transfer BO 或多目標 BO。

下一階段應先以經同意的真實回答校準題目機率，再研究問題相關性與多目標取捨。此專案不收集真實年齡、姓名或生日，也不提供資格判定。

## 參考

- Yi-Chi Liao, Bayesian Optimization in Everyday Life, 2026 課程作業。
- 使用者提供的 Age Oracle 專案規格。
- https://botorch.org/docs/getting_started
- https://fastapi.tiangolo.com/tutorial/testing/

獨立設計題庫與演算法；未使用 KEPIGAME 原始碼，亦未確認其內部演算法。

## GitHub Pages

GitHub Pages 版本不需要 Python 伺服器。以 `npm run build:pages` 建置後，瀏覽器載入已版本化的題庫、BO 策略與實驗結果，執行 Bayesian update、自適應選題及95%門檻判斷。BO 模型仍由本專案 Python 離線程式實際訓練，並非在網站上即時重訓。

`.github/workflows/pages.yml` 會在 main 分支更新時建置並部署 GitHub Pages。儲存庫的 Settings → Pages 需選擇 GitHub Actions 為來源。部署後 `/report.html` 提供完整實驗報告。

網站遊戲紀錄只保存在使用者目前分頁的 sessionStorage，一小時有效；不會送到伺服器。GitHub Pages 不提供 Python API，原 FastAPI 本機版仍可用 `run.command` 執行。若要重新產生 BO 策略，先在本機執行 Python 實驗，再提交結果檔即可。
