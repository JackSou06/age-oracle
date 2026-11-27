# Age Oracle 95% 合格規則

合格定義：預測年齡 ±2 歲的模型估計機率至少95%。固定最多40題，達標可提早停止，40題未達標標記未合格。此數值不是已經真人驗證的準確率。

BO固定95%門檻，僅最佳化多樣性與回答成本兩個權重。重新執行五個seeds、450次策略搜尋評估，另以獨立驗證資料選部署策略。

| 情境 | 策略 | MAE | 題數 | ±2歲命中率 | 達95%門檻比例 |
|---|---|---:|---:|---:|---:|
| matched | random | 2.198 | 39.94 | 70.9% | 1.1% |
| matched | fixed | 1.713 | 38.44 | 78.3% | 19.7% |
| matched | information_gain | 1.268 | 32.28 | 89.5% | 50.2% |
| matched | information_gain_map | 1.320 | 32.42 | 88.8% | 49.7% |
| matched | bo_optimized | 1.254 | 32.32 | 89.0% | 50.1% |
| matched | random_search_optimized | 1.282 | 32.20 | 89.2% | 50.5% |
| matched | grid_search_optimized | 1.245 | 32.38 | 89.0% | 50.1% |
| matched | ig_same_stopping | 1.268 | 32.28 | 89.5% | 50.2% |
| matched | random_same_stopping | 2.198 | 39.94 | 70.9% | 1.1% |
| shifted | random | 3.838 | 39.98 | 50.0% | 0.2% |
| shifted | fixed | 3.610 | 39.29 | 52.6% | 11.6% |
| shifted | information_gain | 2.640 | 34.55 | 60.9% | 40.5% |
| shifted | information_gain_map | 2.657 | 34.69 | 60.3% | 40.1% |
| shifted | bo_optimized | 2.569 | 34.44 | 61.8% | 41.4% |
| shifted | random_search_optimized | 2.535 | 34.44 | 61.2% | 42.0% |
| shifted | grid_search_optimized | 2.475 | 34.51 | 62.0% | 40.9% |
| shifted | ig_same_stopping | 2.640 | 34.55 | 60.9% | 40.5% |
| shifted | random_same_stopping | 3.838 | 39.98 | 50.0% | 0.2% |

部署策略：
{"threshold": 0.95, "diversity": 0.11981750856181891, "cost": 0.36098280995465876, "max_questions": 40, "estimator": "median"}

完整設定、來源、原始紀錄及圖表見 results/deployed_policy.json、benchmark.json 與 report.html。
