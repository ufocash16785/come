# CoME — Chain of Micro Experts

在凍結的預訓練模型（預設 Qwen2.5-0.5B）上**並聯掛載**一個零初始化的動態 PEER 記憶層，
用固定的公開資料協定（TriviaQA 新知識流 → NaturalQuestions / GSM8K 遺忘回測）
研究持續學習時的「學得進去」與「不忘記」之間的取捨。

完整設計見 [spec/come_spec_v3.md](spec/come_spec_v3.md)；**接手請先讀 [notes/handover.md](notes/handover.md)**。本 repo 目前實作到階段 3。

## 與前兩個 repo 的關係

| repo | 內容 | 狀態 |
|---|---|---|
| coepeer | v1：從頭訓練 GPT-lite + 固定 PEER 網格 | Stage 0 結果無資訊量，停用 |
| dynamicn | v2：動態平方和 Bank pool | 架構元件沿用到本 repo |
| **come** | v3：預訓練骨幹 + 並聯掛載 + 固定資料協定 | 進行中 |

## 目錄

```
spec/come_spec_v3.md          實驗規格
notes/handover.md           交接文件：架構與參數定義、狀態、已知問題、待辦（接手請先讀）
configs/
  qwen05b_4090.yaml           預設：單 Bank、C=1（靜態 sparse memory 基礎設定）
  qwen05b_4090_c2.yaml        消融：C=2 鏈
  qwen15b_4090.yaml           階段 1 過不了 NQ 門檻時的備用骨幹
src/
  config.py                   Config 與合法性檢查（4090 專家數上限）
  backbone.py                 載入骨幹；dry-run 用隨機小 Qwen2 + byte tokenizer
  parallel_mount.py           並聯掛載、凍結骨幹、分支開關與存取
  dynamic_bank_pool.py        動態 Bank 與精確 Global Top-k（沿用 dynamicn）
  bank_initializer.py         add_bank 冷啟動（沿用 dynamicn，階段 4 使用）
  routing_utils.py            causal window、query norm
  data.py                     固定資料協定的讀取、sha256 驗證、LM batch 串流
  evaluate.py                 QA F1、GSM8K NLL、背景 LM loss、slot 使用率
  continual.py                階段 3：事實批次、LoRA、TF-IDF slot 選擇、梯度遮罩
  runlog.py                   CLI 與結果寫入
scripts/
  prepare_data.py             一次性凍結資料到 data/*.jsonl + manifest.json
  eval_baseline.py            階段 1：原模型基準
  mount_and_warmup.py         階段 2：掛載恆等驗證 + 基底 Bank 暖身
  routing_report.py           從既有 checkpoint 重算路由集中度與崩潰門檻
  continual_update.py         階段 3：以一種方法寫入事實流，追蹤學習與遺忘
  compare_stage3.py           階段 3 彙總表與排序門檻
  diagnose_sparse.py          sparse memory 學不進去的診斷：步長探測、寫入與讀取的 slot 重疊
  overfit_probe.py            單批過擬合探測：方法存不存得下一批事實、評測提示讀不讀得到
tests/                        71 個單元測試
```

## 使用方式

一律透過 `./run.sh` 執行（它只多做兩件事：設 `USE_TF=0`、設 `PYTHONUNBUFFERED=1`）。

> **為什麼要 `USE_TF=0`**：本機 `~/.local` 有舊版 tensorflow（對 numpy<2 編譯），而
> `transformers` 在 import 時會探測 `is_tf_available()` 並真的 import TF，於是
> `SystemError: initialization of _pywrap_checkpoint_reader raised unreported exception`
> （外層顯示為 `AttributeError: _ARRAY_API not found`），任何碰到
> `transformers.models.*` 的程式都會死。本專案是純 torch，關掉 TF 探測即可；
> 在乾淨環境無副作用。設 `PYTHONUNBUFFERED=1` 是為了 log 重導到檔案時仍能即時看到階段輸出。

```bash
pip install -r requirements.txt
./run.sh -m pytest -q tests

# 不下載任何東西，CPU 幾秒內跑完整條路徑
./run.sh scripts/eval_baseline.py --dry-run
./run.sh scripts/mount_and_warmup.py --dry-run

# 正式流程（4090）
./run.sh scripts/prepare_data.py                 # 只跑一次，凍結資料
./run.sh scripts/eval_baseline.py                # 階段 1
./run.sh scripts/mount_and_warmup.py             # 階段 2
./run.sh scripts/mount_and_warmup.py --config configs/qwen05b_4090_c2.yaml
```

任何欄位都可用 `--override key=value` 覆寫。正式結果寫入 `results/runs.jsonl`，
dry-run 只寫 `results/dry_run.jsonl`。腳本在門檻未過時以 exit code 2 結束。

## 階段門檻

| 階段 | 過關條件 |
|---|---|
| 1 基準 | NQ F1 ≥ 5，否則改用 `qwen15b_4090.yaml` |
| 2a 掛載 | logits 最大差為 0，三項指標與原模型相同 |
| 2b 暖身 | 背景 val loss 不高於基準、路由未崩潰（有效 slot ≥ 5% 且前 1% slot 佔比 ≤ 50%）、NQ F1 下降 ≤ 1 點 |
| 3 baseline | 遺忘程度排序為 full FT ≥ LoRA ≥ sparse memory（在新知識 F1 相近時比較） |

slot 使用率只記錄、不當門檻，理由見 spec §4.1。既有 checkpoint 可直接重新判定：

```bash
./run.sh scripts/routing_report.py checkpoints/qwen05b_base_warmup.pt
```

## 階段 3：三個 baseline

三種方法都從同一個暖身後的 checkpoint 出發，依相同順序單次走過 1000 筆 TriviaQA 事實、不重播：

```bash
./run.sh scripts/continual_update.py --method full_ft
./run.sh scripts/continual_update.py --method lora
./run.sh scripts/continual_update.py --method sparse_memory
./run.sh scripts/compare_stage3.py               # 彙總表 + 排序門檻
```

學習率是掃描軸，預設值只是起點。用 `--override update_lr_lora=3e-4 --tag lr3e-4` 這樣的寫法
掃描：`--tag` 讓每次執行在結果裡有不同名字，`compare_stage3.py` 會各列一行，
門檻取每種方法遺忘最少的那一次。細節見 spec §4.2。

**評測成本**（首次實跑：一個完整量測點 3000 題約 28 分鐘）已用三種方式壓低，數值定義不變：

- 生成在每列都輸出換行後就停。計分本來就只取第一行，測試確認計分文字相同。
- 寫入中途的量測點（250/500/750）遺忘探針每個資料集只取前 200 筆（`eval_limit_intermediate`），
  新知識只量已寫入的事實（均勻取樣最多 200 筆），各自與同一批題目的寫入前數字比較；
  寫入前與最終點一律用完整資料集。
- 寫入前的數字只跟 checkpoint、凍結資料、評測設定有關，量一次後快取在
  `results/before_cache_*.json`，三種方法與整個學習率掃描共用。`--no-before-cache` 可強制重量。

每個量測點會印出耗時。若完整點仍遠慢於預期，先確認 GPU 上同時只有一支腳本在跑。

## 實跑紀錄（4090，Qwen2.5-0.5B）

| 階段 | 結果 |
|---|---|
| 1 | NQ F1 10.69，過關 |
| 2a | 掛載後模型不變，過關 |
| 2b | 背景 val loss 3.1779 → 3.1659；NQ F1 10.69 → 10.75；有效 slot 6.7%、前 1% slot 佔比 44.3%（262,144 tokens），過關 |

2b 的有效 slot 比例離 5% 門檻只有 1.7 個百分點，851 個 slot 就佔一半存取；
之後若調整 query norm 或加 load balance，這是第一個要看的數字。

## 目前的驗證範圍

- 已驗證（CPU dry-run）：44 個單元測試；三份 config 與數種消融組合；掛載恆等、
  checkpoint 往返、關閉分支後還原骨幹、專家數上限防護、資料雜湊防竄改；
  階段 3 三種方法的完整流程，以及 sparse memory 只更新被選中 slot。
- 已在 4090 實跑：資料凍結、階段 1、階段 2。
- **尚未實跑**：階段 3。它的預設超參（學習率、每批步數、top-t）沒有任何實測依據。

## 尚未實作

階段 4（動態 Bank 對決）、階段 5（消融）。`add_bank` 與冷啟動邏輯已隨
`dynamic_bank_pool.py` 帶入並有測試，但還沒有接上新知識寫入流程。
