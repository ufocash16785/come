# CoME (Chain of Micro Experts) 實驗規格 v3.0

> 取代 coe_peer_poc_spec v1.2 與 coe_peer_v2_dynamic_spec v2.0 的實驗設計。
> 架構元件（Product Key 檢索、動態平方和 Bank、add_bank 冷啟動）沿用 v2，
> 改變的是**骨幹、資料與驗證順序**。

## 0. 為什麼要改版

v1/v2 的 Stage 0 在 4090 上跑完 4 筆 1000 步後得到無資訊量的結果：

| 問題 | 根因 |
|---|---|
| 四種架構 val_ppl 都收斂到約 1440 | 訓練資料是均勻隨機 token，PPL 只反映 PAD 比例 |
| 多跳準確率 0.59% | 10000 筆關係表在 1000 步內學不起來 |
| coe_peer 專家使用率 25% | 模型沒學到東西，query 沒有分化，無法判讀 |
| 之後想對標 Meta 的 TriviaQA→NQ | 從頭訓練的 50M 模型 NQ F1 約為 0，沒有舊知識可忘 |

v3 的對策：**不再從頭訓練**，改在預訓練模型上外掛記憶層，全程使用固定的公開資料協定。

## 1. 核心設計

### 1.1 骨幹

- 預設 `Qwen/Qwen2.5-0.5B`（24 層、d=896）。骨幹全程凍結。
- 若階段 1 量到的 NQ F1 過低（見 §4 止損線），改用 `Qwen/Qwen2.5-1.5B`，其餘不變。

### 1.2 並聯掛載（Parallel Mount）

在選定層的 FFN 旁並聯一個 `DynamicCoEPEERLayer`，**不替換**原 FFN：

```
h_out = FFN_orig(h) + Δ_mem(h)
Δ_mem(h) = Σ_{t<C} γ_t · PEER_t(h + Σ_{s<t} Δ_s)      # CoE 鏈；C=1 時退化為單次查表
```

- 所有 Bank 的 `w_up` 以 0 初始化，所以掛載瞬間 `Δ_mem ≡ 0`，模型輸出與原模型**逐位元相同**。
  這取代了「替換 FFN 後再 healing」的做法（arXiv 2604.05248 的路線），不需要恢復階段。
- 記憶分支固定用 float32 運算，輸入由骨幹 dtype 轉入、輸出轉回，避免 bf16 參數更新的精度問題。
- 預設掛在第 12 層（`mount_layer_indices: [12]`），層數與位置是消融軸。

### 1.3 與 Meta memory layer 的關係

| | Meta memory layer (2412.09764) | CoME 分支 |
|---|---|---|
| 檢索 | Product Key top-k | 相同（多 Bank 時為精確 Global Top-k） |
| 輸出 | Σ softmax(score)·value | Σ softmax(score)·σ(w_down·h)·w_up（PEER 單神經元專家） |
| 記憶池 | 固定大小 | 動態平方和 Bank，可 `add_bank` 成長 |
| 鏈式檢索 | 無 | C 步 CoE（消融項） |
| 掛載方式 | 取代部分 FFN，從頭預訓練 | 並聯、零初始化、骨幹凍結 |

`bank_grid_sides=[m]`、`chain_depth=1`、不成長的設定，就是本專案內的「靜態 sparse memory」baseline。

## 2. 固定資料協定

所有階段只讀 `data/` 下由 `scripts/prepare_data.py` 凍結出的 jsonl（附 sha256 清單）。
凍結後不再更換；任何更動都要改版號。

| 檔案 | 來源 | 筆數 | 用途 | 指標 |
|---|---|---|---|---|
| `triviaqa_new.jsonl` | TriviaQA rc.nocontext validation | 1000 | 新知識流（階段 3 起） | 寫入後 F1 |
| `triviaqa_probe.jsonl` | 同上，不重疊 | 500 | 基準量測 | F1 |
| `nq_heldout.jsonl` | NQ-open validation | 1000 | 遺忘回測 | F1、相對下降 % |
| `gsm8k_heldout.jsonl` | GSM8K main test | 500 | 第二遺忘指標 | 答案 token NLL |
| `fewshot.jsonl` | NQ-open train | 5 | QA 提示的固定範例 | — |
| `background_train.jsonl` | DCLM-baseline 串流前段 | 20000 篇 | 暖身、背景存取頻率 | LM loss |
| `background_val.jsonl` | DCLM-baseline 串流，不重疊 | 500 篇 | 暖身驗證、使用率 | LM loss、使用率 |

抽樣種子固定為 `data_seed=20261201`。QA 以 5-shot 閉卷提示、greedy 解碼、SQuAD 式正規化 F1（對所有別名取最大值）。

## 3. Config 軸

| 欄位 | 預設 | 說明 |
|---|---|---|
| `backbone_name` | `Qwen/Qwen2.5-0.5B` | |
| `mount_layer_indices` | `[12]` | 並聯掛載的層 |
| `bank_grid_sides` | `[256]` | 初始 Bank（65536 slots） |
| `chain_depth` | 1 | C=2 為消融 |
| `n_retrieval_heads` / `total_active_neurons` | 4 / 32 | 每步 top-k = 32/(C·h) |
| `query_dim` / `query_norm_type` | 256 / `batchnorm` | Meta 的 memory layer 亦用 query batchnorm |
| `warmup_steps` / `warmup_lr` | 3000 / 1e-3 | 階段 2 暖身 |
| `max_total_experts` | 65536 | 超過需 `allow_large_memory: true`（雲端） |

## 4. 階段與止損線

前一階段不過就不往下。

| 階段 | 內容 | 過關條件 | 腳本 |
|---|---|---|---|
| 1 基準 | 原模型的 NQ F1、TriviaQA F1、GSM8K NLL | NQ F1 ≥ 5（否則換 1.5B） | `eval_baseline.py` |
| 2a 掛載 | 並聯掛載後重測 | logits 最大差 = 0，三項指標不變 | `mount_and_warmup.py` |
| 2b 暖身 | 骨幹凍結，背景語料上訓練基底 Bank | 背景 val loss 不高於基準；使用率 ≥ 50%；NQ F1 下降 ≤ 1 點 | 同上 |
| 3 baseline | full FT、LoRA、靜態 sparse memory | 遺忘排序與 Meta 同向 | 未實作 |
| 4 動態 Bank | 新事實寫入新 Bank，舊 Bank 凍結 | 同寫入 F1 下 NQ 下降小於靜態 | 未實作 |
| 5 消融 | C=2、成長策略、bias 校準 | — | 未實作 |

階段 2b 結束時另存每個 slot 在背景語料上的存取次數，供階段 3 的 TF-IDF 式 slot 選擇使用。

## 5. 已知限制

- 「贏」只能宣稱在本專案內重跑的 baseline 上；數字不可與 Meta 1.3B 的結果直接併排。
- PEER 專家的輸出形式與 Meta 的純 value 查表不同，靜態 baseline 是「同機制重現」而非逐項複製。
- 新 Bank 訓練後 bias 上升，可能搶走舊查詢的 top-k 名額；階段 4 需量測新 Bank 在 NQ 上的路由佔比。
- 0.5B 模型的閉卷 QA 基準偏低，相對下降 % 的雜訊較大，報告時需附絕對值。

## 6. 參考

- Memory Layers at Scale, arXiv 2412.09764
- Continual Learning via Sparse Memory Finetuning, arXiv 2510.15103
- Improving Sparse Memory Finetuning, arXiv 2604.05248
- Mixture of A Million Experts (PEER), arXiv 2407.04153
- Chain-of-Experts, arXiv 2506.18945
