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

抽樣種子固定為 `data_seed=20261201`。（2026-12-03 增補：第二個協定實例放在 `data_s2/`，`data_seed=20261202`，背景檔複製自 `data/`，QA 與 GSM8K 題目排除第一個實例出現過的題目；兩個實例並存，第一個實例不變。）QA 以 5-shot 閉卷提示、greedy 解碼、SQuAD 式正規化 F1（對所有別名取最大值）。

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
| 2b 暖身 | 骨幹凍結，背景語料上訓練基底 Bank | 背景 val loss 不高於基準；路由未崩潰（見 §4.1）；NQ F1 下降 ≤ 1 點 | 同上 |
| 3 baseline | full FT、LoRA、靜態 sparse memory | 遺忘排序與 Meta 同向（見 §4.2） | `continual_update.py`、`compare_stage3.py` |
| 4 動態 Bank | 新事實寫入新 Bank，舊 Bank 凍結 | 同寫入 F1 下 NQ 下降小於靜態 | 未實作 |
| 5 消融 | C=2、成長策略、成長 Bank 的加法式 vs 競爭式設計 | — | 未實作 |

階段 2b 結束時另存每個 slot 在背景語料上的存取次數，供階段 3 的 TF-IDF 式 slot 選擇使用。

### 4.1 路由崩潰門檻（v3.1 修訂）

v3.0 沿用 v1 的「slot 使用率 ≥ 50%」當門檻。首次 4090 實跑量到 32.8%，檢討後改掉，理由：

- 50% 是 v1 為「取代 FFN、從頭訓練」訂的。那裡沒被用到的專家等於浪費模型容量。
  並聯分支不同：原 FFN 還在，沒被背景語料用到的 slot 是之後寫入新知識的空位。
- 使用率是「至少被存取一次」的聯集，會隨統計的 token 數上升，本身不是穩定的量。
- 真正要擋的是崩潰：存取集中在極少數 slot，其餘形同不存在。

新門檻（兩項都要過，每個掛載層分別計算，取自暖身後背景訓練串流的存取次數）：

| 指標 | 定義 | 門檻 |
|---|---|---|
| 有效 slot 比例 | exp(存取分佈的熵) / slot 總數 | ≥ 5% |
| 前 1% slot 佔比 | 最忙的 1% slot 佔全部存取的比例 | ≤ 50% |

使用率照常記錄但不當門檻。這兩條線是在看到 32.8% 那次實跑的集中度數字**之前**訂的，
之後不因結果調整；若沒過，處理方式是改 query norm 或加 load balance 後重跑暖身，不是改線。

`scripts/routing_report.py <checkpoint>` 可直接從既有 checkpoint 算出這些數字，不需重訓。

### 4.2 階段 3：三個 baseline

三種方法從同一個階段 2 checkpoint 出發，依相同順序單次走過 `triviaqa_new` 的 1000 筆事實，不重播。
骨幹一律以 float32 載入（避免 full FT 與 LoRA 的小更新被 bf16 捨入吃掉），「寫入前」的數字在同一支腳本、同一 dtype 下重量。

- **事實的形式**：`Q: {問題}
A: {答案}
`，與評測提示的結尾同形；loss 只算答案 token。
- **每批**：`fact_batch_size` 筆事實、`update_steps_per_batch` 步（預設 8 筆、4 步）。
- **評測**：每 `eval_every_facts` 筆事實量一次。
  - 遺忘探針：NQ F1、GSM8K NLL、沒寫入過的 `triviaqa_probe` F1。中途點每個資料集取前
    `eval_limit_intermediate` 筆（預設 200），與同一子集的寫入前數字比較；寫入前與最終點用完整資料集。
  - 新知識：中途點**只量已寫入的事實**（在已寫入範圍內均勻取樣，最多 200 筆），
    與同一批事實的寫入前 F1 比較。尚未寫入的事實行為等同 `triviaqa_probe`，混進來會讓
    「新知識 F1」因為與學習無關的原因下降。最終點量全部 1000 筆。
  - 最終點另報「依寫入順序四等分的增益」：前段遠低於後段，表示該方法把剛學的東西又蓋掉了。
- **學習量的基準不是 0**：模型在寫入前對 `triviaqa_new` 已有約 25 的 F1（0.5B、fp32 實測 24.94）。
  學習量一律以相對寫入前的增益（`new_f1_gain`）報告。

| 方法 | 可訓練參數 | 優化器 | 預設學習率 |
|---|---|---|---|
| `full_ft` | 骨幹與記憶分支全部 | AdamW | 1e-5 |
| `lora` | 每層 q_proj、v_proj 的 rank-16 adapter | AdamW | 1e-4 |
| `sparse_memory` | 每批 TF-IDF 前 t 個 slot 的 w_up、w_down | SGD，無動量 | 2.0 |

**sparse memory 的 slot 選擇**（依 arXiv 2510.15103）：

- tf(i) = slot i 在本批非 padding token 上的存取次數佔比。
- idf(i) = log((|B|+1) / (df(i)+1))，df(i) 是 `tfidf_background_batches` 個背景批次中存取過 slot i 的批次數。
- 取 tf·idf 最高的 `sparse_top_t` 個（預設 500），每批在第一次 forward 時選定；其餘 slot 的梯度歸零。
- key、bias、query 投影全部凍結。用無動量 SGD 是為了讓沒被選中的 slot 真的不動。

**門檻**：三種方法各至少一次完成的執行，遺忘程度（NQ F1 相對下降 %）排序為
full FT ≥ LoRA ≥ sparse memory。同一方法有多次執行時取遺忘最少的那次。
這個比較只在三者的新知識 F1 相近時有意義；若 sparse memory 遺忘少只是因為沒學進去，不算過關。

**診斷用的第四種方法 `memory_adam`**（不參與門檻）：更新記憶分支的全部參數（slot 值、key、bias、query 投影），
用 AdamW。目的是回答「這個掛載點的記憶分支到底存不存得下這些事實」，把 sparse SGD 的寫入規則排除在外。
動機：首輪實跑中 sparse_memory 在 lr 2–10 沒有學習（增益 +0.27 以內，在雜訊內），lr ≥ 30 起增益轉負、遺忘上升，
沒有任何學習率能同時有增益。單批診斷（`diagnose_sparse.py`）曾判為步長問題，實跑不支持：診斷每個學習率只走 4 批
並從 checkpoint 重來，看不到 500 次累積更新造成的漂移。

判讀：`memory_adam` 達到明顯增益（≥ +3）→ 分支存得下，問題在 sparse SGD 的寫入規則；
仍學不進去 → 瓶頸是掛載點與讀出路徑（單一第 12 層、下游層從未被訓練去讀這條通道），
階段 4 的動態 Bank 若用同一個掛載點也會得到同樣的零，必須先改掛載設計。

**遺忘的量法與雜訊**（首輪實跑後補充）：NQ 有 1000 題，單題 F1 標準差約 0.3，F1 標準誤約 1 個點，
相對於基準 11.05 約 9%，因此 NQ 下降 % 在 10% 以內無法與 0 區分。報告方式：

- NQ 與 probe 的 F1 變化改報「逐題配對的 bootstrap 95% 信賴區間」（`nq_f1_delta_ci`、`triviaqa_f1_delta_ci`，
  單位為 F1 點，負值表示變差）。區間不含 0 才算可偵測的變化。
- GSM8K NLL 增量（500 題、每題多個 token，雜訊小得多）是主要的遺忘指標；同增益比較表同時給 NQ 下降與 NLL 增量。
- 需要逐題資料，因此寫入前快取格式升為 version 3；舊的 run 沒有信賴區間。

**第五種方法 `backbone_ft`**（診斷，不參與門檻）：只訓練骨幹、記憶分支凍結。full FT 同時訓練骨幹與分支，
`full_ft` 的成績要靠 `backbone_ft`（骨幹）與 `memory_adam`（分支）才能分解出來源。

**與 Meta 設定的差異**（寫論文時要列出）：事實沒有做改寫擴增；每批多筆事實而非一筆；
記憶池 65536 slot 而非 1M；專家形式是 PEER 而非純 value；LoRA 與 full FT 的參數量沒有對齊。
預設超參沒有實測依據，學習率必須掃描。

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
