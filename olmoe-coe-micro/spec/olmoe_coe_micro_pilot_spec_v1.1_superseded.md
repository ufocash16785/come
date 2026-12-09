# OLMoE-1B-7B 無損切片微專家 ＋ CoE 接力測試規格書（4090 單卡 Pilot Spec v1.1）

本規格書用於在 **單張 RTX 4090（24GB VRAM）** 上，針對開源細粒度 MoE 模型
**[allenai/OLMoE-1B-7B-0125](https://huggingface.co/allenai/OLMoE-1B-7B-0125)**（16 層、
每層 64 專家、`intermediate_size=1024`、`hidden_size=2048`、Top-8）執行局部微創實驗，
驗證「**現成專家無損切片為 Micro-Experts ＋ CoE 接力**」的數值穩定性、表達力增益與
持續學習表現。

實作目錄：`~/projects/olmoe-coe-micro/`（`vendor/verify_olmoe_lossless_split.py` 為
Cash 上傳原檔，md5 `1a36432dd75ee85d5af4a3a98f788750`，未修改）。

---

## 0. 版本變更記錄

### v1.0 → v1.1（2026-12-08，實測後修訂）

1. **作廢 v1.0 Gate 0 的 `1e-3` 門檻：屬於規格誤設。** v1.0 要求 fp32 累加後 L8
   `max_abs_diff` 降到 `1e-3 ~ 1e-4` 量級，但 1 bf16 ULP 在 `|out|max = 3.078` 處是
   `1.5625e-02` —— **門檻本身比 bf16 的量化間隔小一個數量級以上**，任何實作都不可能達成。
   實測把所有中間乘積（gate/up 投影、`silu`、`up` 乘積、down 投影、跨專家加權求和、
   router 線性）全部升 fp32，L8 數字一格不動（附錄 A）。
2. **Gate 0 改為三段**：fp32 數學等價（`rel_err < 1e-5`）、bf16 切片前向
   （`L8 max <= 2 ULP`）、功能等價（25k tokens 上 `|ΔPPL| <= 0.02` 且相對 < 0.2%）。
   三段已全部通過（附錄 B）。
3. **精度規範改為「bf16 微專家計算 ＋ fp32 路由」**：省 1.4 GB VRAM（17.5 → 16.1 GB），
   且實測優於純 bf16 與全 fp32 兩種極端（PPL 差 0.0007 vs 0.0038；L8 絕對差
   1.56e-02 vs 4.69e-02）。
4. **新增 §1.3 token 切塊規範**（mandatory）：per-token gather 的 VRAM 隨 token 數線性爆炸，
   長序列不切塊無法執行。
5. Stage 1 流程不變，但 `lossless_group` 基準固定為 `bf16_fp32router`。
6. **驗證語料明確化**：`Salesforce/wikitext` `wikitext-2-raw-v1:test`，取**無 shuffle 的前綴**
   50 × 512 = 25,600 tokens（25,550 個計分 token）。（FineWeb-Edu 本地無快取，未使用。）

---

## 1. 數值與硬體規範（Mandatory Precision & VRAM Rules）

### 1.1 微專家層精度邊界（v1.1）

1. **骨幹與層外介面**：非目標層（其餘 15 層）與輸入/輸出介面維持 `torch.bfloat16`，
   基底權重顯存 ~13.99 GB（實測 baseline 峰值 13,987 MB）。
2. **路由（fp32）**：`router_logits = F.linear(x.float(), router_w.float())`，
   `softmax(..., dtype=torch.float32)`、`topk` 於 fp32 完成；選中權重最後才轉 bf16。
3. **專家計算（bf16）**：gather 微專家權重後以 bf16 `einsum` 計算 SwiGLU；
   cuBLAS bf16 GEMM 內部本身以 fp32 累加。
4. **出層**：僅在回傳給下一個 Transformer Block 前轉回 `bfloat16`。
5. **fp32 全累加版本保留為「診斷對照組」**，不得作為 Stage 1 的部署設定：
   實測其 L8 殘差與 bf16 相同（1 ULP），exact% 反而更低（29.31 vs 35.62），且多耗 1.4 GB。

### 1.2 4090（24GB）記憶體預算（實測值）

| 設定 | 峰值 VRAM | 備註 |
|---|---|---|
| 原版 OLMoE（16 層 bf16） | 13,987 MB | 基準 |
| 切片 + bf16 專家計算 + fp32 路由 | 16,115 MB | **Stage 1 採用** |
| 切片 + 全 fp32 層內計算 | 17,535 MB | 對照組，+1.42 GB |

- 24 GB 卡餘裕：Stage 0 推論約 7.9 GB；Stage 1 需訓練（單層 64 專家 ≈ 402M 參數），
  必須搭配 8-bit Adam / gradient checkpointing，**此項尚未實測，列入 Stage 1 開跑前的預檢**。

### 1.3 Token 切塊規範（mandatory）

微專家層以 `micro_gate[micro_idx]` 方式 gather，單一 token 需
`K×S × d_micro × H × 2 B = 8×16×64×2048×2 = 33.6 MB`（K=Top-8, S=16, d_micro=64, H=2048），
三個張量（gate/up/down）共 ~100 MB/token。
⇒ 512-token 序列一次展開需 ~51 GB，**不可行**。

實作要求：在微專家層內以 `--chunk`（預設 32 tokens，實測峰值 16.1 GB）分段計算後
`torch.cat`。切塊在數學上完全透明（路由與 SwiGLU 皆為 per-token 運算），
但**必須寫進 Stage 1 的資料管線**，否則第一批 512-token 序列就會 OOM。

---

## 2. 可調變數定義（Tunable Variables）

| 變數名稱 | 符號 | 預設值 | 掃描範圍 | 說明 |
|---|---|---|---|---|
| `model_id` | — | `allenai/OLMoE-1B-7B-0125` | — | 禁止 GGUF 量化檔 |
| `target_layer_indices` | — | `[8]` | `[8]`, `[4, 8, 12]` | 切片層號（4090 先單層） |
| `slices_per_expert` | $S$ | `16` | `16` (d=64, N=1024), `64` (d=16, N=4096) | 每顆原專家切分數 |
| `micro_precision` | — | `bf16_compute_fp32_router` | `bf16_compute_fp32_router`（鎖死）, `fp32_all`（僅診斷） | v1.1 新增 |
| `chunk_tokens` | — | `32` | `16`, `32`, `64` | 微專家層切塊大小（§1.3） |
| `chain_depth` | $C$ | `1`（Stage 0）／`2`（Stage 1） | `1`, `2` | 同層迭代接力步數 |
| `iso_compute_mode` | — | `true` | `true` | 每 token 活躍寬度 $= 8 \times 1024 = 8192$ |
| `routing_mode` | — | `lossless_group`（Stage 0）／`free_micro`（Stage 1） | `lossless_group`, `free_micro` | `lossless_group` = 鎖定原組選取 |
| `router_init_mode` | — | `coarse_broadcast` | `coarse_broadcast`, `random` | Step 1 Router 由原 64 專家 Router 廣播初始化 |
| `step2_residual_scale` | $\gamma_2$ | `0.1` | `0.0`, `0.1`, `1.0`, $1/\sqrt{C}$ | CoE 第 2 步初始縮放 |
| `load_balance_coef` | $\beta_{lb}$ | `0.01` | `0.0`, `0.01` | 輔助負載平衡損失 |

---

## 3. 分階段測試協議（Phased Test Protocol）

### Stage 0：無損性與功能等價驗證（已完成，約 5 分鐘含模型載入）

三支檢查，全部以 `layer_idx=8, S=16`（1,024 微專家、d_micro=64）執行：

| 檢查 | 判準 | 實測 | 結果 |
|---|---|---|---|
| **G0.a fp32 數學等價** | `rel_err < 1e-5` | `5.431e-07`（max_abs `1.669e-06`，router logits 差 `0.0`，16 tokens，同輸入同權重） | **PASS** |
| **G0.b bf16 切片前向** | `L8 max <= 2 ULP` | `0.25 ULP`（abs `1.5625e-02`，25,550 tokens） | **PASS** |
| **G0.c 功能等價（PPL）** | $\lvert PPL_{split} - PPL_{orig}\rvert \le 0.02$ 且相對 $<0.2\%$ | `8.758699` vs `8.758001`，$\Delta = +0.000698$（`+0.008%`） | **PASS** |

- G0.b/G0.c 的部署模式固定為 `bf16_compute_fp32_router`。
- G0.c 另附配對檢定：per-window mean NLL 差 `+7.97e-05`，bootstrap 95% CI
  `[-4.00e-04, +5.29e-04]`（跨 0 ⇒ 在 50 條序列上**偵測不到差異**）。
- Stage 0 原始（v1.0）五模式比較與失效機制見附錄 A、C。

**Stage 1 已解鎖。**

### Stage 1：微專家自由重組 vs. CoE 接力（~1–2 小時）

在通過 Gate 0 的第 8 層切片模型上，`routing_mode=free_micro`，以恢復語料
（FineWeb-Edu 混 GSM8K 子集，500–1,000 steps）比較：

1. **`Orig-OLMoE`**：原版第 8 層（64 專家 Top-8，C=1），同等步數與可訓練參數。
2. **`Micro-Flat (C=1)`**：1,024 微專家，單步 Top-128（等計算量）。
3. **`Micro-CoE (C=2)`**：1,024 微專家，2 步接力，每步 Top-64
   （Step 1 `coarse_broadcast` 初始化，Step 2 獨立 Router）。
4. **`Micro-Fine (C=2, S=64)`**（選做）：4,096 微專家（d=16），每步 Top-256。

- 指標：`val_ppl`、GSM8K、`expert_usage_pct`、`step1-step2 jaccard overlap`。
- **Gate 1**：`Micro-CoE (C=2)` 的 `val_ppl` 不輸 `Orig-OLMoE`（差 $\le 0.2$），
  且顯著優於 `Micro-Flat (C=1)`，且 `step1-step2 overlap < 0.70`。
- 開跑前預檢（v1.1 新增）：訓練期峰值 VRAM（8-bit Adam / checkpointing）、
  切塊下的 tokens/s、恢復語料的固定驗證切片。

### Stage 2：持續學習寫入與抗遺忘（通過 Gate 1 後）

沿用凍結資料協定（TriviaQA 新事實寫入 ＋ NQ／GSM8K 遺忘回測），比較
`Micro-CoE (C=2)` 局部寫入 vs 原版粗粒度專家微調 vs 全層微調。

---

## 4. 止損門檻（Kill Criteria）

- **Stage 0**：若 `rel_err >= 1e-5` ⇒ 切片的 reshape/permute 有實錯（非精度問題），立刻停。
  若 `L8 max > 2 ULP` ⇒ 先確認 router 是否已升 fp32、是否用了 `fp32_all`（會更糟）。
  若 `|ΔPPL| > 0.02` 或相對 `>= 0.2%` ⇒ 無損性不成立，不得進 Stage 1。
- **Stage 1**：若 `Micro-CoE (C=2)` 1,000 steps 後 `val_ppl` 仍比 `Orig-OLMoE` 差
  `> +0.5`，或 `expert_usage_pct < 50%`、`step1-step2 overlap > 0.85` ⇒ 立即停止放大到
  多層／A100，優先檢討 Step 2 初始化與 `load_balance_coef`。
- **精度類止損已耗盡（v1.1 註記）**：規格 v1.0 的「檢查是否還有中間乘積未升 fp32」
  已在附錄 A 逐項做完並排除，不得再用「再升一層精度」解釋 Stage 0 的殘差。

---

## 附錄 A：v1.0 Stage 0 五模式實測（證明 fp32 門檻不可達）

`stage0_gate.py`，L8、S=16、22-token pilot：

```
mode                        L8 max      ULPs  exact%   logit max  logit mean   argmax  argmax-x L9+ slot
bf16                    1.5625e-02      1.00   35.62  1.1123e+00  3.6837e-02    21/22     20/21    96.59%
fp32_weighted_sum       1.5625e-02      1.00   35.62  1.1123e+00  3.6729e-02    21/22     20/21    96.92%
fp32_down_proj          1.5625e-02      1.00   39.23  1.1279e+00  3.6042e-02    21/22     20/21    95.86%
fp32_layer（全 fp32）   1.5625e-02      1.00   29.31  1.9961e+00  4.6365e-02    20/22     20/21    94.56%
fp32_layer_router       1.5625e-02      1.00   27.43  1.0586e+00  3.8750e-02    21/22     21/21    96.43%
```

結論：五種精度配置的 L8 `max_abs_diff` **完全相同**（= 1 ULP），`1e-3` 門檻不可達。

## 附錄 B：v1.1 Gate 0 實測（WikiText-2 test, 50×512 = 25,600 tokens）

```
orig              PPL 8.758001                                    (7–19s)
bf16 router       PPL 8.761787  Δ+0.003787 (+0.0432%)  L8 0.75 ULP  abs 4.6875e-02
bf16 + fp32 router PPL 8.758699  Δ+0.000698 (+0.0080%)  L8 0.25 ULP  abs 1.5625e-02   ← 部署模式
G0.a fp32 等價     rel_err 5.431e-07   max_abs 1.669e-06   router logits 0.0
```

- 同一份程式重跑兩次，PPL 到小數六位完全相同（無隨機性；語料取前綴、不 shuffle）。
- ULP 歸一化採「全域最大幅值處的 1 ULP」；25k tokens 下全域 `|out|max` 比 22-token
  pilot 大，故 ULP 分母變粗，比較時請同時看絕對值（`bf16` 模式 4.69e-02 vs
  `bf16+fp32 router` 1.56e-02，**fp32 路由把絕對殘差壓到 1/3**）。

## 附錄 C：為什麼 bf16 下不可能 bit-exact（機制）

切片把原本 1024 維的縮減切成 16 段 64 維。在 fp32 下兩種順序差 `~1e-7`（附錄 B 的 G0.a），
而這個 fp32 級差異足以讓最後一次轉 bf16 時、約 2/3 的元素落在邊界兩側 → 差一步。
因此「無損」只能定義為 (i) fp32 數學等價、(ii) bf16 殘差 ≤ 1 ULP、(iii) 功能等價（PPL）。
任何要求 bf16 全等 argmax 或 `1e-3` 級殘差的判準，都會在第一階段被誤判為失敗。
