# OLMoE-1B-7B 無損切片微專家 ＋ CoE 接力測試規格書（4090 單卡 Pilot Spec v1.4）

> 來源：Cash 提供的 Gemini 共享稿（https://share.gemini.google/owARSWD6goIP）逐段轉錄，LaTeX 已重整為可讀形式；**§3.4 的結算數字是本次本地實測填入**（原文該節僅有判準，尚無結果）。
> 實作目錄：`~/projects/olmoe-coe-micro/`（`vendor/verify_olmoe_lossless_split.py` 原檔 md5 `1a36432dd75ee85d5af4a3a98f788750`）。

---

## 0. 版本變更記錄

### v1.3 → v1.4（2026-12-09：指標稽核 ＋ 選項 A ＋ v1.3 前置門檻 ＋ Stage 1b）

1. **納入 v1.2 Stage 1 實測與 `audit_metrics.py` 稽核**（附錄 D）：
   - 剔除 `GSM8K answer-NLL`：120 題稽核顯示 base model 的單 token 答案接近瞎猜（正解 `7.9602` vs 借來的錯解 `8.7423`，分離度僅 `0.7822` nats，每題平均 `1.1` token），跨組 `~1.0` nat 差異屬邊際分佈噪音。
   - 主指標鎖定 **WikiText-2 held-out PPL（逐窗配對 CI）**；任務指標改用本地快取的 **MMLU / ARC 選擇題 logprob**。
2. **鎖定 CoE 路由語意為選項 (A)**：Step $t \ge 2$ 的 Router 接收殘差狀態 $h^{(t-1)}$（例如 `h1`），不是原始輸入 $x$，維持真正的序列接力
   $$h^{(t)} = h^{(t-1)} + \gamma_t \cdot \text{step}_t\!\left(h^{(t-1)}\right)$$
   - 因此 `step 0` 的 `mean_step2_covered_by_step1` 實測 `0.23–0.26`（隨機期望 `0.0625` 的約 4 倍）屬**正常**，不再要求 init 時 $\approx 1.0$。
3. **明定 v1.3 前置完成標準**：`micro_coe_v13` 跑完 500 steps 並通過與 `micro_flat @ 500`（`8.0977`）的配對檢定，才可解鎖 Stage 1b；否則觸發止損。
4. **整併 Stage 1b `Micro-CoE-Decay`**：繼承 $K_1 = 128 \to K_2 = 64 \to K_3 = 32 \to \dots$（下限 $K_{\min}$）的逐輪砍半名額。

### v1.1 → v1.2（2026-12-08）

- Stage 0 三段基線全過（`G0.a rel_err=5.431e-07`、`G0.b 0.25 ULP`、`G0.c ΔPPL=+0.000698`），定案 `bf16_compute_fp32_router` 與 §1.3 `chunk_tokens` 規範。

---

## 1. 數值與硬體規範

### 1.1 微專家層精度邊界（`bf16_compute_fp32_router`）

1. 骨幹與層外介面維持 `torch.bfloat16`；基底權重 ~13.99 GB（推論峰值 `13,987 MB`）。
2. 路由 fp32：`router_logits = F.linear(x.float(), router_w.float())`，`softmax(..., dtype=torch.float32)`、`topk` 於 fp32；選中權重最後才轉 bf16。
3. 專家計算 bf16：gather 後以 bf16 `einsum` 算 SwiGLU（cuBLAS bf16 GEMM 內部 fp32 累加）。
4. 出層轉回 bf16；訓練採 `8-bit Adam`。
5. `fp32_all` 僅保留為診斷對照組，不得作為部署設定。

### 1.2 4090（24 GB）記憶體預算與訓練設定（實測）

| 設定 | 峰值 VRAM | 備註 |
|---|---|---|
| 原版 OLMoE（16 層 bf16） | `13,987 MB` 推論 / `15.5 GB` 訓練 | `orig` 22.6 min / 1,000 steps |
| 切片 + bf16 專家 + fp32 路由（推論） | `16,115 MB` | `chunk_tokens=32` |
| 切片訓練（`micro_flat` / `micro_coe` / `v13`） | `17.1 GB` | `--chunk 8 --batch 4 --seq-len 512 --grad-checkpointing`（93–95 min / 1,000 steps；v13 8.5 s/step） |

- **Standing caveat（參數化差異）**：`orig` 微調 64 個預訓練專家（403M）；micro 組以全新的 1024-way router 微調 1,024 個切片（407M）。參數量相近但參數化不同。

### 1.3 Token 切塊規範（mandatory）

gather 需 ~100 MB/token（512 tokens 一次展開約 51 GB，必爆）。**推論預設 `chunk_tokens=32`；訓練實測 `--chunk 8`。** K=128（`micro_flat` / v13 step 1）在 chunk 16 下 backward 會以 `CUDA driver error: unknown error` 崩潰。

---

## 2. 可調變數定義

| 變數 | 符號 | 預設 | 掃描範圍 | 說明 |
|---|---|---|---|---|
| `model_id` | — | `allenai/OLMoE-1B-7B-0125` | — | 禁 GGUF |
| `target_layer_indices` | — | `[8]` | `[8]`, `[4,8,12]` | 切片層 |
| `slices_per_expert` | $S$ | `16` | `16` (d=64, N=1024), `64` (d=16, N=4096) | 每專家切分數 |
| `micro_precision` | — | `bf16_compute_fp32_router` | 鎖死 | 層內精度 |
| `chunk_tokens` | — | `32` 推論 / `8` 訓練 | `8`, `16`, `32` | 切塊 |
| `chain_depth` | $C$ | `2`（v1.3） | `1`, `2`, `3`, `4` | 接力步數（3/4 屬 Stage 1b） |
| `coe_step_input` | — | `residual_h`（選項 A） | 鎖死 | Step $t\ge2$ 接 $h^{(t-1)}$ |
| `top_k_schedule` | — | `micro_coe_v13` (`[128, 64]`) | `micro_coe_v13`, `halving_decay` | `halving_decay`: $K_t=\max(K_{\min},\lfloor K_1/2^{t-1}\rfloor)$ |
| `k_min` | $K_{\min}$ | `16` | `16`, `32` | 砍半下限 |
| `routing_mode` | — | `free_micro` | `lossless_group`, `free_micro` | `free_micro` 起點 `val_ppl=9.5457` |
| `router_init_mode` | — | `step1_exact_copy` | `step1_exact_copy` | Step $t\ge2$ Router 無雜訊複製 Step 1 |
| `step_residual_scale` | $\gamma_t$ | `0.0 (learnable)` | `0.0 (learnable)` | $\gamma_{t\ge2}$ 可學習、初值 0 |
| `load_balance_coef` | $\beta_{lb}$ | `0.01` | `0.0`, `0.01` | 輔助負載平衡 |

---

## 3. 分階段測試協議

### Stage 0：無損性與功能等價（已完成，PASS）

| 檢查 | 判準 | 實測 | 結果 |
|---|---|---|---|
| G0.a fp32 數學等價 | `rel_err < 1e-5` | `5.431e-07`（router logits 差 `0.0`） | PASS |
| G0.b bf16 切片前向 | `L8 max ≤ 2 ULP` | `0.25 ULP`（abs `1.5625e-02`，25,550 tokens） | PASS |
| G0.c 功能等價（PPL） | $\lvert\Delta PPL\rvert \le 0.02$ | `8.758699` vs `8.758001`（`+0.000698`，CI 跨 0） | PASS |

### Stage 1a（v1.3 前置實驗）：可學習第 2 步接力是否有效

```
python3 -u stage1_train.py --arm micro_coe_v13 --steps 500 --chunk 8 \
    --batch 4 --seq-len 512 --grad-checkpointing
```

實作規格（選項 A 定案）：
1. $\gamma_2$ 可學習、初值 `0`（起跑 `val_ppl = 9.5457`，與 `micro_flat` 同一起跑線）。
2. Step 1 維持 `top_k=128`；Step 2 Router 無雜訊複製 Step 1、`top_k=64`，輸入為殘差狀態 `h1`。
3. 記錄 `val_ppl`、$\gamma_2$ 軌跡、`jaccard_overlap`、`mean_step2_covered_by_step1`（step 0 基線 `0.23–0.26`，隨機期望 `0.0625`）。

**Gate 1-v13（解鎖 Stage 1b 的必要條件）**
1. 跑完 500 steps 並完成 WikiText-2 逐窗配對評估（對比 `micro_flat @ 500 = 8.0977`），連同 `audit_metrics.py` 結果 commit 進 v6。
2. `micro_coe_v13` 的 `val_ppl` 必須**顯著優於** `micro_flat @ 500`（逐窗配對 NLL 的 95% CI 全在 0 之下），且 $\lvert\gamma_2\rvert > 0.01$、`mean_step2_covered_by_step1 > 0.12` 且未鎖死。
3. 任務指標（選跑）：本地快取 MMLU / ARC logprob（**禁用 GSM8K answer-NLL**）。

### 3.4 本次結算（2026-12-09，本地實測填入）

```
arm                steps  val_ppl   Δ        gamma2      containment  jaccard
micro_flat @500    500    8.0977    —         —            —            —
micro_coe_v13      500    8.3271    —         +0.0100      0.2609       0.1054
orig @500          500    7.5623    —         —            —            —
```

- **c1 FAIL**：`v13 (8.3271)` 比 `flat@500 (8.0977)` **差 +0.2294**；連用對 v13 最有利的比較對象 `flat@1000 (8.0553)` 也差 `+0.2718`，逐窗配對 `mean NLL Δ = +0.03318`、`CI95 [+0.02873, +0.03795]`（**全在 0 之上**，即顯著更差）。
- **c2 PASS（勉強）**：$\lvert\gamma_2\rvert = 0.0100$，剛過 0.01 → 第二步確實有梯度、但只學到 1% 的縮放。
- **c3 PASS**：`containment 0.2609 > 0.12`；jaccard `0.0935 → 0.1054`，兩步仍近乎無關。
- **Gate 1-v13 判定：FAIL** → 依 §4 觸發止損：**不啟動 Stage 1b `Micro-CoE-Decay`、不放大到 A100 多層**。

### Stage 1b：`Micro-CoE-Decay`（**未啟動**，Gate 1-v13 未過）

選取規則繼承 v1.3（$\gamma_t=0$ 可學習、複製 Router、選項 A），每輪皆從全部 1,024 個微專家自由挑選，名額逐輪砍半並維持下限：
$$K_t=\max\left(K_{\min},\ \left\lfloor K_1/2^{\,t-1}\right\rfloor\right)$$
掃描 `C=3`（`[128, 64, 32]`）與 `C=4`（`[128, 64, 32, 16]`），$K_{\min}\in\{16,32\}$，與 `micro_coe_v13` 比較多輪接力的邊際增益與 `tokens/s`／VRAM 成本。

### Stage 2：持續學習寫入與抗遺忘（未啟動）

凍結資料協定（TriviaQA 寫入 ＋ NQ／MMLU／ARC 遺忘回測），比較最佳 CoE 架構 vs `orig` 粗粒度專家微調 vs 全層微調。

---

## 4. 止損門檻（Kill Criteria）

- **Stage 0**：已全部通過。
- **v1.2 Stage 1（已觸發）**：`micro_coe (8.0987)` 輸 `orig (7.5246)` 達 `+0.574`，且顯著輸 `micro_flat (+0.0434, CI 全正)` → v1.2 配置淘汰。
- **v1.3 前置止損（本次已觸發）**：`micro_coe_v13 @ 500` 無法顯著擊敗 `micro_flat @ 500`（實測反向差 `+0.2294`）→ **立即停止 Stage 1b 與 A100 多層擴展；正式對「單層硬切 1,024 切片 + 自由路由」止損**，轉向保留 64 個預訓練粗專家的替代方案（`Orig-OLMoE` ＋ CoE，或外掛微專家殘差）。

---

## 附錄 A–C：Stage 0 精簡紀錄

- **A（v1.0 五模式）**：`bf16`、`fp32_weighted_sum`、`fp32_down_proj`、`fp32_layer`、`fp32_layer_router` 的 L8 `max_abs_diff` 全為 `1.5625e-02`（1 ULP）→ `1e-3` 門檻物理不可達。
- **B（25k tokens）**：`orig 8.758001` vs `bf16 + fp32 router 8.758699`（`+0.000698`，`0.25 ULP`）。
- **C（機制）**：浮點加法不具結合律，16 段 64 維 vs 1 段 1,024 維在 fp32 差 `~1e-7`，轉 bf16 時於捨入邊界差 1 ULP。

## 附錄 D：v1.2 Stage 1 實測（1,000 steps）與稽核

```
arm          start    final     Δ        eval 250/500/750        peak    time
orig         8.7580   7.5246   −1.2334   7.7623/7.5623/7.5240    15.5GB  22.6m
micro_flat   9.5457   8.0553   −1.4904   8.3727/8.0977/8.0587    17.1GB  93.2m
micro_coe    9.5690   8.0987   −1.4703   8.3814/8.1341/8.1029    17.1GB  94.9m
```

- **Gate 1**：`c1 FAIL`（`8.0987` vs `7.5246`，`+0.574 > 0.2`）、`c2 FAIL`（CoE 對 Flat 逐窗 `Δ = +0.00537`，`CI95 [+0.00389, +0.00688]`）。
- **`audit_metrics.py`**：
  1. GSM8K 管道無誤（一般文字 pooled NLL `1.7380 nats` / PPL `5.69`，與模型 val PPL 同量級），但每題僅 `1.1` token，正解 `7.9602` vs 錯解 `8.7423` 僅差 `0.7822` nats → 已剔除。
  2. `router2 == router1` 為 `True`；同輸入 `x` 下 containment `1.0000`、jaccard `0.5000`（指標定義正確）；實測 `0.2322–0.2559` 係因 Step 2 接收 `h1`，為隨機期望 `0.0625` 的約 4 倍。
