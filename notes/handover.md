# CoME 交接文件

| 項目 | 內容 |
|---|---|
| 專案 | CoME（Chain of Micro Experts） |
| repo | `github.com/ufocash16785/come`（main） |
| 文件日期 | 2026-12-01（內容對應到 commit `8caa0c7` 之後的一筆文件更新，測試 56 個通過；換機接手請先讀 §13） |
| 取代 | 先前的 `coe_peer_poc_spec` v1.2 與 `coe_peer_v2_dynamic_spec` v2.0 的實驗設計；兩份 spec 中**仍在使用**的參數定義已併入本文，已淘汰的部分見 §11 |
| 搭配文件 | `spec/come_spec_v3.md`（實驗規格，規範性）；本文（交接、定義、狀態、已知問題） |

**證據等級**：本文把「已實測」「單元測試／dry-run 驗證」「推論」分開標示。實測數字來自 4090 機器（寶兒姐）的回報，整理者沒有看過原始 `results/runs.jsonl`，引用進論文前請回頭核對。

---

## 0. 先讀這裡（一分鐘版）

**在做什麼**：在凍結的預訓練 Qwen2.5-0.5B 的第 12 層，並聯掛載一個零初始化的「動態 PEER 記憶分支」（65536 個單神經元微專家），研究持續寫入新事實時，記憶型更新能否比 full FT、LoRA 更好地「學得進去又不忘舊的」。

**目前走到哪**：階段 1、2 過關；階段 3（三個 baseline）已跑完首輪；階段 4（動態 Bank）**尚未開始，且有前置阻礙**。

**三個最重要的事實**：

1. full FT 在低學習率（≤ 1e-6）學得最多（+23.8 F1）、遺忘近乎測不到；LoRA 上限約 +3.6；**靜態 sparse memory 在任何學習率都學不進去**（最高 +0.27，在雜訊內）。
2. **記憶分支在事實流裡寫不進事實，目前最可能的原因是步長太小**：`memory_adam`（AdamW、全分支）在事實流中 lr 1e-4、1e-3 的增益都在雜訊內。`overfit_probe`（同一批 8 筆事實 100 步，lr 3e-4）顯示分支的訓練 loss 與評測提示下的 loss **都在降**，只是 100 步才降到 1.62，LoRA 40 步就到 0.03。所以讀出路徑是通的、位址漂移不是主因。**學習率掃描（§6 P3）已確認步長是主因**：探測下 lr 3e-3 能把 bare 壓到 0.002、未訓練事實的 loss 幾乎不動；1e-2 起會傷到。尚未驗證的是事實流（每題只有 4 步）裡是否也成立。**階段 4 仍不能開始。**
3. `add_bank` 原本有一個缺陷：新 Bank 掛載後永遠選不進 Top-k，因此不會被訓練。**已修**，改成「加法式」新 Bank（§2.7、§6 P1）。但加法式在結構上**沒有隔離**，等同常開的 adapter，H4 目前沒有機制可依靠（§6 P1b）；不建議直接在它上面蓋階段 4。

**接手後的前三件事**：

1. 在 4090 上跑 `overfit_probe.py` 的學習率掃描（§9），貼回每支的 loss 曲線、F1 與 `loss(ctrl)`。
2. 依 §9 的判讀表決定：有可用學習率就回事實流重跑 `memory_adam`；沒有就檢討分支的輸出尺度與掛載層。
3. 依 §6 P1b 決定成長 Bank 的設計（加法式沒有隔離），再把 `growth_controller` 從 dynamicn 移植進來。

---

## 1. 研究目標與假說（現行）

核心問題：持續學習時，把新知識只寫進極少數「微專家」，是否比全參數或低秩更新更能避免遺忘？

| 假說 | 內容 | 現況 |
|---|---|---|
| **H3**（核心） | 只更新「新知識相對高激活」的少數微專家，舊任務衰退遠低於 full FT 與 LoRA | **此協定下無法驗證**：靜態 sparse 學不進去；full FT 低學習率本身幾乎不忘，沒有可超越的空間（§7） |
| H4 | 總專家數相等時，「凍結基底 Bank + 動態追加新 Bank」的遺忘低於固定池稀疏覆寫 | 未開始；前置阻礙為 P3（記憶分支在此掛載點存不存得下事實）與 P1b（無路由隔離） |
| H5 | 新 Bank 用新資料查詢向量做子鍵播種，加上 `w_up=0`，可同時做到「第 0 步零衝擊」與「新知識能路由進新 Bank」 | 改成加法式後兩者都成立（恆等逐位元精確、立刻可訓練），但**不再有路由隔離**（§6 P1b）；子鍵播種是否有益未驗證 |
| H6 | 同邊長 Bank 打包成 3D 張量批次檢索，多 Bank 吞吐折損 ≤ 15% | 基底池的等價性有單元測試；吞吐未量測；**成長 Bank 未做批次檢索，H6 目前沒有測試對象**（§6 P12） |
| H1 | 固定活躍神經元數下，鏈長 C ≥ 2 在多跳推理上勝過 C = 1 | 降為消融項；**未做**。v1 當初在合成資料上無法判定 |
| H2 | 因果視窗路由（W > 1）改善消歧並提高相鄰 token 專家重用 | 程式保留（預設關閉）；**未做** |

---

## 2. 架構規格（現行）

### 2.1 單神經元微專家與 PEER 輸出

- 每個微專家 `i` 由一對向量組成：`u_i = w_down[i]`、`v_i = w_up[i]`，皆為 `R^d`。專家函數 `e_i(x) = σ(u_i·x)·v_i`，`σ` 為 sigmoid（實作用 `torch.sigmoid`）。
- 對每個 token，每個檢索 head 取 Top-k 個專家，分數 `s` 經 softmax 得權重。**實作的精確輸出**：

```
PEER(x) = (1/h) · Σ_{head=1..h} Σ_{j ∈ TopK_head} softmax(s_head)_j · σ(u_j·x) · v_j
```

  softmax 是對**單一 head 內的 k 個被選中專家**做的（多 Bank 時是跨 Bank 的全域 Top-k）。這個「共享一個 softmax」的性質是 §6 P1 的根源。
- 可選的共享密集專家（`n_shared_neurons > 0`）：`Linear(d→M) → GELU → Linear(M→d)`，加在 PEER 輸出上。現行預設 0（關閉），未使用。

### 2.2 Product Key 兩階段精確檢索

- 查詢 `q ∈ R^{h×d_q}` 切成前後兩半 `q1, q2`（各 `d_q/2`）。每個 Bank 有兩張子鍵表 `keys1, keys2 ∈ R^{[C, h, m, d_q/2]}`（C 為鏈步數，每步獨立）。
- 第一階段：`q1`、`q2` 各自與子鍵表做內積，各取 Top-`k_sub`（`k_sub = min(m, k)`）。第二階段：在 `k_sub²` 個候選（兩半分數相加）上取 Top-`k_sub`。專家編號 `i·m + j`，`m` 為子鍵數，`N = m²`。
- **精確性**：兩階段結果與對全部 `m²` 個專家做暴力 Top-k 完全相同（單元測試 `test_single_bank_product_key_matches_brute_force`）。
- 複雜度 `O((m + k²)·d_q)`，遠低於對 `N` 個專家逐一計分。

### 2.3 CoE 鏈（Chain-of-Experts）

同一層內做 `C` 步迭代檢索，每步用獨立的路由器（`router_sharing=independent`，各步有自己的 `query_proj`、`query_norm`、子鍵表）：

```
inner_residual = true :  x(t) = x(t-1) + γ_t · PEER_t(x(t-1)),   輸出 x(C)
inner_residual = false:  每步都以原始輸入 x(0) 檢索，Δ_t = γ_t·PEER_t(x(0))，輸出 x(0) + Σ Δ_t
```

- `γ_t`：`inv_sqrt_c` → `λ/√C`（預設 λ=1）；`none` → 1；`learnable` → 可學習參數，初始 `λ/√C`。
- `C=1` 退化為標準單次平行 PEER。
- **等計算量（iso-compute）**：固定每 token 總活躍神經元數 `D_act`，每步 `k = D_act / (C·h)`，須整除。現行預設 `D_act=32, h=4`，故 C=1 時 k=8，C=2 時 k=4。
- 並聯掛載使用的是 `forward_delta`（只回傳各步增量之和，不含輸入），見 §2.9。

### 2.4 因果多 Token 語境視窗（保留、預設關閉）

對位置 `p`，取過去 `W` 個 token 的因果平均 `x̄_p = mean(x_{max(1,p-W+1)..p})`，與當前 token 混合：

```
z_p = (1-α)·x_p + α·x̄_p ,     q = QueryNorm(W_q · z_p)
```

`W=1` 或 `α=0` 時嚴格退化為單 token 路由。實作在 `routing_utils.causal_window_mean`。現行預設 `W=1, α=0`，沒有任何實驗用過它。

### 2.5 動態平方和微專家池（Sum-of-Squares Bank pool）

總專家數 `N = Σ_b m_b²`（例：`64²+32²+32² = 6144`），打破單一網格只能是 `m²` 的限制，並允許執行期追加。Bank 分兩類：

- **基底池**：`cfg.bank_grid_sides` 給的初始 Bank。彼此競爭同一個全域 Top-k、共用一個 softmax（下述）。
- **成長 Bank**：之後由 `add_bank` 追加。**不與基底池競爭**，見 §2.7。

每個 Bank `b`：邊長 `m_b`、`w_down_b, w_up_b ∈ R^{m_b² × d}`、各鏈步獨立子鍵表 `keys1_b, keys2_b ∈ R^{[C,h,m_b,d_q/2]}`；基底池的 Bank 另有可學習分數偏置 `β_{t,b} ∈ R^{[C,h,1]}`（`bank_bias_mode=learnable`，用來平衡不同大小、不同成熟度的 Bank 的分數尺度），成長 Bank 沒有偏置。

- **基底池的兩層精確全域 Top-k**：(1) 各 Bank 內獨立做 Product Key 檢索，取 `k'_b = min(m_b, k)` 個候選；(2) 候選分數加上該 Bank 的偏置 `β`，跨 Bank 拼接後取全域 Top-k。因為全域前 k 名必然屬於各自 Bank 的前 k 名，結果與對全部基底專家暴力搜尋**完全等價**（單元測試 `test_sum_of_squares_global_topk_matches_brute_force`）。
- 全域專家編號 = 前面所有 Bank（基底池在前、成長 Bank 依追加順序在後）的專家數累加 + 該 Bank 內編號；路由計數與 `add_bank` 都依賴「既有編號永不改變」。
- 合法性：`Σ_b min(m_b, k) ≥ k`，確保候選總數夠取 k 個。

### 2.6 同尺寸分組向量化（Homogeneous Tile Batching）

把邊長相同的多個 Bank 的子鍵堆成 `[G, h, m, d_q/2]`，用一次 `einsum` 完成整組檢索，再做跨組全域歸併，避免逐 Bank 啟動 kernel。等價性已有單元測試（`test_homogeneous_batching_matches_naive_loop`）；**吞吐收益未在 4090 上量測**。`use_torch_compile` 在 v1 spec 有定義，**本專案未實作**。

### 2.7 `add_bank`：動態掛載成長 Bank（加法式）

呼叫 `layer.add_bank(m_new, calib_inputs, ...)` 時不改動既有 Bank 的張量與編號，依序做：

1. **子鍵播種**（`new_bank_key_init`）：用校準輸入（新知識批次）跑無梯度前向，收集各鏈步的查詢向量，前後兩半分別做 K-Means（群數 `m_new`）當作新 Bank 的子鍵初值，使不同 slot 服務不同的新資料查詢；`query_sample` 為抽樣；`random` 保留預設隨機初始化。
2. **輸出歸零**（`new_bank_v_init`）：`w_up` 初始化為 0（`zero`）或 `N(0,1e-4)`（`small_normal`），`w_down` 為標準常態。
3. **凍結**（`base_bank_freeze_on_grow=true`）：凍結該層全部既有參數（含各 Bank、query 投影、共享專家），只訓練新 Bank 的 `w_down, w_up, keys1, keys2`。

**成長 Bank 的檢索是加法式的**：每個成長 Bank 在每個鏈步、每個 head 各自取 Top-`grown_k`（`grown_bank_top_k`，預設等於 `top_k_per_step`）個 slot，用**自己的 softmax** 算權重，輸出直接加到基底池的輸出上：

```
PEER_t(x) = (1/h)·Σ_head [ Σ_{j∈基底池全域TopK} softmax_基底(s)_j·σ(u_j·x)·v_j
                         + Σ_{成長Bank g} Σ_{j∈TopK_g} softmax_g(s)_j·σ(u_j·x)·v_j ]
```

為什麼不讓成長 Bank 參與全域競爭（這是 v2 spec 的原設計，也是本專案最初的實作）：所有被選中的專家共用一個 softmax，成長 Bank 只要搶到一個名額，即使 `w_up=0`（自身輸出為零）也會讓其他名額的權重被重新歸一化，舊輸入的輸出就變了。為了守住「掛載前後對舊輸入輸出不變」，當時把偏置校準成 worst-case 下限，保證新 Bank 在校準批次的每個位置都排不進 Top-k；而沒被選中的專家沒有梯度，偏置也沒有梯度，所以新 Bank **永遠無法被訓練**。這個缺陷已用合成資料驗證（經校準後新 Bank 被選中比例為 0.000，無校準為 0.14–0.33），並因此改成加法式。

加法式的性質：

- **掛載時恆等是逐位元精確的**（`w_up=0` 的貢獻恰為 0，基底池的 Top-k 與 softmax 完全不受影響），與校準方式無關，單元測試涵蓋（含 eval／train 兩種模式）。
- **成長 Bank 立刻可訓練**：每個 token 都會選中它的 slot，`w_up` 一開始就有梯度。
- **代價（重要）**：成長 Bank **對每個 token 都有回應**，結構上沒有隔離；活躍 slot、記憶體與輸出尺度都隨成長 Bank 數線性增加；`bank_bias` 對成長 Bank 無意義，故不建立。詳見 §6 P1b。
- 成長 Bank 逐個迴圈檢索，不做同尺寸分組向量化（§6 P12）。
- 存取：含成長 Bank 的快照可還原進新掛載的層（§6 P10）。

**與 v2 spec 的其他差異**：K-Means 是簡化版（隨機取點初始化、5 次迭代、以**內積**而非歐氏距離指派；token 數少於群數時改為有放回抽樣），不是 Mini-Batch K-Means。spec 的「Bias 軟啟動」步驟已移除。

### 2.8 成長觸發（Growth Triggers）

| 策略 | 行為 |
|---|---|
| `static_sum` | 不成長，僅測試靜態平方和與向量化 |
| `scheduled_append` | 每 `grow_every_n_batches` 個批次追加一個邊長 `growth_tile_side` 的 Bank |
| `surprise_triggered` | 新批次在既有 Bank 上的平均 Top-1 路由分數低於歷史第 `surprise_quantile` 百分位，或新舊激活衝突率超過 `conflict_threshold`，才追加；否則退回稀疏微調 |

上限由 `max_banks`、`max_total_experts` 限制。**此邏輯在 dynamicn repo 的 `src/growth_controller.py`，尚未移植到 come**。dynamicn 版本的簡化：驚訝度探針用的是 embedding 層代理（非真實隱狀態）、衝突率定義簡化、每層分別記錄歷史（以 `id(layer)` 為鍵）。階段 4 要重新檢視。

### 2.9 並聯掛載（v3 的核心設計）

不替換原 FFN，而是並聯：

```
h_out = FFN_orig(h) + Δ_mem(h),      Δ_mem(h) = Σ_t γ_t · PEER_t(…)   （forward_delta）
```

- 所有 Bank 的 `w_up` 零初始化 → 掛載瞬間 `Δ_mem ≡ 0`，模型與原模型**逐位元相同**（單元測試與 4090 實跑皆確認 logits 最大差為 0，train 與 eval 模式都成立）。
- 分支固定用 float32 運算：輸入由骨幹 dtype 轉入，輸出轉回，避免 bf16 參數更新的精度問題。
- 整個骨幹凍結，只有分支可訓練。可用 `set_memory_enabled(False)` 關閉分支，輸出回到原模型（單元測試覆蓋）。
- 掛載點：Qwen2.5-0.5B（24 層、hidden 896）的第 12 層，單一 Bank `[256]`（65536 專家），C=1、h=4、k=8，`query_dim=256`、query norm 用 BatchNorm。分支參數約 **118.6M**：`w_down + w_up = 2×65536×896 = 117.4M`、query 投影 0.92M、子鍵 0.26M。
- 儲存：checkpoint 只存分支權重與每 slot 背景存取次數，不重存骨幹。
- **階段 3 更新時分支一律用 eval 模式**（BatchNorm 固定統計量），否則舊輸入的路由會漂移；階段 2 暖身訓練時用 train 模式，結束後切回 eval。

### 2.10 靜態稀疏記憶更新（baseline，依 arXiv 2510.15103）

- 每批新事實：統計各 slot 在**非 padding token** 上的存取次數 → `tf = 該批存取佔比`；`idf = log((|B|+1)/(df+1))`，`df` 為 200 個背景批次中存取過該 slot 的批次數；取 `tf·idf` 最高的 `top_t`（預設 500）個、且該批實際存取過的 slot。
- 只更新被選中 slot 的 `w_up`、`w_down`：其餘 slot 的梯度歸零；key、bias、query 投影全部凍結。用**無動量 SGD**，確保沒被選中的 slot 真的不動（測試覆蓋）。
- 每批事實的 slot 在第一次 forward 後決定一次，之後的更新步沿用。

---

## 3. 參數定義表（現行）

下表「現行預設」取自 `src/config.py`；「規格原定範圍」為 v1.2 / v2.0 spec 的建議掃描範圍，**實際大多沒掃**。所有欄位都可用 `--override key=value` 覆寫。`Config` 在建立時會做型別轉換與檢查（PyYAML 會把不含小數點的 `1e-6` 讀成字串，已處理）。

### 3.1 骨幹與掛載

| 變數 | 符號 | 現行預設 | 說明 |
|---|---|---|---|
| `backbone_name` | — | `Qwen/Qwen2.5-0.5B` | 階段 1 的 NQ F1 < 5 時換 `Qwen2.5-1.5B`（`configs/qwen15b_4090.yaml`，掛第 14 層） |
| `backbone_dtype` | — | `bfloat16` | CUDA 上的骨幹 dtype；CPU 一律 float32；**階段 3 腳本強制 float32** |
| `mount_layer_indices` | — | `[12]` | 並聯掛載的層；多層時每層一個獨立分支 |
| `d_model` | `d` | 由骨幹填入 | Qwen2.5-0.5B 為 896 |

### 3.2 記憶分支

| 變數 | 符號 | 現行預設 | 規格原定範圍 | 說明與約束 |
|---|---|---|---|---|
| `bank_grid_sides` | `{m_b}` | `[256]` | `[64]`、`[64,32,32]`、`[64,32,32,32,32]` | 每個 `m_b ≥ 2`；`N = Σ m_b²` |
| `chain_depth` | `C` | `1` | `1, 2, 4` | 鏈步數；`C=2` 見 `qwen05b_4090_c2.yaml`（消融，未跑） |
| `total_active_neurons` | `D_act` | `32` | `64, 128, 256` | 須能被 `C·h` 整除；`k = D_act/(C·h)` |
| `n_retrieval_heads` | `h` | `4` | `4, 8, 16` | Product Key 檢索頭數 |
| `query_dim` | `d_q` | `256` | `64, 128, 256` | 偶數；每半 `d_q/2` |
| `query_norm_type` | — | `batchnorm` | `rmsnorm, batchnorm, layernorm` | 小 batch 時 batchnorm 統計量會抖動，更新階段分支固定 eval 模式 |
| `router_sharing` | — | `independent` | `independent, shared` | 各鏈步是否用獨立路由器 |
| `routing_window` / `window_fusion_alpha` | `W` / `α` | `1` / `0.0` | `1,4,8,16` / `0,0.25,0.5` | 因果視窗，預設關閉 |
| `inner_residual` | — | `true` | `true, false` | §2.3 |
| `residual_scale_mode` / `residual_lambda` | `γ_t` / `λ` | `inv_sqrt_c` / `1.0` | `inv_sqrt_c, none, learnable` | §2.3 |
| `n_shared_neurons` | `M` | `0` | `0, 32, 64` | 共享密集專家寬度，未使用 |
| `bank_bias_mode` | `β` | `learnable` | `learnable, none` | **基底池** Bank 的可學習分數偏置；成長 Bank 不使用 |
| `use_homogeneous_batching` | — | `true` | `true, false` | §2.6 |
| `use_activation_checkpointing` | — | `false` | — | 單層掛載不需要；多層或大 batch 才開 |

### 3.3 Bank 成長（階段 4 才會用到）

| 變數 | 符號 | 現行預設 | 規格原定範圍 | 說明 |
|---|---|---|---|---|
| `max_total_experts` | `N_max` | `65536` | `16384, 32768, 65536` | 單層專家數硬上限（基底池與成長 Bank 合計）；超過須 `allow_large_memory: true` |
| `max_banks` | `B_max` | `12` | `8, 12` | Bank 數上限 |
| `new_bank_key_init` | — | `query_kmeans` | `query_kmeans, query_sample, random` | §2.7 第 1 步 |
| `new_bank_v_init` | — | `zero` | `zero, small_normal` | §2.7 第 2 步 |
| `grown_bank_top_k` | `k_g` | `None`（= `top_k_per_step`） | — | 每個成長 Bank 每步每 head 取的 slot 數；新增，v2 spec 沒有 |
| `base_bank_freeze_on_grow` | — | `true` | `true, false` | §2.7 第 4 步 |
| *（未移植）* `growth_policy`、`growth_tile_side`、`grow_every_n_batches`、`surprise_quantile`、`conflict_threshold` | — | — | 見 §2.8 | 僅存在於 dynamicn repo |

### 3.4 資料與評測

| 變數 | 現行預設 | 說明 |
|---|---|---|
| `data_dir`、`data_seed` | `data`、`20261201` | 固定資料協定（§4） |
| `n_fewshot` | `5` | QA 提示的範例數 |
| `max_new_tokens` | `16` | QA 貪婪解碼上限 |
| `eval_batch_size` | `16`（yaml 設 64） | 生成評測批次 |
| `eval_limit` | `None` | 每個資料集取前 N 筆（`None` = 全部） |
| `eval_limit_intermediate` | `200` | 階段 3 中途量測點的子集大小；寫入前與最終點用完整資料集 |

### 3.5 階段 2 暖身

| 變數 | 現行預設 | 說明 |
|---|---|---|
| `seq_len`、`micro_batch_size`、`grad_accum_steps` | `512`、`8`、`2` | 每步 8192 token |
| `warmup_steps`、`warmup_lr` | `3000`、`1e-3` | AdamW，cosine，`lr_warmup_ratio=0.05` |
| `weight_decay`、`clip_grad` | `0.0`、`1.0` | |
| `log_interval`、`val_batches` | `200`、`16` | 每 200 步評估背景 val loss 與路由 |

### 3.6 階段 3 更新超參

| 變數 | 現行預設 | 說明 |
|---|---|---|
| `fact_batch_size`、`update_steps_per_batch` | `8`、`4` | 1000 筆 → 125 批 × 4 步 = 500 步 |
| `update_lr_full_ft` | `1e-5`（**健康工作點 1e-6**） | AdamW，骨幹 + 分支 |
| `update_lr_lora` | `1e-4`（最佳點） | AdamW；`lora_rank=16`、`lora_alpha=32`、目標 `q_proj, v_proj` |
| `update_lr_sparse` | `2.0` | SGD；`sparse_top_t=500`、`tfidf_background_batches=200` |
| `update_lr_memory_adam` | `3e-4` | 診斷：只訓練分支，AdamW |
| `memory_adam_scope` | `all` | `all`：分支全部參數（key 與 query 投影會動，已寫入事實的位址會漂移）；`values`：只訓練 `w_up`、`w_down` |
| `update_lr_backbone_ft` | `1e-6` | 診斷：只訓練骨幹，分支凍結 |
| `eval_every_facts` | `250` | 中途量測間隔 |

### 3.7 門檻

| 變數 | 現行預設 | 說明 |
|---|---|---|
| `gate_min_nq_f1` | `5.0` | 階段 1：NQ F1 ≥ 5，否則換更大骨幹 |
| `gate_max_nq_f1_drop` | `1.0` | 階段 2b：NQ F1 下降 ≤ 1 個**點**（絕對值） |
| `gate_min_effective_slots_pct` | `5.0` | 階段 2b：`exp(熵)/N` ≥ 5% |
| `gate_max_top1pct_share` | `50.0` | 階段 2b：最忙 1% slot 佔存取 ≤ 50% |

### 3.8 合法性斷言（`Config.validate()`）

- 列舉欄位須在允許集合內；`mount_layer_indices` 非空且不重複；`query_dim` 為偶數。
- `bank_grid_sides` 非空、每項 ≥ 2、Bank 數 ≤ `max_banks`。
- `Σ m_b² ≤ min(max_total_experts, 65536)`；`allow_large_memory: true` 才能超過 65536（雲端用）。
- `D_act % (C·h) == 0`，且 `k ≥ 1`，且 `Σ min(m_b, k) ≥ k`。
- 4090 的 65536 上限來源：v1 估算 4 層 `N=262144` 時參數 1.07B，加 fp32 AdamW 狀態需 13–17 GB，且小語料易出現死專家。現行單層掛載已遠低於此，上限保留作防呆。

---

## 4. 固定資料協定

由 `scripts/prepare_data.py` **只跑一次**凍結成 `data/*.jsonl` 與 `data/manifest.json`（每檔 sha256）。之後任何檔案被改動，腳本會拒絕執行。`manifest.json` 已進版控。已在 4090 實跑通過。

| 檔案 | 來源 | 筆數 | 用途 |
|---|---|---|---|
| `triviaqa_new` | TriviaQA `rc.nocontext` validation | 1000 | 階段 3 起的新事實流 |
| `triviaqa_probe` | 同上，不重疊 | 500 | 未寫入的對照（「probe」） |
| `nq_heldout` | NQ-open validation | 1000 | 主要遺忘回測 |
| `gsm8k_heldout` | GSM8K main test | 500 | 第二遺忘指標（NLL） |
| `fewshot` | NQ-open train | 5 | QA 提示範例 |
| `background_train` / `background_val` | DCLM-baseline 串流前段 | 20000 / 500 | 暖身、背景存取頻率、背景 val loss |

抽樣種子 `data_seed=20261201`。

**量測定義**：

- **QA（NQ、TriviaQA）**：5-shot 閉卷，貪婪解碼，`max_new_tokens=16`，遇換行或 eos 即停；答案取第一行；SQuAD 式正規化（小寫、去標點與冠詞）後算 F1，對所有別名取最大值。以百分比表示。
- **GSM8K**：提示 `Question: …\nAnswer:` 後接參考解答，計算解答 token 的平均 NLL。
- **背景 loss**：固定的背景批次上的 next-token cross-entropy。
- **寫入新事實**：格式 `Q: {問題}\nA: {答案}\n`，loss 只算答案 token，與評測提示結尾同形。
- **增益（gain）**：以相對「寫入前同一批題目」的 F1 差值報告，**基準不是 0**：未寫入前 `triviaqa_new` 的 F1 已約 24.94。中途點只量已寫入的事實（均勻取樣最多 200 筆），最終點量全部 1000 筆並另報依寫入順序四等分的增益。
- **配對信賴區間**：最終點對 NQ 與 probe 做逐題配對 bootstrap（2000 次），報 F1 變化的 95% 區間。
- **`stop%` 與 `tok=`**：答案在 token 上限內自行結束的比例，與平均實際生成 token 數。

**快取**：寫入前的量測只與 checkpoint、凍結資料、評測設定有關，存於 `results/before_cache_<hash>.json`（格式版本 3），所有方法與學習率掃描共用；`--no-before-cache` 可強制重量。

---

## 5. 階段、門檻與事先訂定的決策規則

| 階段 | 內容 | 過關條件 | 狀態 |
|---|---|---|---|
| 1 基準 | 原模型的 NQ、TriviaQA、GSM8K | NQ F1 ≥ 5 | **通過**（11.05） |
| 2a 掛載 | 並聯掛載後重測 | logits 最大差 = 0 且三項指標不變 | **通過** |
| 2b 暖身 | 背景語料暖身基底 Bank | 背景 val loss 不高於基準；路由未崩潰；NQ F1 降 ≤ 1 點 | **通過**（餘裕小，§7） |
| 3 baseline | full FT、LoRA、靜態 sparse memory | 見下 | 首輪跑完；**閘門未定** |
| 4 動態 Bank | 新事實寫入新 Bank，舊 Bank 凍結 | 同學習量下遺忘小於靜態 | **未開始** |
| 5 消融 | C=2、成長策略、bias 校準 | — | 未開始 |

**階段 2b 路由崩潰門檻**（取代 v1 的「slot 使用率 ≥ 50%」）：每個掛載層的有效 slot 比例（`exp(存取分佈的熵)/N`）≥ 5%，且最忙 1% slot 的存取佔比 ≤ 50%。slot 使用率只記錄、不當門檻——它是聯集，隨 token 數上升（實測 34.3% → 59.4%），且並聯分支裡沒用到的 slot 是空位，不是浪費。這兩條線是在看到實跑數字**之前**訂的，**不因結果調整**；沒過的處理是改 query norm 或加 load balance 後重跑暖身，不是改線。

**階段 3 比較規則**：

- 遺忘只能在**學習量相同**時比較，而增益對學習率不單調（§7）。每個方法只取「最終增益達峰值那個學習率以下」的點（healthy branch），在目標增益（預設 +3、+10、+20）上線性內插；兩點沒有包夾目標就不給數字，**不外推**；三個方法沒有共同達到的目標時，結果是 `UNDETERMINED`，不是 PASS 或 FAIL。
- 遺忘指標：**GSM8K NLL 增量為主**（500 題、多 token，雜訊小）；NQ 下降為輔，必須附配對信賴區間，區間不含 0 才算可偵測。
- **LoRA 止損線（已觸發）**：最終增益沒超過 +8，或 probe F1 掉超過 5 點，即宣告其學習量上限，不再動第二個軸（不改 rank、不加目標層）。
- **待辦**：原本的「遺忘排序 full FT ≥ LoRA ≥ sparse」閘門在現行協定下無解，需改寫為「基準建立」（列出各方法的健康工作點，排序降為觀察項）。這是改 spec，須升版（v3.2）並事先寫明，不能看了結果再降標準。

---

## 6. 已知問題與風險（依優先序）

**P1 — `add_bank` 的新 Bank 永遠選不進 Top-k（已修，改為加法式）**

- 原缺陷：偏置校準的 worst-case 下限讓新 Bank 在校準批次的每個位置都排不進前 k；沒被選中的專家沒有梯度，偏置也沒有，所以新 Bank 永遠不會被訓練。驗證（CPU，合成高斯資料，3 個 seed）：新 Bank 被選中的比例，無校準為 0.14–0.33，經任何校準後為 0.000。
- 根因：softmax 在選中的專家間共享歸一化，「掛載零衝擊」與「新 Bank 可被選中」在競爭式設計下互斥。
- 修法：成長 Bank 改為加法式（§2.7）。新增單元測試：任何校準方式下掛載都逐位元恆等、成長 Bank 每個 token 都被選中且編號在範圍內、成長 Bank 的 `w_up` 有梯度而凍結的基底池沒有、`grown_bank_top_k` 覆寫。
- 為何原本的測試沒抓到：舊的恆等測試只驗證「舊輸入輸出不變」，沒有驗證「新 Bank 能被選中」。
- **仍未驗證**：在真實資料上，用新事實訓練成長 Bank 是否真的學得進去（取決於 P3）。

**P1b — 加法式成長 Bank 在結構上沒有隔離（階段 4 的核心問題；讀程式碼推得，未實測）**

- 成長 Bank 的權重在自己的 k 個 slot 內做 softmax，總和永遠是 1，所以輸出大小與「輸入像不像新知識」無關。訓練只看新事實，沒有任何梯度會教它對舊輸入安靜。
- sparse memory 忘得少靠的是**位址隔離**：舊輸入查到的多半是沒被寫過的 slot。成長 Bank 裡每個 slot 都是新知識 slot，舊輸入必然讀到被寫過的內容。
- 因此加法式成長 Bank 在機制上等同一個常開的 adapter，遺忘行為應預期像 LoRA 而非 sparse memory。**H4 的「零干擾」目前沒有機制可依靠**；加法式只能當作「可訓練的對照版本」，不建議在它上面直接蓋階段 4。
- 成本隨成長 Bank 數**線性**增加：每個成長 Bank 各加 `grown_k` 個活躍 slot（4 個成長 Bank 時活躍量為 5 倍，12 個為 13 倍）；檢索張量以現行設定估算每個 Bank 約 0.9 GB（未含反向傳播）；G 個各自歸一化的輸出直接相加，輸出尺度隨 G 漂移，沒有修正。
- 真正需要的設計（**未實作、未驗證**）：成長 Bank 的 slot 只有在分數贏過基底池第 k 名時才啟用（保留位址層級的隔離），權重另算、不改動基底池的 softmax（保留掛載時的精確恆等）。它能否分辨新舊輸入沒有證據：寫入的事實與 NQ 回測題共用 `Q:`、`A:` 格式，那些 token 的路由必然相同；階段 3 中 sparse memory 在 lr 100 時 NQ 掉 19.7%，顯示這個掛載點的位址隔離本來就不強。另需處理 K-Means 播種後新子鍵分數尺度與基底池不同的問題。
- 順序：先看 `memory_adam`（P3）。分支若存不下事實，上述設計都要重來。

**P2 — `growth_controller` 與 Stage 4 編排尚未移植**：只存在於 dynamicn repo（含簡化，§2.8）。

**P3 — 記憶分支寫入失敗的原因未明**：H1（寫入規則）或 H2（掛載點／讀出路徑）。

- H2 的依據：分支只在第 12 層，下游 12 層從未被訓練去讀這條通道；暖身時分支對 loss 幾乎沒貢獻（3.1779 → 3.1659）。H2 是推測。
- 已排除「讀寫 slot 不匹配」：`hit_eval` 20.2% ≈ `hit_bare` 19.9%。
- **`memory_adam` 最終結果（4090 回報）**：lr 1e-4 增益 +0.06、lr 1e-3 增益 −1.04；NQ 與 probe 的配對 95% CI 都跨 0。依 §9 事先訂定的規則判為 H2。
- 四等分增益（早 → 晚）：1e-4 為 −1.0 / +0.9 / −0.1 / +0.3，1e-3 為 −2.8 / −0.6 / −1.2 / +0.5。**最後寫入的那一段也沒有增益**，所以「先存進去、後來被蓋掉」基本可排除（`backbone_ft` 1e-6 的最後一段是 +25.2）。剩下兩種：4 步內存不下，或存了但 few-shot 評測提示讀不到。
- 分支確實在動：lr 1e-3 時 GSM8K NLL 變化 −0.0229，比 full FT 1e-6 的變化還大。輸出被改了，只是沒有改成事實。
- **`overfit_probe` 結果（4090 回報；8 筆事實、同一批 100 步；起始 eval ctx loss 3.797、F1 35.0）**：

  | 方法 | lr | 第 20 / 40 / 100 步 bare loss | 第 100 步 eval ctx loss | F1 |
  |---|---|---|---|---|
  | lora（對照） | 1e-4 | 1.270 / 0.029 / 0.000 | 1.703 | 35.0 → 75.0 |
  | memory_adam，scope=all | 3e-4 | 2.874 / 2.475 / 1.621 | 2.784 | 35.0 → 37.5 |
  | memory_adam，scope=values | 3e-4 | 3.168 / 2.834 / 2.202 | 3.328 | 35.0 → 27.5 |

  判讀：(1) 探測有效（LoRA 對照升到 75）。(2) 分支的 bare loss 與 eval ctx loss 同步下降，**讀出路徑是通的**；先前「存了但評測讀不到」的可能性排除。(3) 凍結位址（values）更慢，**位址漂移不是主因**。(4) 分支在 lr 3e-4 下 100 步仍未收斂，loss 近乎線性下降、沒有看到平台。F1 的 ±7.5 是 8 題裡差一題，屬雜訊。
- **學習率掃描（4090 回報，2026-12-01；8 筆事實、同一批 100 步、memory_adam scope=all）**：

  | lr | bare@100 | F1（起 → 終） | loss(ctrl) 起 3.668 → 終 | Δctrl |
  |---|---|---|---|---|
  | 1e-3 | 0.311 | 35.0 → 62.5 | 3.622 | −0.046 |
  | 3e-3 | 0.002 | 35.0 → 75.0 | 3.693 | +0.025 |
  | 1e-2 | 0.000 | 35.0 → 87.5（60–100 步） | 5.098 | +1.430 |
  | 3e-2 | 0.000 | 35.0 → 62.5 | 5.140 | +1.472 |
  | lora（1e-4） | 0.000 | 35.0 → 75.0 | 4.450 | +0.782 |

  驗證項：測試 56 passed（含 CUDA 的兩個）；五支 step 0 的 F1 都是 35.0（計分沒被停止條件改到）；step 0 的 tok 15.8 → 5.4，樣本只生成 3–5 個 token。
  判讀：**步長是主要問題**（lr 3e-4 → 3e-3 讓 bare 從 1.62 降到 0.002）。3e-3 落在判讀表第一分支（ctrl 在雜訊內不動）；1e-2 起落在第二分支（存得下但 ctrl +1.4）。
  讀這張表要注意：(a) F1 以 8 題計，一題 12.5，1e-2 的 87.5 與 3e-3 的 75.0 差一題，不能據此排名。(b) ctrl 先降後升（3e-3：3.668 → 最低 3.407 於第 20 步 → 3.693），先降是學到答題格式；「Δctrl ≈ 0」是格式收益與過度擬合傷害相抵，且第 20 步之後一直在升（趨緩）。所以 ctrl 的終值取決於停在第幾步。(c) 與 LoRA 同 bare 水準比較才公平：LoRA 在 bare 0.029（第 40 步）時 ctrl 3.951（+0.28），分支 3e-3 在 bare 0.021（第 60 步）時 ctrl 3.632（−0.04）；方向是分支較溫和，但是單次、8 題、LoRA 的學習率也沒掃。(d) **探測的結論不能直接搬到事實流**：探測每題看 100 步，事實流每題只看 4 步（8 題一批 × 4 步，之後換下一批）；探測 3e-3 在第 20 步 bare 才 1.37，4 步內大概率存不滿。探測的 ctrl 上升主要發生在 bare 已壓到近 0 之後，事實流可能根本走不到那個區段。
- **目前的解釋（已由掃描支持，但只限探測）**：AdamW 每步的位移約等於學習率。lr 3e-4 是我隨手訂的預設，對這個分支可能單純太小；事實流裡每批只有 4 步，更不夠。「分支比 LoRA 慢兩個數量級」只是這一個學習率下的觀察，不是分支的性質。要驗證的是：加大學習率後能不能把 bare loss 壓到接近 0、F1 上升，而且未訓練事實的 `loss(ctrl)` 不上升。
- 這也讓 H1 重新有意義：若大學習率能存進去但會傷到共用的熱門 slot（前 1% 的 slot 佔 44% 存取），就需要遮罩或逐 slot 的步長，也就是寫入規則的問題。
- `backbone_ft` 與 `full_ft` 同學習率的結果幾乎逐項相同（§7）。這**不能**當作「分支沒有容量」的證據：AdamW 每步位移上限約等於學習率，lr 1e-6 下分支參數整條流最多移動約 5e-4，本來就不可能有貢獻。它只說明 full FT 的成績全部來自骨幹。
- **更正**：先前寫的「訓練後答案吃滿 token 上限，表示分支改變了輸出」不成立。`backbone_ft` 與 full FT 的 `tok` 也是 15.4，所有方法都一樣，這是評測停止條件的問題（P6），不是分支的性質。
- 文獻線索（推論，未在本專案驗證）：ROME / MEMIT 一類的事實編輯多作用在偏前中段的 MLP 層；第 12 層在 24 層模型中屬於中後段。探測顯示第 12 層讀得到，所以換層目前不是優先事項；只有在學習率掃描找不到可用點時才試。

**P4 — 路由集中度餘裕只有 1.7 個百分點**（有效 slot 6.7% 對 5%），且兩條線相關（851 個 slot 吃掉一半存取）。換 query norm 或加 load balance 時，這是第一個要看的數字。

**P5 — 測量雜訊**：NQ 1000 題，F1 標準誤約 1 個點（相對基準 11.05 約 9%），NQ 下降 10% 以內分不出和 0。首輪 run 沒有配對區間；補跑後 full FT 1e-6 的 NQ 變化為 −0.93 [−2.43, +0.49]、probe −0.99 [−3.49, +1.66]，**都跨 0**，所以首輪報的「NQ 下降 8.4%」沒有統計支撐。另外 NQ 與 GSM8K 在 full FT 3e-7 反而變好，可能是格式適應（簡短答案加換行），不是知識變多。

**P6 — 評測生成沒有在答案結束時停下（已修，待 4090 驗證）**：所有方法（含寫入前）的 `tok` 都是 15.4–15.8（上限 16）。原始 token id 顯示原因：few-shot 提示以空行分隔範例，模型在答案後輸出的是 `"\n\n"`（Qwen id 271），不是設定為停止的 `"\n"`（id 198），於是接著生成下一個 `Q:`，直到碰巧出現 198。現在 `eval_qa` 會掃一次詞表，凡是含換行的 token 都能結束答案（前提是已經有內容，開頭的空行不算），計分文字不變。**驗證方式**：寫入前快取版本已升到 4，下一支 stage 3 run 會重量；F1 必須仍是 24.94 / 11.05 / 28.13，`tok` 應降到個位數。若 F1 變了就是這個修改有錯。另外 **wall time 不能跨 run 比較**：`memory_adam` 1e-4 與 1e-3 的 `tok` 相同，量測時間卻差 12 倍，前者疑似受 WSL / Windows 端資源競爭拖慢。

**P7 — 診斷腳本會誤導**：`diagnose_sparse.py` 的步長探測每個學習率只走 4 批、從 checkpoint 重來，看不到累積漂移，曾導致錯誤的「步長問題」判定。**不要用它挑學習率**；其中的 slot 重疊（B 段）仍有效。

**P8 — dtype 差異**：階段 2 用 bf16（NQ 10.75），階段 3 強制 fp32（NQ 11.05）。兩者的「寫入前」數字不可混用。

**P9 — 協定的鑑別力（已由配對區間證實）**：1000 筆事實的單次流中，full FT 1e-6 學到 +23.8，NQ 與 probe 的變化都測不出來，GSM8K NLL 在 +10、+20 增益點還略降。**在這個協定下，即使記憶分支能運作，也沒有「忘得比 full FT 少」的空間可贏**；排序閘門會一直是 UNDETERMINED。階段 4 若要有意義，可能需要拉長事實流（協定變更，須升 spec 版本並重新凍結資料與基準）。

**P10 — 含成長 Bank 的 checkpoint 還原（已修）**：成長 Bank 不在 `cfg.bank_grid_sides` 裡，新掛載的層沒有它們。`load_memory_state_dict` 現在會依快照重建成長 Bank（邊長由張量形狀推得）再載入；快照另存基底池的 Bank 數，若與層不符就拒絕載入——把成長 Bank 的邊長寫進 `bank_grid_sides` 會讓它變成競爭式的基底 Bank，算出不同的函數且不報錯。舊格式快照（無此標記）仍可載入。**`requires_grad` 不在快照內，載入後要重新套用凍結。**

**P11 — v2 的成長診斷指標失效**：`new_bank_routing_share_new/old` 在加法式下是常數 `k_g/(k+k_g)`，`cross_bank_chain_ratio` 也無意義。階段 4 需要新指標，例如成長 Bank 輸出範數在舊輸入與新輸入上的比值。未實作。

**P12 — H6 失去測試對象**：H6 是為「多個同尺寸的成長 Bank」設計的，但成長 Bank 目前逐個迴圈檢索；基底池通常只有一個 Bank，沒有東西可打包。要驗證 H6 得先替成長 Bank 補上批次檢索。

**P13 — 成長 Bank「可訓練」只驗證到梯度不為零**：沒有測試或實驗證明用新資料訓練後 loss 會降、舊輸出大致不變。

---

## 7. 實測結果

### 階段 1、2

- 基準（fp32）：NQ F1 11.05、TriviaQA probe 28.13、GSM8K NLL 0.7334、`triviaqa_new` 寫入前 F1 24.94。bf16 時 NQ 為 10.69。
- 階段 2b：背景 val loss 3.1779 → 3.1659，NQ F1 10.69 → 10.75；路由（262,144 token）：有效 slot 6.7%、前 1% slot 佔 44.3%、slot 使用率 44.0%、851 個 slot 覆蓋一半存取。

### 階段 3（1000 筆事實，最終點，增益與寫入前同題比較）

**full FT**（骨幹 + 分支，AdamW）

| lr | 增益 | NQ 下降 | GSM8K NLL（基準 0.7334） | 備註 |
|---|---|---|---|---|
| 3e-7 | +8.69 | −0.4% | 0.7157 | 四等分 +6.4/+10.8/+9.1/+8.5 |
| 5e-7 | +14.35 | 4.0% | 0.7189 | +11.7/+15.6/+15.5/+14.6 |
| **1e-6** | **+23.80** | 8.4% | 0.7361 | +18.0/+25.2/+26.8/+25.2；**工作點** |
| 3e-6 | +10.83 | 60.5% | 0.9116 | 中途曾達約 +41，後段崩壞 |
| 1e-5 | −13.80 | 92.6% | 1.2245 | 四等分 −17.4/−16.8/−15.0/−6.0 |

**LoRA**（rank 16，q/v）

| 設定 | 增益 | NQ 下降 | GSM8K NLL |
|---|---|---|---|
| lr 3e-5 | +1.21 | 8.0% | 0.7543 |
| **lr 1e-4（最佳）** | **+3.59** | 14.3% | 0.8627 |
| lr 3e-4 | −0.96 | 46.6% | 0.9848 |
| lr 1e-3 | −23.41 | 98.4% | 6.3431 |
| lr 1e-4，8 步 | −3.48 | 42.9% | 0.9182 |
| lr 1e-4，16 步 | −20.92 | 89.1% | 1.6498 |

**sparse memory**（top-500，SGD）

| lr | 增益 | NQ 下降 | GSM8K NLL |
|---|---|---|---|
| 2 | −0.21 | 0.5% | 0.7316 |
| 10 | +0.27 | 0.4% | 0.7311 |
| 30 | −0.57 | 4.7% | 0.7322 |
| 100 | −5.48 | 19.7% | 0.7654 |
| 300 | −14.40 | 65.4% | 2.1318 |

同增益內插（NQ 下降 %）：LoRA 在 +3 為 12.7%；full FT 在 +10 為 0.6%、+20 為 6.6%；sparse 無任何目標被包夾。

**控制組（第二輪，含配對 95% CI）**

| 方法 | lr | 可訓練參數 | 增益 | NQ F1 變化 [CI] | probe F1 變化 [CI] | GSM8K NLL 變化 | 四等分（早 → 晚） | tok |
|---|---|---|---|---|---|---|---|---|
| memory_adam | 1e-4 | 118.62M | +0.06 | +0.06 [−0.59, +0.69] | +0.87 [−0.13, +1.97] | −0.0033 | −1.0/+0.9/−0.1/+0.3 | 15.6 |
| memory_adam | 1e-3 | 118.62M | −1.04 | +0.05 [−1.00, +1.11] | −0.05 [−1.80, +1.73] | −0.0229 | −2.8/−0.6/−1.2/+0.5 | 15.7 |
| backbone_ft | 3e-7 | 494.03M | +8.69 | — | — | −0.0177 | +6.4/+10.8/+9.1/+8.5 | 15.4 |
| backbone_ft | 1e-6 | 494.03M | +23.74 | — | — | +0.0028 | +18.0/+25.2/+26.6/+25.2 | 15.4 |
| full_ft（補跑） | 3e-7 | 612.65M | +8.69 | — | — | −0.0177 | +6.4/+10.8/+9.1/+8.5 | 15.4 |
| full_ft（補跑） | 1e-6 | 612.65M | +23.80 | −0.93 [−2.43, +0.49] | −0.99 [−3.49, +1.66] | +0.0027 | +18.0/+25.2/+26.8/+25.2 | 15.4 |

（「—」＝回報中未附該欄。）同增益下 GSM8K NLL 增量：full FT 在 +10 為 −0.0170、+20 為 −0.0042；backbone_ft 為 −0.0159、−0.0023；LoRA 在 +3 為 +0.1025。

### 結論

1. full FT 在低學習率學得最多、遺忘近零，**與 Meta 的先驗相反**；Meta 的 full FT 遺忘 89% 對應高學習率那一端（我們的 1e-5 是 92.6%）。**遺忘數字取決於學習率，不能比單點。**
2. 增益對學習率**不單調**（先學進去再被覆蓋）。
3. LoRA 兩個軸（學習率、步數）都是單調天花板：學習量上限約 +3.6。
4. 靜態 sparse 在任何學習率都沒有「有增益又不傷模型」的區間。
5. 三方法沒有共同可比的增益區間，排序閘門是 UNDETERMINED，在現行協定下不會改變。
6. **full FT 在工作點（1e-6）的遺忘測不出來**：NQ、probe 的配對區間跨 0，GSM8K NLL 幾乎不變。真正退化的只有崩掉的 run（full FT ≥ 3e-6、LoRA ≥ 3e-4 或步數 ≥ 8、sparse ≥ 100）。結論 1 的「遺忘近零」應讀作「測不出來」。
7. `backbone_ft` ≈ `full_ft`：階段 3 中記憶分支對任何方法都沒有測得出來的貢獻。
8. `memory_adam` 兩個學習率都學不進去（§6 P3）。

---

## 8. 方法論教訓

- 資料沒有訊號時，任何架構比較都無意義（v1）。
- 「新知識 F1」不能把未寫入的事實混進去量，否則下降與學習無關。
- 單批診斷看不到累積更新；以診斷選超參會誤導（P7）。
- 遺忘要比同學習量；要事先訂定規則，看了結果再調門檻等於沒有門檻。
- NQ 雜訊大，遺忘結論要附配對區間，並以低雜訊的 GSM8K NLL 為主。
- `stop%` 只證明答案有結束，不證明答案正確或長度；速度數字必須綁模型狀態。
- 測試要在有 GPU 的機器上也跑一次：`add_bank` 的校準輸入沒有跟著層搬到 GPU，CPU 上 54 個全過、4090 上 2 個失敗（已修，`add_bank` 會自行搬移）。
- 探測腳本的預設超參不是結論的一部分：`memory_adam` 的 lr 3e-4 是隨手訂的，「分支很慢」必須先掃學習率才能說。
- 單批探測不能預測事實流：探測 3e-3 的 `loss(ctrl)` 幾乎不動，事實流 20 步／批卻讓 NQ 掉 63%。傷害累積在批與批之間，探測要有連續多批的版本才看得到。
- 單元測試要覆蓋「想要的行為」而不只是「不要壞的行為」：`add_bank` 的恆等測試通過，卻漏掉了「新 Bank 不可訓練」（P1，已補測試）。

---

## 9. 待辦與決策樹

**已完成**：`memory_adam`（1e-4、1e-3）、`backbone_ft`（3e-7、1e-6）、full FT 補配對區間（§7）；`overfit_probe` 三支（§6 P3）。

**學習率掃描已完成（2026-12-01，結果在 §6 P3）。** 以下指令保留作紀錄；下一步見本節末的「事實流重跑」。

**（已跑）**（每支約一分鐘，不寫 `runs.jsonl`；一次一支）：

```
./run.sh scripts/overfit_probe.py --method memory_adam --override update_lr_memory_adam=1e-3
./run.sh scripts/overfit_probe.py --method memory_adam --override update_lr_memory_adam=3e-3
./run.sh scripts/overfit_probe.py --method memory_adam --override update_lr_memory_adam=1e-2
./run.sh scripts/overfit_probe.py --method memory_adam --override update_lr_memory_adam=3e-2
./run.sh scripts/overfit_probe.py --method lora          # 對照，取得 loss(ctrl) 的參考值
```

`loss(ctrl)` 是 8 筆**沒有訓練**的事實在評測提示下的 loss：跟著降代表學到的是答題格式，上升代表傷到別的知識。

**判讀（事先訂定）**：

| 結果 | 結論 | 下一步 |
|---|---|---|
| 某個 lr 讓 bare loss < 0.1、F1 明顯上升、`loss(ctrl)` 不高於起始值 | 分支存得下，先前只是步長太小 | 用該 lr（及低一檔）在事實流重跑 `memory_adam`，看增益與 GSM8K NLL |
| bare loss 壓得下去，但 `loss(ctrl)` 明顯上升 | 存得下，但寫入會傷到共用 slot | 回到寫入規則（H1）：Adam 加 TF-IDF 遮罩，或熱門 slot 降步長 |
| 所有 lr 都壓不到 0.1，或先發散 | 步長不是唯一問題 | 檢討分支輸出尺度（相對殘差流的範數）與掛載層 |

**事實流重跑已完成（2026-12-01，4090 回報；判讀表第三列：兩個 lr 增益都在 ±1 內）**：

| lr | 增益（256 / 504 / 752 / 1000 筆） | 四等分（早 → 晚） | NQ 11.05 → | NQ 下降 | NQ dF1 [95% CI] | GSM8K dNLL |
|---|---|---|---|---|---|---|
| 3e-3 | −1.01 / +1.18 / +0.49 / +0.56 | −3.0 / +1.3 / +2.3 / +1.7 | 10.06 | 9.0% | −0.99 [−2.24, +0.27] | −0.0110 |
| 1e-2 | −1.59 / +1.36 / −0.99 / −0.34 | −3.0 / −0.0 / −0.7 / +2.4 | 9.34 | 15.5% | **−1.71 [−2.98, −0.49]** | −0.0134 |

無發散或 NaN；tok 3.9（原 15.7）。**判讀**：(1) 4 步／批下分支存不進事實，與探測一致（探測 3e-3 第 20 步 bare 仍是 1.37）。(2) 1e-2 同時落入表上第五列（NQ 下降 15.5% > 15%，且是唯一 CI 不含 0 的變化）：沒有增益卻有可偵測的傷害。(3) GSM8K NLL 兩支都下降，**不能**讀成「舊知識沒被破壞」；1e-3 的 NLL 也降了 0.0229 而 NQ 沒變，NLL 對這個傷害不敏感，NQ 才是。(4) NQ 在兩支的 4 個點上都單調下降（3e-3：12.58 → 12.16 → 10.84 → 10.06；1e-2：12.34 → 11.31 → 9.41 → 9.34），第一點高於基準 11.05 約 1.5，與 CI 寬度（約 ±1.2）同量級；單調趨勢比任何單點更像真的累積傷害。(5) 表上沒有的現象：四等分第一段在四個 memory_adam run 都是負的（−1.0、−2.8、−3.0、−3.0），最後一段在 3e-3、1e-2 為 +1.7、+2.4。形狀是「早寫的被蓋掉、晚寫的還剩一點」，但沒有四等分的 CI，無法與雜訊分開。
**第二輪：3e-3 × 20 步／批（`--tag lr3e-3_s20`，4090 回報；判讀表最後一列「傷害大於收益」，已停）**：

| 點 | 增益 | 新題 F1 | NQ F1 | probe F1 | GSM8K NLL | tok |
|---|---|---|---|---|---|---|
| 寫入前 | — | 24.94 | 11.05 | 28.13 | 0.7334 | — |
| 256 | −7.72 | 19.57 | 5.61 | 15.23 | 0.9386 | 4.1 |
| 504 | −10.28 | 12.29 | 5.81 | 16.14 | 0.8894 | 3.9 |
| 752 | −10.45 | 12.22 | 3.49 | 17.40 | 1.0179 | 4.0 |
| 1000 | −11.94 | 13.00 | 4.07 | 18.01 | 1.2858 | 3.8 |

（中途增益 = 對同一批已寫入事實的寫入前 F1，不是對全量 24.94；先前手算的 −5.37／−12.64／−12.72 是錯的，已更正。重跑逐位相同。）NQ 下降 63.2%，NQ dF1 −6.99 [−8.52, −5.46]，probe dF1 −10.12 [−13.34, −6.85]，GSM8K dNLL +0.5524；四等分增益 −10.3 / −14.1 / −13.9 / −9.5；最終 batch loss 0.0369；無發散或 NaN。（log 被 WSL 清掉，數字由 `results/runs.jsonl` 還原；與 compare 的 63.2% 和 −6.99 互相吻合。）
**判讀**：(1) 3e-3 沿「每批步數」軸：4 步存不進（+0.56、NQ −9%），20 步全面崩壞（−11.94、NQ −63%）。只有兩個點，**不能**說中間的窗口被證明不存在，只能說兩點之間沒有看到正增益的跡象（增益從 +0.56 直接掉到 −11.94）。(2) 最終 batch loss 0.037 只說明**最後一批在訓練提示下被擬合**，不是「寫入端沒問題」：最後一段（最晚寫入）的增益是 −9.5，在評測提示下連剛寫的事實也比寫入前差。(3) 四等分 −10 到 −14 的差距在每段約 250 題的雜訊內，**不能**讀成「中間最深、後期因崩壞到極點而縮小」；較合理的讀法是全面性傷害，與寫入順序無關。(4) `memory_adam` 只訓練分支、骨幹凍結，所以傷害**全部經由分支的輸出**（把分支歸零，NQ 必回 11.05）。這比「寫入破壞共用表示」更精確：問題是分支在不相關輸入上也有大輸出。(5) **探測不能預測事實流**：探測 3e-3 的 `loss(ctrl)` 幾乎不動（+0.025），但那只是一批 8 題；事實流是 125 批連續累積。單批探測看不到跨批累積傷害。(6) 未檢驗的候選機制：H1（熱門 slot 被所有輸入共用）、位址漂移（scope=all 的 key／query 投影在 2500 步內累積漂移，單批探測只看到 100 步）、分支輸出尺度。`continual_update.py` 目前不存最終分支狀態，事後無法診斷。
**診斷（`--save-branch` + `scripts/diagnose_branch.py`，2026-12-02，4090 回報）**：同為 3e-3 × 20 步，scope=values（A）對 scope=all（B）：

| 指標 | values（A） | all（B） |
|---|---|---|
| 事實流增益／NQ 下降／dNLL | −2.19／23.2%／+0.37 | −11.94／63.2%／+0.55 |
| 四等分（早 → 晚） | +0.2／−1.3／−2.0／−5.6 | −10.3／−14.1／−13.9／−9.5 |
| keys／query 相對漂移 | 0／0 | 0.47／1.89 |
| top-k 重疊（暖身 vs 最終） | 1.000 | 0.027–0.034 |
| 被改動 slot | 8220/65536 | 6761/65536 |
| NQ 的選擇落在被改動 slot | 99.8% | 96.9% |
| delta/FFN 範數（事實／NQ／probe；暖身約 0.36） | 1.37／1.34／1.39 | 1.63–1.65／1.50／1.64 |
| 劑量 α=0.25／0.5／1.0 的事實 F1 | 21.98／22.09／20.13 | 21.08／20.35／12.53 |
| 劑量 α=0.25／0.5／1.0 的 NQ F1 | 12.68／13.02／9.47 | 12.39／10.88／5.50 |

判讀：(1) scope=all 在 lr 3e-3 把路由打散（重疊 0.03、query 漂移 1.89），暖身學到的定址被毀，這是 −63% 與 −23% 之間的大部分差距。**scope=all 在 ≥1e-3 不要再用，要動 key／query 需另設遠小的 lr。**(2) 鎖位址後仍有 −23%，因為值寫入本身對所有輸入一視同仁：delta/FFN 在事實、NQ、probe 上幾乎相同（1.3–1.4），分支輸出約為暖身的 4 倍且沒有選擇性；NQ 的選擇有 99.8% 落在只佔 12.5% 的被改動 slot 上（所有輸入共用同一小撮熱門 slot），H1 成立。(3) values 的增益 256 點 +4.36 後衰減至 −2.19、四等分早高晚低，與「後寫覆蓋先寫」一致，但 256 點約 1.7σ、四等分每段約 250 題，只能算旁證。(4) 劑量反應的診斷用 300 題子集，雜訊約 ±2：暖身分支與 branch_off 的 NQ 就差 1.0。α=0.25–0.5 的事實 +0.8～+1.8 在雜訊內，**不能**當作「窗口存在」的證據；只有 α=1.0 的差異（values 對 all）站得住。
**第三輪（2026-12-02 夜間，4090 回報；全為 3e-3 除非註明，scope=values）**：

| run | 增益（最終）／四點 | 四等分 | NQ 下降（CI） | probe dF1（CI） | dNLL |
|---|---|---|---|---|---|
| C1：lr 1e-3 × 20 步 | +3.20（+0.91/+8.06/+5.03） | +0.97/+4.60/+2.49/+4.72 | 20.6%（不含 0） | −1.31（跨 0） | +0.104 |
| **C2：× 8 步** | **+4.15**（+1.34/+5.52/+3.57） | +2.76/+6.14/+3.26/+4.44 | **6.9%（跨 0）** | −0.49（跨 0） | +0.044 |
| D1：`sparse_adam`、df=stream、top-t 500、× 20 步 | −0.46（+1.56/+3.24/−1.58） | −0.6/+1.0/−2.1/−0.2 | 7.6%（跨 0） | −1.88（跨 0） | −0.001 |

C2 全中事先訂的「可用」條件（增益 ≥ +3.6、NQ 下降 ≤ 15%、dNLL ≤ +0.1），是第一個可用點；旁證是沒寫入的 probe 沒有跟著上升（增益針對寫入的事實，不是答題格式）。但：增益尚無 CI（已在 aef86aa 補上）、NQ 的 CI 跨 0 只代表測不出、單點、只勝過 LoRA（+3.59、NQ −14.3%）而遠低於 full FT（1e-6 +23.8；3e-7 +8.69 且 NQ −0.4%），閘門仍 UNDETERMINED。D1 的診斷：選到被改動 slot 的比例 97–100% → 26%，delta/FFN 1.3–1.65 → 0.47（暖身 0.365），dNLL 不動；遮罩有效但存不夠。
**E0（C2 重跑 + `--save-branch` + 診斷 + 逐題配對比較；2026-12-02）**：逐位重現 C2。增益 **+4.15 [+2.28, +6.01]**（1000 題配對，下界 > 0）；NQ −0.77 [−1.87, +0.34]；probe −0.49 [−2.52, +1.60]；dNLL +0.044。LoRA 的 +3.59 落在增益 CI 內，**未顯示勝過 LoRA**。診斷：劑量反應單調（事實 F1 20.28／22.02／22.42／25.35，NQ 13.55／12.87／12.10／12.72 於雜訊內持平，α=0／0.25／0.5／1）；但 delta/FFN 在 NQ 0.864 ≥ 事實 0.83–0.85、NQ 選擇 99.8% 落在被改動 slot——**寫入仍不具選擇性**，傷害小只因輸出放大較少（約 2.3 倍，A 約 3.7 倍）。`scripts/paired_runs.py`（B−A，正值 = B 保留較多）：8 步對 20 步（values）NQ +1.79 [+0.39, +3.19]、probe +3.09 [+0.17, +5.96]；values 對 all NQ +4.43 [+2.99, +5.97]、probe +6.54 [+3.30, +9.81]；stream 對 background（D1 vs D2）NQ +0.48 [−1.00, +2.04]、probe +0.32 [−1.93, +2.54]（未達顯著，D2 判讀表那一行**不成立**）。觀察（n=2，待驗證）：C1（1e-3×20）與 C2（3e-3×8）總位移相近但 NQ 下降 20.6% 對 6.9%，傷害似乎跟步數比跟總位移更相關。D2（df=background）：增益 −0.43、NQ −12.0%（CI [−2.71, +0.05]）、probe −2.19（不含 0）、dNLL +0.017。
**步數軸（scope=values、lr 3e-3；E1／E2／E3，2026-12-02 夜間）**：

| 每批步數 | 增益 [95% CI] | NQ 下降 | probe dF1 [CI] | dNLL |
|---|---|---|---|---|
| 5 | +2.03 [+0.41, +3.72] | 2.2%（−0.24，跨 0） | −0.87（跨 0） | +0.007 |
| 8（C2／E0） | +4.15 [+2.28, +6.01] | 6.9%（−0.77，跨 0） | −0.49（跨 0） | +0.044 |
| 12 | +2.73 [+0.61, +4.84] | 15.1%（−1.67，不含 0） | −3.26（不含 0） | +0.160 |
| 20（A） | −2.19 | 23.2%（−2.56，不含 0） | −3.58（不含 0） | +0.37 |

**可靠的結論**：傷害（NQ 下降、dNLL）隨步數單調上升。**不可靠的**：5／8／12 步的增益 CI 大幅重疊，不能說 8 步最好；較準確的讀法是增益在 5–12 步約飽和於 +2～+4，20 步轉負，多出的步數只增加傷害。「8 步是唯一可用點」大半來自門檻位置（+3.6 落在 5 與 8 之間、15% 落在 8 與 12 之間），不是特別的最佳點。
**E3**（`sparse_adam`、df=stream、top-t 2000、3e-3 × 8 步）：增益 +0.81 [−0.57, +2.35]（CI 含 0）、NQ −5.0%、dNLL +0.003：在 8 步下遮罩沒有換到可偵測的安全差異，學習量卻比 C2 少；與 D1（top-t 500、20 步）設定不同，不能互相推論。
**與 full FT 的配對比較（`paired_runs.py`，B−A）**：C2 對 full_ft 1e-6（`-ci` 重跑那筆）NQ +0.16 [−1.18, +1.59]、probe +0.50 [−1.91, +2.96]：遺忘沒有可偵測差異，但學習量 +4.15 對 +23.80。**目前協定下 full FT 完全勝出；記憶分支的最好點只是遺忘同樣少、學到約六分之一。**LoRA 的早期 run 沒有存逐題 F1，無法做配對比較。
**位移軸（F1／F2，2026-12-02 夜間；scope=values，memory_adam）**：F1（3e-3 × 4 步）增益 +1.25 [−0.36, +2.89]、NQ −0.5%、dNLL +0.005；**F2（1e-2 × 3 步）增益 +4.22 [+2.29, +6.20]、NQ −9.9%（−1.09，跨 0）、probe −0.05、dNLL +0.026**，與 C2 配對差 NQ −0.33 [−1.45, +0.74]、probe +0.45 [−1.54, +2.37]（無可偵測差異）：同樣的學習量只用 3/8 的步數。
按總位移（lr×步數）排七個點：

| 位移 | run | 增益 | NQ 下降 | dNLL |
|---|---|---|---|---|
| 1.2e-2 | F1（3e-3×4） | +1.25 | 0.5% | +0.005 |
| 1.5e-2 | E2（3e-3×5） | +2.03 | 2.2% | +0.007 |
| 2.0e-2 | C1（1e-3×20） | +3.20 | 20.6% | +0.104 |
| 2.4e-2 | C2（3e-3×8） | +4.15 | 6.9% | +0.044 |
| 3.0e-2 | F2（1e-2×3） | +4.22 | 9.9% | +0.026 |
| 3.6e-2 | E1（3e-3×12） | +2.73 | 15.1% | +0.160 |
| 6.0e-2 | A（3e-3×20） | −2.19 | 23.2% | +0.37 |

讀法：增益對總位移呈一個峰（天花板約 +4，位置 2.4–3.0e-2），兩種 lr／步數組合落在同一條曲線上；傷害大致隨總位移上升，C1 是離群點（單按步數排則 F2 是離群點）。「傷害跟步數比跟總位移更相關」七個點分不開，**未被驗證**。**預測（事先寫下）**：位移模型 → G2（2e-3×8，1.6e-2）增益約 +2、G1（5e-3×8，4.0e-2）增益 ≤ +2.7 且 NQ 下降 ≥ 15%；F3（3e-2×1）與 F4（1.5e-2×2）位移同為 3.0e-2，預測增益約 +4、NQ 下降 7–10%。G1 若像 C2 或 F3／F4 增益 < +2，位移模型即被推翻。
**G1／G2（lr 軸，8 步、values；2026-12-02）**：G2（2e-3）增益 +2.77 [+1.01, +4.51]、NQ −5.2%（跨 0）、dNLL +0.024；G1（5e-3）增益 +3.84 [+1.82, +5.82]、NQ −21.0%（不含 0）、dNLL +0.102。事先寫的預測：NQ 下降 ✓、G2 增益 ✓，但 G1 增益比預測（≤ +2.7）高，**「增益在位移 2.4–3.0e-2 有峰」撤回**：增益在位移 1.6e-2–4.0e-2 大致飽和於 +2.8～+4.2（CI 重疊），傷害才隨位移上升。按位移排傷害 0.5／2.2／5.2／6.9／9.9／15.1／21.0／23.2%（位移 1.2／1.5／1.6／2.4／3.0／3.6／4.0／6.0 ×1e-2）幾乎單調，只有 C1（1e-3×20）離群。位移模型未被推翻；F3（3e-2×1）、F4（1.5e-2×2）是直接檢驗。
**單一 seed；舊 run 沒有逐題資料；`results/runs.jsonl` 是權威來源（6 個 run 的 /tmp log 被 WSL 清掉）。**
**新程式（91f4731）**：`write_fewshot`（把事實放在 5-shot 評測提示內寫入，只對答案算 loss；動機是探測裡 bare loss 已 0.002 而 eval ctx loss 仍 1.16）；待 H1／H2／H3 檢驗。
**新程式**：`sparse_adam`（TF-IDF 遮罩 + AdamW、每批重建優化器、可選 `sparse_df_source=stream`），b81fb07；針對上述共用 slot 覆寫。尚未在 GPU 上跑。
**下一步（待使用者決定）**：見 §13.4。

**（原計畫，已執行）事實流重跑**：`memory_adam` 在 1000 筆事實流上用 lr 3e-3 與 1e-2 各跑一支（scope=all，其餘照 §3.6）。兩支都跑的理由：事實流每題只有 4 步（探測是 100 步），per-fact 曝光少約 25 倍，3e-3 可能偏小；1e-2 在探測裡 ctrl 傷害較大，但在 4 步內走不到那個區段，兩者要並排看。

事先訂定的判讀表（增益為 1000 筆最終點；基準：full FT 1e-6 +23.8、LoRA +3.6；NQ 下降與 GSM8K NLL 的基準見 §7；閾值是我訂的，使用者可改）：

| 結果 | 結論 | 下一步 |
|---|---|---|
| 增益 ≥ +10，NQ 下降 ≤ 5%，GSM8K NLL 變化 ≤ +0.02 | 分支在事實流存得下且不傷模型 | 重新設計階段 4 的贏的標準（P9）；再評估 P1b |
| +3.6 ≤ 增益 < +10 | 勝過 LoRA、未達 full FT | 與 LoRA 同增益內插比 NQ 下降（LoRA 在 +3 為 12.7%），再看四等分是否隨批次累積 |
| 兩個 lr 增益都在 ±1 內（CI 跨 0） | 每題 4 步仍不夠，或寫入不是只靠步長 | 試 `update_steps_per_batch` 加到 8、16（先 dry-run，LoRA 在 8 步以上會崩，分支未知）；仍無效則檢討輸出尺度、掛載層 |
| 四等分增益早高晚低 | 後寫入蓋掉先前事實 | 寫入規則（H1）：Adam 加 TF-IDF 遮罩，或熱門 slot 降步長 |
| NQ 下降 > 15% 或 GSM8K NLL 變化 > +0.1 | 傷到共用 slot | 同上，並降低 lr |

**之後**：依學習率掃描結果決定寫入方式與掛載設計 → 實作並驗證 P1b 的「分數門檻啟用」成長 Bank（或確認加法式的遺忘可接受）→ 補階段 4 的新指標（P11）→ 移植 `growth_controller`（P2）→ 重新設計階段 4 的比較與贏的標準（P9：現行協定下 full FT 無可超越，須先拉長事實流或改贏的定義）→ 升 spec 至 v3.2（閘門改寫為基準建立）。

---

## 10. 程式碼地圖與操作

### 10.1 目錄

| 路徑 | 用途 |
|---|---|
| `spec/come_spec_v3.md` | 實驗規格（規範性） |
| `configs/qwen05b_4090.yaml` | 預設：單 Bank、C=1（靜態 sparse memory 基礎設定） |
| `configs/qwen05b_4090_c2.yaml` | 消融：C=2（未跑） |
| `configs/qwen15b_4090.yaml` | 階段 1 NQ 門檻過不了時的備用骨幹 |
| `src/config.py` | `Config`、型別轉換、合法性斷言 |
| `src/backbone.py` | 載入骨幹；dry-run 用隨機小 Qwen2 與 byte tokenizer |
| `src/parallel_mount.py` | 並聯掛載、凍結骨幹、分支開關與存取 |
| `src/dynamic_bank_pool.py` | `ExpertBank`、`DynamicCoEPEERLayer`（基底池全域 Top-k + 加法式成長 Bank）、`add_bank` |
| `src/bank_initializer.py` | `add_bank` 的冷啟動（子鍵播種、`w_up` 歸零） |
| `src/routing_utils.py` | 因果視窗、query norm |
| `src/data.py` | 固定資料協定、sha256 驗證、LM 批次串流、提示格式 |
| `src/evaluate.py` | QA F1、GSM8K NLL、背景 loss、路由計數與集中度、配對 bootstrap |
| `src/continual.py` | 階段 3：事實批次、LoRA、TF-IDF slot 選擇、梯度遮罩、各方法設定 |
| `src/runlog.py` | CLI 與結果寫入（dry-run 只寫 `dry_run.jsonl`） |
| `scripts/prepare_data.py` | 一次性凍結資料 |
| `scripts/eval_baseline.py` | 階段 1 |
| `scripts/mount_and_warmup.py` | 階段 2 |
| `scripts/routing_report.py` | 從既有 checkpoint 重算路由集中度與門檻 |
| `scripts/continual_update.py` | 階段 3：以一種方法寫入事實流 |
| `scripts/compare_stage3.py` | 階段 3 彙總、healthy branch、同增益內插 |
| `scripts/diagnose_sparse.py` | sparse 診斷（慎用，見 P7） |
| `scripts/overfit_probe.py` | 單批過擬合探測：同一批事實訓練多步，看方法存不存得下、評測提示讀不讀得到 |
| `tests/` | 56 個單元測試 |
| `run.sh` | 啟動器（設 `USE_TF=0`、`PYTHONUNBUFFERED=1`） |

### 10.2 常用指令（4090 機器為 WSL，一律用 `./run.sh`）

```bash
./run.sh -m pytest -q tests                                  # 應為 62 passed
./run.sh scripts/prepare_data.py                             # 只跑一次（已完成）
./run.sh scripts/eval_baseline.py                            # 階段 1
./run.sh scripts/mount_and_warmup.py                         # 階段 2，存 checkpoints/qwen05b_base_warmup.pt
./run.sh scripts/routing_report.py checkpoints/qwen05b_base_warmup.pt
./run.sh scripts/continual_update.py --method full_ft --override update_lr_full_ft=1.0e-6 --tag lr1e-6
./run.sh scripts/compare_stage3.py [--targets 3,10,20]
./run.sh scripts/continual_update.py --method memory_adam --save-branch --tag X ...   # 另存 checkpoints/<run_id>_final.pt
./run.sh scripts/continual_update.py --method sparse_adam --override sparse_df_source=stream --override update_lr_sparse_adam=3e-3 --tag X   # TF-IDF 遮罩 + Adam，每批重建優化器
./run.sh scripts/diagnose_branch.py --final checkpoints/<run_id>_final.pt         # 分支輸出尺度、slot 共用、位址漂移、劑量反應
```

所有腳本都支援 `--dry-run`（隨機小模型、合成資料、CPU 數秒內跑完，只驗證程式路徑，數值無意義）與 `--override key=value`。方法選項：`full_ft`、`lora`、`sparse_memory`、`memory_adam`、`backbone_ft`；掃描時用 `--tag` 區分 run。

### 10.3 產物與慣例

- `results/runs.jsonl`：正式結果；`results/dry_run.jsonl`：dry-run；`results/before_cache_*.json`：寫入前快取（皆不進版控）。
- `checkpoints/<run_id>_warmup.pt`：分支權重、每 slot 背景存取次數、config（不進版控）。
- 腳本在門檻未過時以 exit code 2 結束；dry-run 一律以 0 結束。
- 開發機（Windows）的 `.venv` 是 CPU 版 torch，只用於測試與 dry-run；4090 機器需自行安裝 CUDA 版。
- 推送 GitHub 時要用 `ufocash16785` 帳號；Windows 認證管理員曾快取錯誤帳號造成 403，清除快取憑證後重推即可。

### 10.4 在新的開發機上重建環境（Windows，CPU 即可）

```
git clone https://github.com/ufocash16785/come.git
cd come
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install transformers datasets numpy pyyaml pytest
.venv\Scripts\python -m pytest -q tests                                   # 應為 56 passed
.venv\Scripts\python scripts/overfit_probe.py --method memory_adam --dry-run
```

不進版控、所以新機器上**不會有**的東西：`data/*.jsonl`（只有 `data/manifest.json` 在 repo）、`checkpoints/`、`results/*.jsonl`、寫入前快取。它們都在 4090 機器上；開發機只做測試與 dry-run，不需要它們。前一台開發機用的是 torch 2.15（CPU）、transformers 5.24.1。

### 10.5 其他 repo

| repo | 狀態 | 可取用 |
|---|---|---|
| `ufocash16785/dynamicn` | 唯讀參考 | `src/growth_controller.py`（成長觸發）、`scripts/train_dynamic_stage4.py`（階段 4 編排草稿，依賴舊骨幹，需重寫） |
| `ufocash16785/coepeer` | 已停用 | 無；僅留作 v1 歷史 |

---

## 11. 已淘汰項目（不要再找，也不要再用）

| 項目 | 淘汰原因 |
|---|---|
| 從頭訓練的 GPT-lite（d=512、8 層、vocab 32000）與 `ffn_type ∈ {dense, moe, coe, peer, coe_peer}` 統一骨幹 | v1 Stage 0 無資訊量；預訓練模型才有舊知識可忘 |
| 粗粒度 MoE／CoE 對照層、對齊 `ZihanWang314/coe` 與 `lucidrains/PEER-pytorch` 的設計 | 本專案自行實作 PEER，不依賴也不比對這兩個 repo |
| 合成多跳推理資料、TinyStories / FineWeb-Edu 混合語料 | 改用固定公開協定（TriviaQA / NQ / GSM8K / DCLM） |
| v1 漏斗掃描（Stage 0–3、Tier 1A / 1B、N × C 網格、seed 規劃、75–100 GPU-hr 預算） | 由 §5 的階段取代 |
| v1 Promotion Gate 與放大到 `facebookresearch/memory` 373M（Lingua） | 擱置；未列入現行計畫 |
| v1 `RoutingHealthCallback`（使用率 < 50% 或 Jaccard > 0.85 止損） | 由 §5 的路由崩潰門檻取代 |
| v1 單一固定網格設定 `n_experts`、N = 262144 與 `phase2_cloud` 雲端設定 | 由 `bank_grid_sides` 取代（單一 Bank `[256]` 是特例） |
| v1 相對激活比分數 `(f_new+ε)/(f_base+ε)`、`sparse_update_ratio ρ`、`update_scope`、`selection_metric` | 現行 baseline 用 TF-IDF 與 `top_t` |
| `expert_dim > 1`（微專家隱藏神經元數） | 未實作，只做單神經元 |
| v2 的 Stage 4A / 4B / 4C（20 輪、依賴 v1 的 `N=4096` checkpoint） | 需依 §9 重新設計 |
| `use_torch_compile` | 未實作 |

---

## 12. 參考文獻

1. He, X. O. (2024). Mixture of A Million Experts (PEER). arXiv:2407.04153.
2. Wang, Z. et al. (2025). Chain-of-Experts. arXiv:2506.18945.
3. Berges, V. et al. (2024). Memory Layers at Scale. arXiv:2412.09764.
4. Lin, J. et al. (2025). Continual Learning via Sparse Memory Finetuning. arXiv:2510.15103.（TriviaQA → NQ 協定、TF-IDF slot 選擇；其 1.3B 預訓練模型數字**不可**與本專案併排）
5. Goyal, S. et al. (2026). Improving Sparse Memory Finetuning. arXiv:2604.05248.（Qwen2.5-0.5B 改裝；本專案改用並聯掛載而非替換 FFN）
6. arXiv:2605.03229. Sparse Memory Finetuning as a Low-Forgetting Alternative to LoRA and Full Finetuning.

---

## 13. 協作流程與交接當下的狀態（換機接手先讀這裡）

### 13.1 誰做什麼

- **使用者**：決定方向；在兩邊之間傳話。
- **開發機上的 Claude**（接手者）：判讀回報、改程式、在 CPU 上跑測試與 dry-run、推送到 `ufocash16785/come`、更新本文件。**看不到 4090 的原始輸出**，只看得到使用者貼過來的回報。
- **寶兒姐**：4090（WSL）機器上的 agent，透過 Telegram 對話。負責拉最新版、實跑、回報數字。她不改架構、不自己開新的實驗軸；曾直接提交過 `run.sh` 與 `data/manifest.json`，所以**推送前一律先 `git pull --rebase`**（有未提交的修改時會失敗，先 commit）。

### 13.2 一輪的流程

1. 使用者貼上寶兒姐的回報。
2. 判讀：先對照本文件事先訂定的判讀表，再說哪裡同意、哪裡不同意。寶兒姐的結論常常說得比資料能支持的更滿，要回到數字自己推一次；自己先前說錯的也要明講更正。
3. 需要時改程式 → 測試 → dry-run → commit → `git pull --rebase` → push → 更新本文件（§0、§6、§7、§9 與測試數）。
4. 給使用者：結論、改了什麼、下一步要跑的指令、**事先訂定的判讀表**。
5. 使用者說「貼進輸入框」時，把給寶兒姐的訊息貼進瀏覽器裡 Telegram 網頁版該對話的輸入框，**不要送出**，使用者自己送。訊息固定包含：判讀、已修內容與 commit、要執行的指令（含預期的 commit 與測試通過數）、要回報的項目、判讀表、以及「跑完先回報，不要自己開新軸」。

### 13.3 慣例

- 回覆使用者與本文件用繁體中文；程式、註解、commit message 用英文。
- 只在 CPU 上驗證過的東西要明講「只做過 dry-run」。dry-run 的數值沒有意義，只驗證程式路徑。
- 新實驗先寫判讀表再跑，結果回來後照表判讀；表上沒有的結果要明說，不要硬套。
- 資料協定（`data_seed`、各集合大小、manifest）是凍結的。任何會改動它的提案都要升 spec 版本，並先問使用者。
- 修補多行程式時，把修補腳本寫成檔案再執行，不要用 shell heredoc 內嵌（引號會出錯）；Windows 主控台是 cp950，印非 ASCII 內容用 `!a`。

### 13.4 交接當下（2026-12-01，已更新）

- **學習率掃描已回報並判讀**（§6 P3）：測試 56 passed、step 0 F1 為 35.0、tok 5.4，三項檢查都過。步長是主因；探測下 3e-3 可用，1e-2 起傷共用 slot。
- **（2026-12-02 夜間）使用者睡前授權兩邊直接來回；佇列：C1（values，1e-3×20）、C2（values，3e-3×8）、D1／D2（sparse_adam，stream／background df，3e-3×20）。結果回來時對照各自事先訂的判讀表（見對話紀錄與 §9）。**
- **（再更新）20 步 × 3e-3 已跑完，觸發止損**（§9）：增益 −11.94、NQ −63%、GSM8K NLL +0.55。步數軸兩端都不可用；不再加步數。等使用者決定下一步（診斷：存分支狀態並量輸出尺度與 slot 重疊；或 scope=values 對照；或 P1b 的門檻啟用設計）。
- **事實流 3e-3、1e-2 已跑完並判讀**（§9）：增益 ±1 內，1e-2 傷 NQ（−1.71，CI 不含 0）。**等使用者決定下一軸**：寶兒姐提議 `update_steps_per_batch` 8（再看 16）；我的意見見 §9 末與對話，傾向單跑 20 步 × 3e-3，因為 8 步預期仍在雜訊內、做不出有資訊量的結果。
- 以下為換機當時的舊紀錄，僅供對照：

- **已送給寶兒姐、尚未收到回報**：`overfit_probe` 的學習率掃描（§9 的五支指令），以及 `8caa0c7` 的兩項驗證。
- **回報回來時先檢查三件事**：
  1. 測試是否 56 passed（上一版在有 CUDA 的機器上有 2 個失敗，已修，未在 GPU 上驗證）。
  2. 探測第 0 步的 F1 是否仍是 35.0。不是的話，代表 `eval_qa` 停止條件的修改動到了計分，要先修這個，其他數字都不能用。
  3. `tok` 是否降到個位數（停止條件修改生效）。
- 然後照 §9 的判讀表決定下一步。
- **尚未動手、等結果才做**：事實流用新學習率重跑 `memory_adam`；階段 3 閘門改寫為「基準建立」並升 spec 至 v3.2；P9 的協定加長；P1b 的成長 Bank 設計；移植 `growth_controller`。
