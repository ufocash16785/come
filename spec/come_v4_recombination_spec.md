# CoME v4 設計規格書：微專家重組與有序鏈式記憶（Compositional Reordering of Frozen Micro-Experts）

> **設計定位**：本規格回到專案最初的核心直覺——**不覆寫舊微專家權重、改以「重新排序與重組（Reordering & Recombination）」既有的微專家鏈來吸收新知識**。它修正了 v3（`handover.md`）退化為「`C=1` 單步平行查表 ＋ 直接改寫 `w_up/w_down`」導致失去結構隔離與非交換性的問題。

---

## 1. 為什麼 v3 偏離了初衷？（診斷與轉向）

回顧 v3 的實測，微專家分支會退化成「全域 adapter」且難以贏過低學習率 Full FT，根源在於兩個與初衷相悖的選擇：

1. **改寫「值（Values）」而非「順序（Order）」**：v3 鎖死路由、直接訓練 `w_up` 與 `w_down`（248 筆事實就改動了 `54.85%` 的分支權重），本質上仍是**覆寫參數**，而非重組既有微專家。
2. **`chain_depth = 1` 讓「重排序」失去數學意義**：加法具有交換律（$e_A(x) + e_B(x) = e_B(x) + e_A(x)$）。在單步平行加總下，微專家沒有順序之分；**唯有進入 $C \ge 2$ 的序列複合（Sequential Composition），「把同一批微專家重新排序」才會產生全新的函數轉換。**

---

## 2. v4 核心機制：凍結原子微專家 ＋ 有序鏈式程式（ReCo-PEER）

本架構稱為 **ReCo-PEER（Recombining & Reordering Chain of Micro-Experts）**，將系統明確切分為「**永不覆寫的原子基底（Frozen Basis）**」與「**可增刪的有序鏈式程式（Chain Programs）**」。

### 2.1 原子微專家基底（Frozen Micro-Expert Basis）

* **角色**：整個微專家池 $\mathcal{E} = \{e_1, e_2, \dots, e_N\}$ 視為一組固定的計算／語意原子積木，每個微專家仍為單神經元結構 $e_i(h) = \sigma(u_i^\top h)\, v_i$。
* **基底來源（二選一，解決冷啟動 span 不足）**：
  1. **語料暖身後完全凍結**：在背景語料暖身（或取自原 FFN 的 SVD / K-Means 分解初始化）後，**在持續學習階段將所有 $(u_i, v_i)$ 永久凍結**（`requires_grad = False`）。
  2. **正交基擴充（Orthogonal Basis）**：保留部分隨機正交方向的微專家作為泛用幾何基底，確保輸出空間張成（span）足以組合出新實體向量。

### 2.2 非交換有序鏈（Non-Commutative Ordered Chain, $C \ge 2$）

要讓「重新排序微專家」真正改變語意，必須利用非線性逐層複合的非交換性（$e_B(h + e_A(h)) \neq e_A(h + e_B(h))$）：

$$
h^{(0)} = h_{\text{in}}, \qquad h^{(t)} = h^{(t-1)} + \gamma_t \cdot \sum_{j \in \pi_t} w_{t,j}\, e_j\!\left(h^{(t-1)} + p_t\right), \quad t = 1, \dots, C
$$

* **$\pi = (\pi_1, \pi_2, \dots, \pi_C)$**：一條**有序的微專家索引鏈**，其中每一步 $\pi_t$ 從同一套凍結微專家池 $\mathcal{E}$ 中挑選 $k$ 個微專家。
* **步驟位置編碼 $p_t \in \mathbb{R}^d$（選配）**：為每一個鏈步加入輕量步驟向量（或獨立 `LayerNorm_t`），強化第 $t$ 步對中間狀態的對齊，讓同一批微專家在不同順序下的輸出差異更鮮明。
* **關鍵性質**：在 $C \ge 2$ 下，**哪怕只用到完全相同的兩個微專家 $\{A, B\}$，鏈條 $(A \to B)$ 與 $(B \to A)$ 算出的增量 $\Delta_{\text{mem}}(h)$ 截然不同**。

### 2.3 新知識寫入：不改舊路由，改掛「門檻觸發的鏈式程式（Chain Program）」

如果為了學新順序而去改動全域 Router（`query_proj` / `keys`），就會重演 v3 的路由漂移與舊知識遺忘。因此 v4 將新知識編碼為**獨立的「鏈式程式表（Program Table）」**，掛載在原分支旁：

1. **預設路徑（舊知識 / 未命中）**：
   給定輸入在寫入位置（如 `q+a`）的查詢向量 $q$，計算它與所有已註冊新程式鍵 $\{c_m\}_{m=1}^M$ 的最大餘弦相似度 $s_{\max} = \max_m \cos(q, c_m)$：
   * 若 $s_{\max} < \tau$（低於門檻）：**新程式完全不啟動（閘門值 $g=0$）**，只走凍結的基底路由（或維持原骨幹輸出），**對舊知識達到嚴格「零擾動、零遺忘」**。
2. **命中路徑（新知識寫入與讀取）**：
   當一批新事實到達時，不更動基底微專家，而是為這批新事實建立一組新的程式條目 $(c_m, \hat{\pi}^{(m)})$：
   * **$c_m$（定址鍵）**：該新事實 `q+a` 位置的正規化查詢向量（K-Means 或平均質心）。
   * **$\hat{\pi}^{(m)} \in \mathbb{R}^{C \times k}$（有序微專家組合）**：透過連續鬆弛（Gumbel-Softmax / Straight-Through Top-K）或軟路由權重搜尋，**從凍結微專家池 $\mathcal{E}$ 中找出一條能讓模型答對該事實的新排序鏈 $(\pi_1 \to \pi_2 \to \dots \to \pi_C)$**。
   * **門檻觸發融合**：當 $s_{\max} \ge \tau$ 時，透過平滑閘門 $g = \sigma(\kappa (s_{\max} - \tau))$（推論時可硬切換）啟用該新鏈式程式輸出。

### 2.4 原生可撤銷性（Zero-Residual Revocation）

相較 v3 需要保存 `6,440 萬` 個浮點數的權重差值才能做減法撤銷，v4 的第 $m$ 段知識撤銷只需**直接從 Program Table 移除對應的 $(c_m, \hat{\pi}^{(m)})$ 條目**：
* 不需要權重相減、不依賴線性切空間假設。
* 由於基底微專家與既有程式從未被覆寫，**撤銷擦除率理論上為 $E = 1.00$，對其他段與 NQ/GSM8K 的附帶損傷為 $0$**。

---

## 3. 核心可調變數（v4 Tunable Variables）

| 變數名稱 | 符號 | 建議掃描範圍 | 說明 |
|---|---|---|---|
| `freeze_micro_experts` | — | `true`（主實驗）, `false`（對照） | 是否完全凍結所有微專家 $(u_i, v_i)$，僅靠重組／重排學習 |
| `chain_depth` | $C$ | `2`, `3`, `4`（對照 `1`） | 有序鏈長度；`C=1` 用於驗證「無順序重排」的失敗基準 |
| `k_per_step` | $k$ | `4`, `8`, `16` | 每一步選用的凍結微專家數 |
| `reordering_mode` | — | `discrete_ste`, `soft_topk_chain`, `permutation_pair` | 鏈式重組優化方式（離散直通估計 vs. 軟鏈權重搜尋） |
| `program_routing_threshold` | $\tau$ | `0.65`, `0.75`, `0.85` | 門檻觸發高度：決定「多像新知識才啟用新排序鏈」，直接控制舊知識零干擾邊界 |
| `program_granularity` | — | `per_batch`（8 題共用）, `per_fact`（單題專屬） | 每一條新排序鏈對應的知識粒度 |
| `allow_step_scalars` | — | `false`（純重組）, `true`（重組 + 步長微調） | 關鍵消融：驗證「純重組」的表達力極限，vs. 允許調整每步混合比例 |
| `basis_init_mode` | — | `warmup_pool`, `ffn_svd_split`, `hybrid_ortho` | 凍結微專家基底的初始化來源 |

---

## 4. 科學驗證與快速止損協議（Falsification First）

延續 `handover.md` 的務實作風，**不直接上 1,000 筆全流**，先用 3 個低成本關鍵實驗驗證「重組微專家」在數學上是否成立：

### Test 1：表達力極限探測（`overfit_probe` on 8 facts，~2 分鐘）
* **設定**：完全凍結基底微專家（`freeze_micro_experts=true`），僅優化鏈式排序 $\hat{\pi}$（對照 `C=1` vs `C=2` vs `C=4`，以及 `allow_step_scalars=false` vs `true`）。
* **判準**：
  * **純重組過關**：`C >= 2` 在 `allow_step_scalars=false` 下就能把 8 題的 `eval ctx loss` 壓低、F1 拉升（而 `C=1` 做不到），證明**順序重組本身具備知識寫入的表達力**。
  * **需要基底擴充**：若 `C >= 2` 仍無法擬合 8 題，表示原暖身微專家池的幾何張成（span）不足以組合出新實體輸出，需先改用 `ffn_svd_split` 或 `hybrid_ortho` 基底重測 Test 1，而非盲目調超參。

### Test 2：位置與順序因果性測試（Order Permutation Sanity Check，~1 分鐘）
* **做法**：對 Test 1 學到的成功鏈條 $(\pi_1 \to \pi_2 \to \dots \to \pi_C)$，在完全相同的微專家集合下**刻意反轉或打亂步驟順序**（例如 $(\pi_2 \to \pi_1)$），量測該 8 題的 F1 是否大幅跌回起點。
* **意義**：確認模型是真的靠「**順序邏輯**」答對新知識，而不是退化成「只要選到這幾顆專家、不管順序都能答對」的無序集合。

### Test 3：門檻隔離 vs. 誤觸測試（1,000 筆事實流 + NQ / GSM8K，~15 分鐘）
* **對照組**：`v4 ReCo-PEER` vs. `v3 K5a (memory_adam)` vs. `Full FT 5e-7`。
* **核心指標**：
  1. **誤觸率（False Trigger Rate）**：有多少比例的 `NQ` 與 `probe` 題目在 `q+a` 位置的查詢相似度超過 $\tau$、誤觸了新程式？
  2. **非線性可撤銷性**：拔除第 1 段（248 筆）的 Program Table 條目後，直接驗證 $E = 1.00$ 且對 `NQ`、`GSM8K NLL` 與其餘段落的殘留誤差是否嚴格為 `0`。
  3. **儲存效率**：每段新知識只存稀疏的鏈索引鍵與整數序列 $(\pi_1, \dots, \pi_C)$，比較其與 v3（`6,440 萬` 浮點數）及 Full FT（`4.93 億` 浮點數）的單段儲存成本差異（預期縮小 **2～3 個數量級**）。

---

## 5. 與先前 v3 的接軌關係

* **完全複用既有資產**：`data/manifest.json` 凍結資料協定（TriviaQA / NQ / GSM8K）、`write_fewshot` / `write_shots_mix`、`write_positions=qa`、以及 `eval_qa` / `paired_runs.py` 全部沿用，不需重做資料與基線。
* **唯一必須升級的核心模組**：`src/dynamic_bank_pool.py` 需從 `C=1` 切換為支援 `C >= 2` 的序列複合與步驟位置編碼，並新增 `src/program_table.py`（門檻觸發的有序鏈式程式表）。
