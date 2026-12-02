"""CoME v3 architecture diagram, final. Output: docs/come_arch.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

CJK = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
fm.fontManager.addfont(CJK)
plt.rcParams["font.family"] = ["DejaVu Sans", fm.FontProperties(fname=CJK).get_name()]
plt.rcParams["axes.unicode_minus"] = False

INK, MUTED = "#26313d", "#55677a"
PAL = {"data": ("#fdf3e0", "#c9861f"), "write": ("#e8f4fb", "#3f7fa6"),
       "back": ("#eef7ee", "#4b8b4b"), "mount": ("#f3eefb", "#7b5ea7"),
       "eval": ("#fdeef2", "#a64a6b"), "note": ("#f4f4f4", "#7a7a7a"),
       "hot": ("#ffe6e6", "#b04a4a")}

fig, ax = plt.subplots(figsize=(18.5, 11.6), dpi=150)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def panel(x, y, w, h, title, kind, sub=None):
    face, edge = PAL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.9",
                                lw=1.6, edgecolor=edge, facecolor=face, alpha=0.55, zorder=1))
    ax.text(x + 0.9, y + h - 1.6, title, fontsize=12.0, weight="bold", color=edge, zorder=3)
    if sub:
        ax.text(x + 0.9, y + h - 4.3, sub, fontsize=7.9, color=MUTED, style="italic",
                zorder=3, linespacing=1.6)


def box(x, y, w, h, title, body="", kind="data", fs=9.3, bfs=7.9):
    face, edge = PAL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.6",
                                lw=1.3, edgecolor=edge, facecolor=face, zorder=4))
    if body:
        ax.text(x + w / 2, y + h * 0.72, title, fontsize=fs, ha="center", weight="bold",
                color=INK, zorder=5)
        ax.text(x + w / 2, y + h * 0.30, body, fontsize=bfs, ha="center", color=MUTED,
                zorder=5, linespacing=1.45)
    else:
        ax.text(x + w / 2, y + h / 2, title, fontsize=fs, ha="center", weight="bold",
                color=INK, zorder=5)


def arrow(p1, p2, ls="-", color=INK, lw=1.4, rad=0.0, label=None, fs=7.8, dy=0.9, ms=11):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=6,
                                 shrinkA=1, shrinkB=3))
    if label:
        ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + dy, label, fontsize=fs, color=MUTED,
                ha="center", style="italic", zorder=7,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))


ax.text(50, 98.6, "CoME（Chain of Micro Experts）v3 系統架構", ha="center", fontsize=19,
        weight="bold", color=INK)
ax.text(50, 95.9, "凍結的 Qwen2.5-0.5B + 第 12 層並聯零初始化記憶分支　|　repo ufocash16785/come",
        ha="center", fontsize=10.8, color=MUTED)

# ------------------------------------------------------------------ ① data
panel(0.8, 38.0, 17.6, 55.0, "① 固定資料協定（凍結）", "data",
      sub="data_seed=20261201・sha256 manifest\n供 ② 寫入與 ⑤ 評測共用")
for t, b, y in [("triviaqa_new  1000", "寫入流（事實）", 79.4),
                ("triviaqa_probe  500", "沒寫入的對照", 71.0),
                ("nq_heldout  1000", "遺忘回測", 62.6),
                ("gsm8k_heldout  500", "背景能力（NLL）", 54.2),
                ("fewshot  5", "固定 5-shot 範例", 45.8),
                ("background 20000/500", "暖身、LM loss", 38.4)]:
    box(2.2, y, 14.8, 6.6, t, b, "data", fs=9.1, bfs=7.9)

# ------------------------------------------------------------------ ② write path
panel(21.2, 64.5, 57.6, 28.6, "② 寫入端（階段 3：單次通過 1000 筆事實，不重播）", "write")
box(22.7, 80.6, 18.4, 7.4, "提示格式 [決定性變項]",
    "裸 Q:/A:  |  write_fewshot  |  shots_mix 0/2/5", "write", fs=8.9, bfs=7.5)
box(43.0, 80.6, 17.4, 7.4, "loss 只算答案 token", "提示前綴不計分", "write", fs=8.9, bfs=7.6)
meth = [("memory_adam", "分支 AdamW\nscope=values", "mount", 22.7),
        ("full_ft", "骨幹+分支\n基線", "back", 34.2),
        ("LoRA", "q/v r=16\n1.08M", "back", 45.7),
        ("sparse_adam", "TF-IDF top-t\n+ AdamW", "mount", 57.2)]
for name, body, kind, x in meth:
    box(x, 67.2, 10.2, 10.6, name, body, kind, fs=9.0, bfs=7.6)
box(68.9, 67.2, 9.2, 10.6, "--save-branch", "474 MB\n_final.pt", "write", fs=8.4, bfs=7.6)
for _, _, _, x in meth:
    arrow((51.7, 80.6), (x + 5.1, 77.8), rad=0.02, lw=1.1)
    arrow((x + 10.2, 72.5), (68.9, 72.5), lw=0.9)

# ------------------------------------------------------------------ ③ backbone
panel(21.2, 48.6, 57.6, 13.4, "③ 骨幹：Qwen2.5-0.5B（全程凍結，階段 3 以 fp32 載入）", "back")
cx, prev = 22.7, None
for t, w, kind in [("token\nembedding", 8.0, "back"), ("Layer 0–11", 9.2, "back"),
                   ("Layer 12\n掛載點", 9.8, "mount"), ("Layer 13–23", 9.8, "back"),
                   ("LM head\n答案 token", 9.2, "back")]:
    box(cx, 50.6, w, 7.4, t, "", kind, fs=9.2)
    if prev is not None:
        arrow((prev, 54.3), (cx, 54.3), lw=1.2)
    prev = cx + w
    cx += w + 1.5
ax.text(50.0, 49.2, "骨幹參數不更新（唯一例外是 full_ft 基線）", fontsize=8.2, color=MUTED,
        ha="center", style="italic")

# ------------------------------------------------------------------ ④ layer 12
panel(21.2, 7.5, 57.6, 38.2, "④ Layer 12：並聯掛載（Parallel Mount）", "mount")
prev = None
for t, w, body, x in [("h（d=896）", 7.6, "", 22.7), ("cast fp32", 8.4, "", 31.5),
                      ("query 投影", 11.0, "4 heads・dim 256\nBatchnorm", 41.1),
                      ("Product Key 檢索", 12.6, "256x256 子表\n兩階段 top-k", 53.3),
                      ("PEER 專家", 11.0, "σ(w_down·x)·w_up\n每 head 8 個", 67.1)]:
    box(x, 36.4, w, 7.4, t, body, "mount", fs=8.9, bfs=7.3)
    if prev is not None:
        arrow((prev, 40.1), (x, 40.1), lw=1.2)
    prev = x + w
box(36.0, 24.4, 12.6, 7.4, "CoE 鏈（C=1）", "C=2 為消融", "mount", fs=9.0, bfs=7.6)
box(66.6, 24.4, 11.4, 7.4, "⊕  相加", "h_out = FFN + Δ_mem", "hot", fs=9.4, bfs=7.0)
arrow((69.6, 36.4), (61.5, 31.8), rad=0.16, lw=1.3, label="Δ_mem", dy=0.9)
arrow((48.6, 28.1), (66.6, 28.1), lw=1.4)
box(22.7, 12.2, 11.0, 6.8, "原 FFN", "凍結・不替換", "back", fs=9.0, bfs=7.6)
box(53.3, 12.2, 12.6, 6.8, "Dynamic Bank", "65536 slots・可 add_bank", "mount", fs=8.7, bfs=7.1)
arrow((33.7, 15.6), (66.6, 24.4), rad=-0.10, lw=1.4, label="原 FFN 輸出", dy=-2.2)
arrow((59.6, 19.0), (59.6, 36.4), rad=0.0, lw=1.1, ls="--", label="keys / values", dy=0.9, fs=7.4)
arrow((26.6, 36.4), (27.6, 19.0), rad=0.28, lw=1.2, label="h", dy=0.4, fs=7.6)
ax.text(50.2, 9.4, "w_up 零初始化 → 掛載瞬間與原模型逐位元相同（logits max|Δ| = 0；關掉分支可完全還原骨幹）",
        fontsize=8.6, color=PAL["hot"][1], ha="center", style="italic")

# ------------------------------------------------------------------ ⑤ eval
panel(80.4, 32.6, 18.8, 60.4, "⑤ 評測與診斷", "eval")
box(81.9, 83.4, 15.8, 4.8, "results/runs.jsonl", "權威紀錄・66 筆 run", "note", fs=8.6, bfs=7.2)
for t, b, y in [("新知識 F1（配對 CI）", "寫入後 − 寫入前\n同一批已寫事實", 74.4),
                ("NQ F1 Δ（配對 CI）", "1000 題逐題配對 = 遺忘", 65.4),
                ("probe F1 Δ", "沒寫入的事實（選擇性）", 56.4),
                ("GSM8K NLL", "500 題・低雜訊背景訊號", 47.4)]:
    box(81.9, y, 15.8, 7.2, t, b, "eval", fs=8.9, bfs=7.5)
box(81.9, 39.4, 15.8, 6.6, "paired_runs.py", "兩個 run 逐題配對 CI", "eval", fs=8.9, bfs=7.4)
box(81.9, 33.4, 15.8, 5.2, "diagnose_branch.py", "劑量 α・漂移・--transfer", "eval", fs=8.4, bfs=7.0)
arrow((78.8, 54.3), (81.9, 51.0), lw=1.3, label="model", dy=0.9)
arrow((78.1, 72.5), (81.9, 69.0), lw=1.1, ls="--", label="branch", dy=0.9)
arrow((20.6, 83.0), (22.7, 83.0), lw=1.5)

# ------------------------------------------------------------------ ⑥ working points
panel(0.8, 7.5, 17.6, 27.5, "⑥ 目前工作點 2026-12-02", "note")
blocks = [("M1  3e-3x8 + 混合寫入", ["+12.65｜NQ −8.3%", "dNLL +0.109", "提示穩健 net >= +13.9"], 31.0),
          ("R2  2e-3x8 純 5-shot", ["+9.67｜NQ −2.1%", "dNLL +0.047（低傷害）"], 21.4),
          ("full FT 3e-7 對照", ["+11.04｜dNLL +0.012", "配對 NQ CI 跨 0"], 13.2)]
for title, lines, ytop in blocks:
    ax.text(2.2, ytop, title, fontsize=8.8, weight="bold", color=INK, zorder=5)
    y = ytop - 2.2
    for ln in lines:
        ax.text(2.2, y, ln, fontsize=7.6, color=MUTED, zorder=5)
        y -= 1.8

fig.savefig("/home/cash/projects/come_new/docs/come_arch.png", bbox_inches="tight", facecolor="white")
print("ok")
