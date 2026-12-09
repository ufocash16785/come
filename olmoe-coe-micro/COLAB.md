# Running on Google Colab (OLMoE CoE micro-expert pilot, spec v1.2)

Repo: `ufocash16785/come`, branch **`v6`**, subdirectory `olmoe-coe-micro/`.

## 0. GPU requirement (read first)

| GPU (Colab) | VRAM | what runs |
|---|---|---|
| A100 40GB / L4 24GB (Pro) | 24-40 GiB | everything, including Stage 1 training |
| T4 (free) | 15 GiB | **Stage 0 checks only** (`stage0b_functional_ppl.py`). Stage 1 training OOMs. |

Measured on the local RTX 4090 (24 GiB): Stage 1 training peak **17.1 GB** (bf16 model
13.2 GB + trainable layer-8 copy + grads + 8-bit Adam states + one checkpointed gather chunk).
Stage 0 / Gate 0 inference peaks at 16.1 GB.

## 1. Setup (one cell)

```bash
!git clone https://github.com/ufocash16785/come.git -b v6 /content/come
%cd /content/come/olmoe-coe-micro
!pip -q install -r requirements.txt
!python -c "import torch; p=torch.cuda.get_device_properties(0); print(p.name, round(p.total_memory/2**30,1),'GiB  sm_%d%d'%(p.major,p.minor))"
```

The model is public (`allenai/OLMoE-1B-7B-0125`); no HF token needed. First download is
**26 GB** (the repo ships fp32 shards; it is cast to bf16 at load), so allow a few minutes
and keep the runtime alive. Everything caches under `~/.cache/huggingface`.

## 2. Fast sanity checks (seconds each, no 7B load)

```bash
!for a in micro_lossless micro_flat micro_coe orig; do python stage1_train.py --tiny --arm $a --steps 5 --tag tiny; done
```
Each arm must print `DONE` with a finite loss and non-zero gnorm. `micro_lossless` must be
frozen (`trainable params = 0.00M`).

## 3. Stage 0 / Gate 0 reproduction (about 3 min with the model cached)

```bash
!python stage0b_functional_ppl.py          # fp32 equality, L8 ULP, PPL equivalence
```
Expected: `GATE0_v1.1: PASS` with `rel_err ~5.4e-07`, `L8 0.25 ULP`, PPL delta `+0.0007`.

## 4. Stage 1 (3 arms, ~1-3 h on A100/L4)

```bash
!bash run_stage1.sh              # orig, micro_flat, micro_coe; 1000 steps each; then Gate 1
# quick shakedown first:
!STEPS=100 bash run_stage1.sh
```

Per-arm logs land in `logs/stage1_<arm>.log`, metrics in `results/stage1_<arm>.json`,
and `stage1_gate.py` prints the Gate 1 verdict plus the honest-reading block
(start-point asymmetry, own-improvement column, jaccard baseline).

Colab kills long sessions. To survive that, run each arm in its own session and keep the
`results/*.json` files (download them or commit them back); `stage1_gate.py` only needs the
three JSONs to evaluate.

## 5. What the numbers mean (do not over-read)

- The arms do **not** start from the same PPL. `micro_flat` (top-128 with a broadcast
  router = 8 whole coarse groups) starts equal to the original; `micro_coe` starts ~0.8
  worse because its step 1 is top-64 (half the original active width). Gate 1 c1 compares
  final values, so always read the own-improvement column next to it.
- `step1<->step2 jaccard` is already ~0.07 before training (step-2 router is
  broadcast + 0.01 noise, nearly disjoint from step 1), so `jaccard < 0.70` passes
  trivially; use the *change* during training, not the absolute value.
- Gate 1 c2 uses a paired bootstrap over the identical 50 validation windows; the stored
  per-window NLL is what makes that possible. A delta without its interval is not a result.

## 6. Known cost/limits

- Micro layer forward is per-token gather (`K*S x d_micro x H` = 33.6 MB per token per
  tensor). Training therefore needs per-chunk activation checkpointing; without it autograd
  retains ~205 GB of gathered weights for a 2048-token step (that was the first OOM here).
- A grouped/dispatch implementation (loop over the 64 coarse experts, select only the
  requested slices) would cut both memory and time several-fold; not implemented yet.
- `--dtype auto` picks bf16 on sm80+ and fp16 on T4; fp16 training is unverified.
