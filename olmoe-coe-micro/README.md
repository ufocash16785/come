# olmoe-coe-micro — CoE micro-expert pilot (Stage 0)

Implementation of `olmoe_coe_micro_pilot_spec.md` v1.0 on a single RTX 4090 (WSL2),
model `allenai/OLMoE-1B-7B-0125` (16 layers, 64 experts/layer, I=1024, H=2048, top-8).

Nothing here touches `~/projects/come_new`. The uploaded verification script is kept
**byte-identical** under `vendor/` (md5 `1a36432dd75ee85d5af4a3a98f788750`, printed at
the start of every run).

## Layout

```
vendor/verify_olmoe_lossless_split.py   uploaded script, unmodified
spec/olmoe_coe_micro_pilot_spec.md      pilot spec v1.1 (v1.0 Gate 0 superseded -- see spec §0)
stage0_gate.py                          v1.0 Stage 0: bf16 vs fp32-accumulation variants
stage0b_functional_ppl.py               v1.1 Gate 0: fp32 equivalence, L8 ULP, PPL equivalence
results/stage0_gate.json                v1.0 metrics
results/stage0b_ppl.json                v1.1 Gate 0 metrics
logs/                                   run logs
```

## How to run

```bash
cd ~/projects/olmoe-coe-micro
USE_TF=0 PYTHONUNBUFFERED=1 python3 -u stage0_gate.py --layer-idx 8 --slices-per-expert 16
```

Modes compared (identical math, only accumulation dtype changes):

- `bf16` — the vendored forward (pure bf16 accumulate); reference
- `fp32_weighted_sum` — `micro_out` stays bf16, weighted sum over `K*S` in fp32, cast at exit
- `fp32_down_proj` — additionally the down-projection partial sums in fp32
- `fp32_layer` — spec §1.1: hidden states + all expert math in fp32, weighted sum fp32,
  one cast to bf16 at layer exit (routing kept as in the original) — the mode Gate 0 names
- `fp32_layer_router` — `fp32_layer` + router linear/softmax/topk in fp32

## Measured Stage 0 result (2026-12-08, 22 tokens, layer 8, S=16, 1024 micro-experts)

```
mode                        L8 max      ULPs  exact%   logit max  logit mean   argmax  argmax-x L9+ slot
bf16                    1.5625e-02      1.00   35.62  1.1123e+00  3.6837e-02    21/22     20/21    96.59%
fp32_weighted_sum       1.5625e-02      1.00   35.62  1.1123e+00  3.6729e-02    21/22     20/21    96.92%
fp32_down_proj          1.5625e-02      1.00   39.23  1.1279e+00  3.6042e-02    21/22     20/21    95.86%
fp32_layer              1.5625e-02      1.00   29.31  1.9961e+00  4.6365e-02    20/22     20/21    94.56%
fp32_layer_router       1.5625e-02      1.00   27.43  1.0586e+00  3.8750e-02    21/22     21/21    96.43%
```

Per-layer downstream routing (slot_match % / token_all8_match %):

```
mode                    L9              L10             L11             L12             L13             L14             L15
bf16              98.86/ 90.91    99.43/ 95.45    94.32/ 95.45    95.45/100.00    98.86/100.00    94.89/ 90.91    94.32/100.00
fp32_weighted_sum 98.86/ 90.91    99.43/ 95.45    95.45/ 95.45    95.45/100.00    98.86/100.00    96.02/ 90.91    94.32/100.00
fp32_down_proj    97.73/ 90.91    96.02/ 95.45    95.45/ 95.45    94.89/ 95.45    96.59/100.00    96.59/ 95.45    93.75/ 95.45
fp32_layer        96.02/ 95.45    97.16/ 86.36    92.61/ 86.36    94.32/ 95.45    94.89/ 95.45    95.45/ 95.45    91.48/ 95.45
fp32_layer_router 98.86/100.00    98.86/ 90.91    96.02/ 90.91    94.89/100.00    98.86/ 90.91    96.02/ 90.91    91.48/ 95.45
```

Throughput / VRAM (22-token batch, 3 repeats, latency-dominated — not a throughput benchmark):

```
baseline (original layer 8)   367 ms/forward   59.9 tok/s   peak 13 987 MB
split modes (all five)      358-365 ms/forward  60-61 tok/s  peak 16 115-17 535 MB
```

### Gate 0 verdict under spec v1.0: FAIL (all three criteria) — superseded by v1.1

The `1e-3..1e-4` band is a spec error: it is more than an order of magnitude below one bf16
ULP (`1.5625e-02` at `|out|max = 3.078`), so no implementation can reach it. Spec v1.1
replaces it; keep this table as the evidence for the amendment.

1. `L8 max_abs_diff` must fall to 1e-3..1e-4 → measured **1.5625e-02 in every mode**,
   including full fp32 accumulation. This band is unreachable: the reference is itself a
   bf16 GEMM output, so a more accurate fp32 value is not closer to it. The residual is
   exactly 1 bf16 ULP at the max-magnitude element (`|out|max = 3.078`).
2. Downstream avg `slot_match` must improve → 94.56% (fp32_layer) vs 96.59% (bf16): it gets
   *slightly worse*, not better. All five modes sit inside 94.6-96.9%, i.e. noise on 22 tokens.
3. `argmax_match` excluding ties must be 100% → 20/21 for the mode the gate names. Only
   `fp32_layer_router` reaches 21/21, a one-token difference, while its exact% is the worst
   (27.43) and its downstream slot_match is lower than bf16's. Not a real margin.

### Kill-criterion follow-up (spec §4, "check for products not raised to fp32")

Done exhaustively: gate/up projection, `silu`, `up` product, down projection, cross-expert
weighted sum, and (in `fp32_layer_router`) the router linear are all fp32. The L8 diff does
not move. The floor is not a missing cast — it is the fp32-to-bf16 rounding of a reordered
reduction: in fp32 the split and the original differ by 9.54e-07 (relative 3.1e-07, same
input/weights), and that is enough to flip the final bf16 rounding by one step on ~2/3 of
elements. `fp32_layer` is *worse* on exact% (29.31) than plain bf16 (35.62) because it
computes a more accurate number than the bf16 kernel produced.

### What is verified lossless

- fp32 layer equality: 9.54e-07 absolute / 3.1e-07 relative, router logits bit-identical.
- fp32 dry-run full model: 2.38e-07.
- bf16 deployment: <= 1 ULP at the layer output; logits mean error 3.68e-02 (~0.18% of
  max|logit| = 20); downstream routing agreement 94.6-96.9% per layer.

### Proposed amendment to Gate 0

Replace the 1e-3..1e-4 band and the all-argmax requirement with:
(a) fp32 reference equality <= 1e-5 (measurable, and it is what "lossless split" means),
(b) bf16 residual reported in ULP (<= 1 ULP) plus exact%,
(c) deployment metrics: downstream routing agreement, logits relative error, peak VRAM.
See also skill `moe-lossless-split-verification`.

## Gate 0 under spec v1.1 (adopted) — PASSED

Spec v1.1 defines Gate 0 as fp32 equivalence + L8 ULP bound + functional (PPL) equivalence,
and switches the deployment mode to `bf16` expert compute **with fp32 routing**.

```bash
USE_TF=0 PYTHONUNBUFFERED=1 python3 -u stage0b_functional_ppl.py   # ~3 min incl. 2 min load
```

Validation set: `Salesforce/wikitext` `wikitext-2-raw-v1:test`, deterministic prefix,
50 x 512 = 25,600 tokens (25,550 scored). The micro-expert layer is token-chunked
(`--chunk 32`) — a 512-token sequence unrolled at once needs ~51 GB for the gathered weights.

```
orig                PPL 8.758001
bf16 (bf16 router)  PPL 8.761787   dPPL +0.003787 (+0.0432%)  nll CI95 [-4.8e-05, +9.1e-04]  L8 0.75 ULP  abs 4.6875e-02
bf16 + fp32 router  PPL 8.758699   dPPL +0.000698 (+0.0080%)  nll CI95 [-4.0e-04, +5.3e-04]  L8 0.25 ULP  abs 1.5625e-02
G0.a fp32 equality  rel_err 5.431e-07, max_abs 1.669e-06, router logits diff 0.0
```

| check | threshold | measured | verdict |
|---|---|---|---|
| G0.a fp32 rel_err | < 1e-5 | 5.431e-07 | PASS |
| G0.b L8 max | <= 2 ULP | 0.25 ULP (abs 1.5625e-02) | PASS |
| G0.c PPL delta | <= 0.02 and < 0.2% | +0.000698 (+0.0080%) | PASS |

Two runs produced identical PPL to six decimals (deterministic corpus, no shuffle). The paired
per-window NLL delta CI straddles 0, so the honest statement is "no detectable difference at
50 windows", not "proven identical". fp32 routing is a real improvement over bf16 routing:
absolute L8 residual 1.5625e-02 vs 4.6875e-02 (1/3), PPL delta 0.000698 vs 0.003787, and
1.4 GB less VRAM than full-fp32 compute.

**Stage 1 is unlocked** (Orig vs Micro-Flat C=1 vs Micro-CoE C=2); it needs the training
harness, the recovery corpus, and a VRAM pre-flight (8-bit Adam / checkpointing) before
launching.

## Stage 1 (spec v1.2) — harness ready, preflight measured, not yet run to completion

`stage1_train.py` implements the four arms (`orig`, `micro_flat`, `micro_coe`,
`micro_lossless`), `free_micro` routing, the CoE chain `h2 = h1 + gamma2*step2(h1)`,
Switch-style load balancing, 8-bit Adam (bitsandbytes), optional gradient checkpointing,
token chunking, and reports val PPL, GSM8K answer-token NLL, routing usage, step1/step2
jaccard, peak VRAM and tokens/s. `stage1_gate.py` evaluates Gate 1 including a paired
bootstrap over the identical validation windows.

Preflight on the local RTX 4090 (real weights, batch 4 x 512 tokens):

```
arm=micro_coe C=2 topk/step=64 S=16 chunk=16
trainable params = 406.85M   (402M experts + 2 x 1024x2048 routers)
peak VRAM = 17.1 GB          step time = 5.6-7.6 s
step-0: val_ppl 9.5690  gsm8k_nll 7.0423
        union coverage 100%  effective count 77.59%  top1% share 2.62%  jaccard 0.0669
```

**OOM that had to be fixed first (worth knowing before anyone re-runs this):** the micro
layer gathers `K*S x d_micro x H` weights per token (33.6 MB per token per tensor).
Inference (Gate 0) is fine, but in training autograd retains every gathered tensor, so a
2048-token step would need ~205 GB and dies with `CUDA out of memory` inside `_expert_sum`
of the second CoE step. Fix: activation-checkpoint each chunk (`torch.utils.checkpoint`,
`use_reentrant=False`) so only one chunk is alive and the gather is recomputed in backward.
Training chunk defaults to 16.

**Two reading caveats for Stage 1 results (already flagged to the spec owner):**
1. The arms do not start from the same PPL. `micro_flat` (top-128 with the broadcast router =
   8 whole coarse groups) starts equal to the original; `micro_coe` starts ~0.8 worse because
   step 1 selects top-64 = half the original active width. Gate 1 c1 compares final values,
   so read the own-improvement column beside it.
2. `step1<->step2 jaccard` is already 0.067 before training (step-2 router = broadcast +
   0.01 noise, nearly disjoint), so the `< 0.70` criterion passes trivially; use its change
   during training instead.

Run on Colab (or any >=19 GiB GPU): see `COLAB.md`, or `bash run_stage1.sh`.

## Stage 1 first results (1000 steps, RTX 4090) and the corrections they forced

| arm | trainable | peak VRAM | train time | val_ppl | GSM8K answer-NLL |
|---|---|---|---|---|---|
| `orig` | 402.78M | 15,465 MB | 22.6 min | 8.7580 -> **7.5246** (-1.2334) | 8.0540 -> 8.1957 |
| `micro_coe` (C=2, top-64/step) | 406.85M | 17,137 MB | 94.9 min | 9.5690 -> **8.0987** (-1.4703) | 7.0423 -> 7.0778 |
| `micro_flat` (C=1, top-128) | 404.75M | retry | retry | (first attempt crashed) | - |

Corrections to earlier claims in this README:

1. **Only `orig` starts on the baseline.** `micro_flat` starts at 9.5457, not 8.758: the free
   router is 1024-way, so its top-128 weights are not the original 8-group weight split, even
   though it selects the same 8 coarse groups. `micro_coe` starts at 9.5690 (step 1 = top-64 =
   half width). So Gate 1's `c1` compares final values across arms that begin ~0.8 apart —
   read the own-improvement column beside it (orig -1.23, coe -1.47).
2. **Gate 1 FAILED on c1** (`+0.574` vs Orig, and the `> +0.5` kill threshold tripped), while
   the CoE arm actually improved *more* than orig. The gap is the start-point asymmetry.
3. **The chain did not form.** After 1000 steps: step1/step2 jaccard 0.0669 -> 0.0628
   (random-overlap expectation is 6.25%), load-balance aux oscillates 2.23-2.49 without
   converging, router gradient norm 0.07 vs 0.86 for orig, effective-count 77.6% -> 76.8%.
   So the second step stayed an unrelated half-width expert scaled by 0.1; CoE's gain came
   from expert fine-tuning, not from the chain.
4. **`micro_flat` needed `--chunk 8`.** Its K=128 gather is 2x the bytes of CoE's K=64; at
   chunk 16 the backward died with `RuntimeError: CUDA driver error: unknown error`
   (peak would be ~3.2 GB per live gather chunk). VRAM at chunk 8: 18.8 GB.

## Spec v1.3 arm: `micro_coe_v13` (same start, live second step)

```bash
python3 -u stage1_train.py --arm micro_coe_v13 --steps 500 --chunk 8 \
    --batch 4 --seq-len 512 --grad-checkpointing
```

What it changes (all three needed together):

- `gamma2` becomes a learnable parameter **initialised at 0** -> at init the layer output is
  exactly `h1`, so the arm starts on the same PPL as `orig` instead of ~0.8 behind.
- step 1 goes back to `top_k=128` (iso-compute lives in step 1, same width as `micro_flat`).
- step 2 router initialises as an exact copy of step 1 (no noise), so the chain starts nested
  and can only differentiate through training.

Standing caveat this does **not** fix: `orig` fine-tunes 64 pretrained experts while the micro
arms fine-tune 1024 slices of them with a fresh 1024-way router, so trainable counts match
(403M vs 407M) but the *parametrisation* differs.

New routing metric: with unequal step widths, jaccard is bounded by `k2/(k1+k2)`, so
`mean_step2_covered_by_step1` (share of step-2 selections already covered by step 1) is
reported alongside it.
