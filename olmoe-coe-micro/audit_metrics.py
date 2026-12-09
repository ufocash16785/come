"""Audit two suspicious Stage 1 readings.

(1) GSM8K answer-token NLL of 7.0-8.0 nats. Is the eval pipeline broken (tokenisation /
    label shift / mask) or is the target simply impossible (a base model guessing the final
    number of a word problem)?  Three checks:
      a. boundary: does tok(prompt) equal the prefix of tok(prompt + " " + answer)?
      b. machinery: run the SAME label logic on ordinary WikiText continuation. A correct
         pipeline must reproduce the model's own val PPL (8.758 -> 2.169 nats). If it comes
         back at ~2.2, the shift/mask is right and 7-8 nats is the target's difficulty.
      c. separation: NLL(answer from its own question) vs NLL(answer borrowed from another
         question). A base model guessing numbers should show little separation.

(2) v13 step-0 mean_step2_covered_by_step1 = 0.2322 where the spec expects 1.0.
    router2 is an exact copy of router1, but step 2 routes on h1 (the step-1 output), not on
    x, so identical weights do NOT imply nested selections. Check:
      a. metric sanity: top-64 vs top-128 on the SAME input -> containment must be 1.0
      b. real data: containment(top-128(x), top-64(h1)) vs containment(top-128(x), top-64(x))
      c. chance level: k2/n_micro... expected containment under independence
"""

import json
import math
import pathlib
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stage1_train import MicroLayer  # noqa: E402

MODEL = "allenai/OLMoE-1B-7B-0125"
dev, dt = "cuda", torch.bfloat16


def nll_continuation(model, prompt_ids, cont_ids):
    """Mean NLL of cont tokens given prompt, using exactly the eval_gsm8k_nll label logic."""
    full = torch.cat([prompt_ids, cont_ids], dim=1)
    labels = full.clone()
    labels[:, : prompt_ids.shape[1]] = -100
    with torch.no_grad():
        out = model(input_ids=full, labels=labels)
    n = int((labels != -100).sum().item())
    return out.loss.item(), n


def main() -> None:
    from datasets import load_dataset

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dt, device_map=dev)
    model.eval()
    print("model loaded", flush=True)

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    n = 120
    pairs = [(gsm[i]["question"], gsm[i]["answer"].split("####")[-1].strip()) for i in range(n)]

    # ---------- (1a) tokenisation boundary ----------
    print("\n=== 1a. prompt/answer tokenisation boundary ===")
    bad = 0
    for q, a in pairs[:200]:
        p = f"Question: {q}\nAnswer:"
        pi = tok(p, add_special_tokens=False).input_ids
        fi = tok(p + " " + a, add_special_tokens=False).input_ids
        if fi[: len(pi)] != pi:
            bad += 1
    print(f"  prompts where tok(prompt) is NOT a prefix of tok(prompt+answer): {bad}/200")
    q, a = pairs[0]
    pi = tok(f"Question: {q}\nAnswer:", add_special_tokens=False).input_ids
    fi = tok(f"Question: {q}\nAnswer: {a}", add_special_tokens=False).input_ids
    print(f"  example answer={a!r} answer tokens={tok.convert_ids_to_tokens(fi[len(pi):])} "
          f"(n={len(fi)-len(pi)})")

    # ---------- (1b) machinery validated on ordinary text ----------
    print("\n=== 1b. same label logic on ordinary WikiText continuation ===")
    te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(t for t in te["text"] if t.strip()),
              return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    scores = []
    for w in range(4):
        seg = ids[:, w * 512 : (w + 1) * 512]
        for split in (128, 256):
            nll, nt = nll_continuation(model, seg[:, :split], seg[:, split:])
            scores.append((w, split, nll, nt))
            print(f"  window {w} prompt={split} cont={512-split} -> NLL {nll:.4f} nats "
                  f"({nt} tokens)")
    mean_nll = sum(s[2] * s[3] for s in scores) / sum(s[3] for s in scores)
    print(f"  pooled NLL = {mean_nll:.4f} nats -> PPL {math.exp(mean_nll):.4f} "
          f"(model val PPL is 8.7580 = 2.169 nats)")

    # ---------- (1c) correct vs borrowed answer ----------
    print("\n=== 1c. GSM8K NLL: own answer vs another question's answer ===")
    tot_own, n_own, tot_shuf, n_shuf = 0.0, 0, 0.0, 0
    for i, (q, a) in enumerate(pairs):
        p = f"Question: {q}\nAnswer:"
        pi = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        ai = tok(" " + a, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        a_other = pairs[(i + 7) % len(pairs)][1]
        ao = tok(" " + a_other, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        s1, n1 = nll_continuation(model, pi, ai)
        s2, n2 = nll_continuation(model, pi, ao)
        tot_own += s1 * n1
        n_own += n1
        tot_shuf += s2 * n2
        n_shuf += n2
    print(f"  own answer      NLL = {tot_own/n_own:.4f} nats ({n_own} tokens, "
          f"{n_own/len(pairs):.1f} tok/question)")
    print(f"  borrowed answer NLL = {tot_shuf/n_shuf:.4f} nats ({n_shuf} tokens)")
    print(f"  separation = {tot_shuf/n_shuf - tot_own/n_own:+.4f} nats "
          f"(≈0 => the metric cannot distinguish right from wrong answers)")

    # ---------- (2) routing containment ----------
    print("\n=== 2. v13 routing containment ===")
    blk = model.model.layers[8]
    micro = MicroLayer(blk.mlp, slices_per_expert=16, chain_depth=2, top_k_per_step=64,
                       gamma2=0.0, chunk=16, routing_mode="free_micro",
                       top_k_step1=128, top_k_step2=64, learnable_gamma=True,
                       router2_init="copy").to(device=dev, dtype=dt)
    micro.eval()
    xs = []
    h = blk.mlp.register_forward_hook(lambda m, i, o: xs.append(i[0].detach()))
    with torch.no_grad():
        model(input_ids=ids[:, :128])
    h.remove()
    x = xs[0].reshape(-1, xs[0].shape[-1])[:128]
    print(f"  captured layer-8 input x: {tuple(x.shape)}")
    with torch.no_grad():
        _, i1, _, _ = micro._route(x, micro.router1, 128)          # top-128 on x
        w1, _, _, _ = micro._route(x, micro.router1, 128)
        h1 = micro._expert_sum(x, i1, w1)                          # step-1 output
        _, i2_h1, _, _ = micro._route(h1, micro.router2, 64)       # what v13 does
        _, i2_x, _, _ = micro._route(x, micro.router2, 64)         # same input instead

    def contained(a128, a64):
        c = (a64.unsqueeze(-1) == a128.unsqueeze(1)).any(-1).sum(-1).float()
        return float((c / a64.shape[-1]).mean().item())

    def jac(a, b):
        inter = (a.unsqueeze(-1) == b.unsqueeze(1)).any(-1).sum(-1).float()
        return float((inter / (a.shape[-1] + b.shape[-1] - inter)).mean().item())

    print(f"  router2 weights identical to router1: "
          f"{bool(torch.equal(micro.router1.data, micro.router2.data))}")
    print(f"  containment top-128(x) ⊇ top-64(x)   = {contained(i1, i2_x):.4f}   <- metric sanity")
    print(f"  containment top-128(x) ⊇ top-64(h1)  = {contained(i1, i2_h1):.4f}   <- what v13 measures")
    print(f"  jaccard(a,b) sanity, same input      = {jac(i1, i2_x):.4f}")
    print(f"  chance containment if independent    = {64/1024:.4f}")
    out = {
        "gsm_boundary_bad": bad,
        "wikitext_pooled_nll": mean_nll,
        "gsm_own_nll": tot_own / n_own,
        "gsm_borrowed_nll": tot_shuf / n_shuf,
        "containment_same_input": contained(i1, i2_x),
        "containment_v13": contained(i1, i2_h1),
        "router2_equal_router1": bool(torch.equal(micro.router1.data, micro.router2.data)),
    }
    (HERE / "results" / "audit_metrics.json").write_text(json.dumps(out, indent=2))
    print("\nDONE -> results/audit_metrics.json")


if __name__ == "__main__":
    main()
