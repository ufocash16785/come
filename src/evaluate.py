"""The fixed metrics of spec/come_spec_v3.md §2: closed-book QA F1 (NQ /
TriviaQA), GSM8K answer NLL, background LM loss, and memory routing usage.
"""
from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import StoppingCriteria, StoppingCriteriaList

from backbone import TokenizerAdapter
from config import Config
from data import build_gsm8k_prompt, build_qa_prompt
from parallel_mount import ParallelMemoryFFN

MAX_PROMPT_TOKENS = 1024
N_SAMPLES = 3  # raw generations kept per QA evaluation


# ---------- SQuAD-style answer scoring ----------

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(prediction: str, truth: str) -> float:
    pred, gold = normalize_answer(prediction).split(), normalize_answer(truth).split()
    if not pred or not gold:
        return float(pred == gold)
    common = sum((Counter(pred) & Counter(gold)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(gold)
    return 2 * precision * recall / (precision + recall)


def best_f1_em(prediction: str, answers: List[str]) -> tuple:
    f1 = max(f1_score(prediction, a) for a in answers)
    em = float(any(normalize_answer(prediction) == normalize_answer(a) for a in answers))
    return f1, em


# ---------- batching helpers ----------

def _pad(seqs: List[List[int]], pad_id: int, left: bool, device) -> tuple:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        if left:
            ids[i, width - len(s):] = torch.tensor(s)
            mask[i, width - len(s):] = 1
        else:
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
    return ids.to(device), mask.to(device)


def _limit(examples: List[dict], cfg: Config, limit: Optional[int] = None) -> List[dict]:
    """First-N cap: an explicit `limit` wins over cfg.eval_limit. The frozen
    files are already shuffled, so a prefix is a fixed random subset."""
    cap = limit if limit is not None else cfg.eval_limit
    return examples if cap is None else examples[:cap]


# ---------- metrics ----------

@torch.no_grad()
def newline_token_sets(tok: TokenizerAdapter) -> Dict[str, List[int]]:
    """Token ids that can end the answer line, found by decoding the vocabulary
    once (cached on the tokenizer).

    BPE vocabularies have many tokens containing a newline besides "\n" itself
    -- Qwen emits "\n\n" (271) after a few-shot answer, which is not the "\n"
    token (198), so stopping on 198 alone let every answer run to the budget.

      ws        decode to whitespace only (or to nothing: special tokens)
      nl_ws     whitespace only and containing a newline, e.g. "\n\n"
      nl_after  a newline after some content inside the token, e.g. ".\n"
    """
    cached = getattr(tok, "_newline_sets", None)
    if cached is not None:
        return cached
    n = len(tok.tok) if hasattr(tok, "tok") else tok.vocab_size
    sets: Dict[str, List[int]] = {"ws": [], "nl_ws": [], "nl_after": []}
    for i in range(n):
        text = tok.decode([i])
        if text.strip() == "":
            sets["ws"].append(i)
            if "\n" in text:
                sets["nl_ws"].append(i)
        elif "\n" in text.lstrip():
            sets["nl_after"].append(i)
    tok._newline_sets = sets
    return sets


def answer_end(row: List[int], hard_stop: List[int], sets: Dict[str, List[int]]) -> Optional[int]:
    """Index of the token that ends the answer, or None.

    The scored text is `decode(row).strip().split("\n")[0]`, so generation may
    stop at a newline only once some content has been produced: a leading
    blank line is stripped, not scored. `hard_stop` (eos and the plain "\n"
    token) always stops, as it did before this function existed, so recorded
    scores do not change."""
    ws, nl_ws, nl_after = (set(sets[k]) for k in ("ws", "nl_ws", "nl_after"))
    content = False
    for j, t in enumerate(row):
        if t in hard_stop or t in nl_after:
            return j
        if t not in ws:
            content = True
        elif content and t in nl_ws:
            return j
    return None


class _AnswerEnded(StoppingCriteria):
    """Batched form of `answer_end` for model.generate (per-row verdict)."""

    def __init__(self, prompt_len: int, sets: Dict[str, List[int]], device):
        self.prompt_len = prompt_len
        self.ws, self.nl_ws, self.nl_after = (
            torch.tensor(sets[k], dtype=torch.long, device=device) for k in ("ws", "nl_ws", "nl_after")
        )

    def __call__(self, input_ids, scores, **kwargs):
        gen = input_ids[:, self.prompt_len:]
        content = (~torch.isin(gen, self.ws)).cumsum(dim=1) > 0
        ended = torch.isin(gen, self.nl_after) | (torch.isin(gen, self.nl_ws) & content)
        return ended.any(dim=1)


def eval_qa(
    model, tok: TokenizerAdapter, device, examples: List[dict], fewshot: List[dict], cfg: Config,
    limit: Optional[int] = None,
    per_example: bool = False,
) -> Dict[str, float]:
    """5-shot closed-book QA, greedy decode, answer = first generated line.
    Returns F1/EM in percent.

    Generation stops as soon as every row has finished its answer line (see
    `answer_end`). Only text before the first newline was ever scored, so
    this changes the cost, not the metric."""
    examples = _limit(examples, cfg, limit)
    newline = tok.encode("\n")
    stop_ids = [tok.eos_token_id] + (newline if len(newline) == 1 else [])
    nl_sets = newline_token_sets(tok)
    prompts = [tok.encode(build_qa_prompt(fewshot, ex["question"]))[-MAX_PROMPT_TOKENS:] for ex in examples]
    order = sorted(range(len(examples)), key=lambda i: len(prompts[i]))
    f1_sum = em_sum = 0.0
    f1_each = [0.0] * len(examples)
    stopped_n = 0
    gen_tokens = 0
    samples = {}
    # optional instrumentation: `model.pre_generate_hook(ids, mask)` before every generate batch and
    # `(None, None)` after the last one (used to silence the memory branch on part of the prompt)
    pre_generate_hook = getattr(model, "pre_generate_hook", None)
    for start in range(0, len(order), cfg.eval_batch_size):
        idxs = order[start : start + cfg.eval_batch_size]
        ids, mask = _pad([prompts[i] for i in idxs], tok.pad_token_id, left=True, device=device)
        if pre_generate_hook is not None:
            pre_generate_hook(ids, mask)
        out = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=stop_ids,
            stopping_criteria=StoppingCriteriaList([_AnswerEnded(ids.shape[1], nl_sets, device)]),
        )
        for row, i in zip(out[:, ids.shape[1]:].tolist(), idxs):
            full_text = tok.decode(row)
            # "stopped" = the model ended its answer (newline / eos) inside the
            # token budget. A model that stops being able to do so is degrading,
            # and every unstopped row costs the full max_new_tokens.
            stopped_n += int("\n" in full_text or tok.eos_token_id in row)
            # tokens actually generated: up to and including the token that ended the answer
            end = answer_end(row, stop_ids, nl_sets)
            gen_tokens += len(row) if end is None else end + 1
            text = full_text.strip().split("\n")[0].strip()
            if i < N_SAMPLES:
                # raw evidence for "what is the model actually emitting": the
                # undecoded ids matter, e.g. a merged "\n\n" token is not the
                # single-newline stop token and lets generation run on
                samples[i] = {"question": examples[i]["question"], "scored": text,
                              "raw": full_text, "ids": row}
            f1, em = best_f1_em(text, examples[i]["answers"])
            f1_sum += f1
            f1_each[i] = 100.0 * f1
            em_sum += em
    if pre_generate_hook is not None:
        pre_generate_hook(None, None)
    n = max(len(examples), 1)
    out = {
        "f1": 100.0 * f1_sum / n,
        "em": 100.0 * em_sum / n,
        "n": len(examples),
        "stopped_pct": 100.0 * stopped_n / n,
        "gen_tokens_mean": gen_tokens / n,
        "samples": [samples[i] for i in sorted(samples)],
        "stop_ids": stop_ids,
    }
    if per_example:
        out["per_example_f1"] = f1_each  # in the order of `examples`
    return out


@torch.no_grad()
def eval_gsm8k_nll(
    model, tok: TokenizerAdapter, device, examples: List[dict], cfg: Config, limit: Optional[int] = None
) -> Dict[str, float]:
    """Mean per-token NLL of the reference solution given the question."""
    examples = _limit(examples, cfg, limit)
    total_nll, total_tok = 0.0, 0
    for start in range(0, len(examples), cfg.eval_batch_size):
        seqs, n_prompt = [], []
        for ex in examples[start : start + cfg.eval_batch_size]:
            p = tok.encode(build_gsm8k_prompt(ex["question"]))
            a = tok.encode(" " + ex["answer"].strip())
            p = p[-(MAX_PROMPT_TOKENS - min(len(a), MAX_PROMPT_TOKENS // 2)):]
            a = a[: MAX_PROMPT_TOKENS // 2]
            seqs.append(p + a)
            n_prompt.append(len(p))
        ids, mask = _pad(seqs, tok.pad_token_id, left=False, device=device)
        logits = model(input_ids=ids, attention_mask=mask).logits.float()
        labels = ids.clone()
        for i, n_p in enumerate(n_prompt):
            labels[i, :n_p] = -100
        labels[mask == 0] = -100
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1),
            ignore_index=-100, reduction="sum",
        )
        total_nll += loss.item()
        total_tok += int((labels[:, 1:] != -100).sum())
    return {"nll": total_nll / max(total_tok, 1), "n": len(examples), "n_tokens": total_tok}


def lm_loss(model, batch: torch.Tensor) -> torch.Tensor:
    """Next-token cross-entropy on one [B, T] batch (no padding)."""
    logits = model(input_ids=batch).logits.float()
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))


class RoutingCounter:
    """Per-slot access counts of every mounted memory branch, accumulated
    over forwards. `update()` must be called right after each forward."""

    def __init__(self, mounted: Dict[int, ParallelMemoryFFN]):
        self.mounted = mounted
        self.counts = {
            idx: torch.zeros(w.memory.total_experts, dtype=torch.long) for idx, w in mounted.items()
        }

    def update(self) -> None:
        for idx, w in self.mounted.items():
            for step_ids in w.memory._step_indices:
                flat = step_ids.reshape(-1).cpu()
                self.counts[idx] += torch.bincount(flat, minlength=self.counts[idx].numel())

    def usage_pct(self) -> Dict[int, float]:
        return {idx: 100.0 * float((c > 0).float().mean()) for idx, c in self.counts.items()}


def routing_concentration(counts: torch.Tensor) -> Dict[str, float]:
    """How concentrated a slot-access histogram is (spec §4 stage 2b).

    usage_pct            slots accessed at least once (grows with the number
                         of tokens counted, so it is reported, not gated)
    effective_slots_pct  exp(entropy) / N: the size of a uniform pool that
                         would carry the same access distribution
    top1pct_share        share of all accesses taken by the busiest 1% slots
    """
    n = counts.numel()
    total = float(counts.sum())
    if total == 0:
        return {"usage_pct": 0.0, "effective_slots_pct": 0.0, "top1pct_share": 0.0, "n_accesses": 0}
    p = counts.double() / total
    nz = p[p > 0]
    entropy = float(-(nz * nz.log()).sum())
    top = max(1, n // 100)
    return {
        "usage_pct": 100.0 * float((counts > 0).double().mean()),
        "effective_slots_pct": 100.0 * math.exp(entropy) / n,
        "top1pct_share": 100.0 * float(counts.double().topk(top).values.sum()) / total,
        "n_accesses": int(total),
    }


def collapse_gate(conc: Dict[str, Dict[str, float]], cfg: Config) -> bool:
    """True when no mounted layer's routing has collapsed."""
    return all(
        c["effective_slots_pct"] >= cfg.gate_min_effective_slots_pct
        and c["top1pct_share"] <= cfg.gate_max_top1pct_share
        for c in conc.values()
    )


@torch.no_grad()
def eval_background(
    model, device, batches: List[torch.Tensor], mounted: Optional[Dict[int, ParallelMemoryFFN]] = None
) -> Dict[str, object]:
    """Mean LM loss over fixed background batches; with `mounted`, also the
    per-slot access counts and usage % (union over all tokens seen)."""
    counter = RoutingCounter(mounted) if mounted else None
    total = 0.0
    for batch in batches:
        total += lm_loss(model, batch.to(device)).item()
        if counter is not None:
            counter.update()
    out: Dict[str, object] = {"loss": total / max(len(batches), 1), "n_batches": len(batches)}
    if counter is not None:
        usage = counter.usage_pct()
        out["usage_pct"] = {str(k): v for k, v in usage.items()}
        out["usage_pct_min"] = min(usage.values())
        out["_counts"] = counter.counts
    return out


def eval_all(
    model, tok, device, protocol: Dict[str, List[dict]], cfg: Config, limit: Optional[int] = None,
    per_example: bool = False,
) -> Dict[str, object]:
    """The three fixed capability metrics (spec §2). With `per_example`, the
    two QA sets also return per-question F1 so before/after can be paired."""
    fewshot = protocol["fewshot"][: cfg.n_fewshot]
    return {
        "nq": eval_qa(model, tok, device, protocol["nq_heldout"], fewshot, cfg, limit, per_example),
        "triviaqa": eval_qa(model, tok, device, protocol["triviaqa_probe"], fewshot, cfg, limit, per_example),
        "gsm8k": eval_gsm8k_nll(model, tok, device, protocol["gsm8k_heldout"], cfg, limit),
    }


def paired_bootstrap_ci(
    before: List[float], after: List[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> Dict[str, float]:
    """Mean of (after - before) over the same questions, with a percentile
    bootstrap interval that resamples questions. Pairing matters: the
    per-question F1 is noisy, but a question's answer rarely changes much, so
    the paired difference is far tighter than two independent F1 scores."""
    assert len(before) == len(after) and len(before) > 0, "need the same non-empty question set"
    diff = torch.tensor(after, dtype=torch.float64) - torch.tensor(before, dtype=torch.float64)
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, diff.numel(), (n_boot, diff.numel()), generator=gen)
    means = diff[idx].mean(dim=1)
    q = torch.tensor([alpha / 2, 1 - alpha / 2], dtype=torch.float64)
    lo, hi = torch.quantile(means, q).tolist()
    return {"mean": float(diff.mean()), "lo": lo, "hi": hi, "n": int(diff.numel())}
