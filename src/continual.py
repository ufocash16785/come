"""Stage 3 building blocks (spec/come_spec_v3.md §4.2): the three update
methods compared on the fixed TriviaQA fact stream.

  full_ft        every parameter (backbone + memory branch), AdamW
  lora           low-rank adapters on attention projections only, AdamW
  sparse_memory  static sparse memory finetuning: per batch, only the top-t
                 memory slots ranked by TF-IDF against background access
                 (arXiv 2510.15103) receive a gradient, plain SGD

All three start from the same warmed-up model and see the same fact
batches in the same order.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone import TokenizerAdapter
from config import Config
from parallel_mount import ParallelMemoryFFN, decoder_layers

UPDATE_METHODS = ("full_ft", "lora", "sparse_memory", "memory_adam", "backbone_ft")
# backbone_ft is the counterpart of memory_adam: AdamW on every backbone
# parameter with the memory branch frozen. full_ft trains both, so
# full_ft vs backbone_ft vs memory_adam shows where full FT's result comes from.
# memory_adam is a diagnostic, not one of the three stage 3 baselines: it
# updates every parameter of the memory branch with AdamW. It answers
# "can this branch, mounted at this layer, store the facts at all?" with the
# sparse-SGD write rule taken out of the picture.


# ---------- fact batches ----------

def encode_fact(tok: TokenizerAdapter, fact: dict) -> Tuple[List[int], int]:
    """`Q: ...\\nA: answer\\n` -- the same surface form the QA eval prompt
    ends with. Returns (token ids, number of prompt tokens)."""
    prompt = tok.encode(f"Q: {fact['question'].strip()}\nA:")
    answer = tok.encode(f" {fact['answers'][0].strip()}\n")
    return prompt + answer, len(prompt)


def make_fact_batch(tok: TokenizerAdapter, facts: List[dict], device) -> Dict[str, torch.Tensor]:
    """Right-padded batch; the loss covers answer tokens only."""
    enc = [encode_fact(tok, f) for f in facts]
    width = max(len(ids) for ids, _ in enc)
    ids = torch.full((len(enc), width), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(enc), width), dtype=torch.long)
    labels = torch.full((len(enc), width), -100, dtype=torch.long)
    for i, (seq, n_prompt) in enumerate(enc):
        ids[i, : len(seq)] = torch.tensor(seq)
        mask[i, : len(seq)] = 1
        labels[i, n_prompt : len(seq)] = torch.tensor(seq[n_prompt:])
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device), "labels": labels.to(device)}


def fact_loss(model, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.float()
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        batch["labels"][:, 1:].reshape(-1),
        ignore_index=-100,
    )


# ---------- LoRA ----------

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


def apply_lora(model: nn.Module, cfg: Config) -> List[nn.Parameter]:
    """Wrap every attention projection named in `cfg.lora_targets` in every
    decoder layer. B starts at zero, so the model is unchanged at insertion."""
    params: List[nn.Parameter] = []
    for layer in decoder_layers(model):
        for name in cfg.lora_targets:
            base = getattr(layer.self_attn, name)
            wrapped = LoRALinear(base, cfg.lora_rank, cfg.lora_alpha)
            setattr(layer.self_attn, name, wrapped)
            params += [wrapped.lora_a, wrapped.lora_b]
    return params


# ---------- sparse memory finetuning ----------

def batch_slot_counts(wrapper: ParallelMemoryFFN, attention_mask: torch.Tensor) -> torch.Tensor:
    """Per-slot access counts of the most recent forward, over non-pad
    positions only (padding would otherwise dominate the term frequency)."""
    mem = wrapper.memory
    counts = torch.zeros(mem.total_experts, dtype=torch.long)
    keep = attention_mask.bool().cpu()
    for step_ids in mem._step_indices:  # [B, T, h, k]
        flat = step_ids.cpu()[keep].reshape(-1)
        counts += torch.bincount(flat, minlength=counts.numel())
    return counts


@torch.no_grad()
def background_document_frequency(
    model, mounted: Dict[int, ParallelMemoryFFN], batches: List[torch.Tensor], device
) -> Dict[int, torch.Tensor]:
    """df[i] = number of background batches in which slot i was accessed."""
    df = {idx: torch.zeros(w.memory.total_experts, dtype=torch.long) for idx, w in mounted.items()}
    for batch in batches:
        batch = batch.to(device)
        model(input_ids=batch)
        ones = torch.ones_like(batch)
        for idx, w in mounted.items():
            df[idx] += (batch_slot_counts(w, ones) > 0).long()
    return df


def tfidf_top_slots(counts: torch.Tensor, df: torch.Tensor, n_background: int, top_t: int) -> torch.Tensor:
    """Indices of the top-t slots by TF-IDF: tf = share of this batch's
    accesses, idf = log((|B|+1) / (df+1)). Only slots the batch actually
    accessed are eligible, so fewer than t may be returned."""
    total = counts.sum().clamp(min=1)
    tf = counts.double() / total
    idf = torch.log((n_background + 1.0) / (df.double() + 1.0))
    score = tf * idf
    accessed = int((counts > 0).sum())
    k = min(top_t, accessed)
    if k == 0:
        return torch.empty(0, dtype=torch.long)
    score = score.masked_fill(counts == 0, float("-inf"))
    return score.topk(k).indices


def mask_slot_gradients(wrapper: ParallelMemoryFFN, slots: torch.Tensor) -> None:
    """Zero the w_up / w_down gradient of every slot not in `slots`
    (global flat ids across the layer's Banks)."""
    offset = 0
    for bank in wrapper.memory.banks:
        local = slots[(slots >= offset) & (slots < offset + bank.n_experts)] - offset
        keep = torch.zeros(bank.n_experts, dtype=torch.bool)
        keep[local] = True
        keep = keep.to(bank.w_up.weight.device)
        for emb in (bank.w_up, bank.w_down):
            if emb.weight.grad is not None:
                emb.weight.grad[~keep] = 0
        offset += bank.n_experts


# ---------- method setup ----------

def setup_method(model, mounted: Dict[int, ParallelMemoryFFN], cfg: Config, method: str):
    """Set requires_grad for `method` and build its optimizer.
    Returns (trainable params, optimizer)."""
    assert method in UPDATE_METHODS, f"unknown update method {method}"
    for p in model.parameters():
        p.requires_grad_(False)

    if method == "full_ft":
        for p in model.parameters():
            p.requires_grad_(True)
        params = list(model.parameters())
        opt = torch.optim.AdamW(params, lr=cfg.update_lr_full_ft, weight_decay=0.0)
    elif method == "lora":
        params = apply_lora(model, cfg)
        opt = torch.optim.AdamW(params, lr=cfg.update_lr_lora, weight_decay=0.0)
    elif method == "backbone_ft":
        params = [p for n, p in model.named_parameters() if ".memory." not in n]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=cfg.update_lr_backbone_ft, weight_decay=0.0)
    elif method == "memory_adam":
        if cfg.memory_adam_scope == "values":  # fixed addressing: keys / query projection frozen
            params = [emb.weight for w in mounted.values() for bank in w.memory.banks
                      for emb in (bank.w_up, bank.w_down)]
        else:
            params = [p for w in mounted.values() for p in w.memory.parameters()]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=cfg.update_lr_memory_adam, weight_decay=0.0)
    else:  # sparse_memory: slot values only; keys, biases and query projections stay frozen
        params = []
        for w in mounted.values():
            for bank in w.memory.banks:
                for emb in (bank.w_up, bank.w_down):
                    emb.weight.requires_grad_(True)
                    params.append(emb.weight)
        # plain SGD: no momentum / weight decay, so a masked slot truly does not move
        opt = torch.optim.SGD(params, lr=cfg.update_lr_sparse)
    return params, opt
