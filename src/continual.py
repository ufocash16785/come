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
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone import TokenizerAdapter
from config import Config
from data import build_qa_prompt
from parallel_mount import ParallelMemoryFFN, decoder_layers
from program_table import candidate_pool_from_scores

UPDATE_METHODS = (
    "full_ft", "lora", "sparse_memory", "memory_adam", "backbone_ft", "sparse_adam",
    "recombo_chain", "sparse_edit",
)
# sparse_edit (spec/come_v5_spec.md §2): write by editing only the expert rows the segment
# actually fires, keep a per-segment journal of their pre-write values, revoke by restoring.
EDIT_METHODS = ("sparse_edit",)
SPARSE_METHODS = ("sparse_memory", "sparse_adam")
# recombo_chain (spec/come_v4_recombination_spec.md §2) is the v4 write: the micro-expert
# basis stays frozen and the write only learns an ordered chain over frozen experts, stored as
# an entry of the layer's program table. Nothing is overwritten, so revoking a segment is
# deleting its entries instead of subtracting a weight delta.
# sparse_adam is the sparse_memory write rule with AdamW in place of plain SGD: per batch only the
# top-t TF-IDF slots receive a gradient, and the optimizer state is rebuilt for every batch (see
# build_optimizer) so Adam momentum from an earlier batch cannot keep moving slots that this batch masked.
# backbone_ft is the counterpart of memory_adam: AdamW on every backbone
# parameter with the memory branch frozen. full_ft trains both, so
# full_ft vs backbone_ft vs memory_adam shows where full FT's result comes from.
# memory_adam is a diagnostic, not one of the three stage 3 baselines: it
# updates every parameter of the memory branch with AdamW. It answers
# "can this branch, mounted at this layer, store the facts at all?" with the
# sparse-SGD write rule taken out of the picture.


# ---------- fact batches ----------

def encode_fact(tok: TokenizerAdapter, fact: dict, fewshot: Optional[List[dict]] = None) -> Tuple[List[int], int]:
    """`Q: ...\\nA: answer\\n` -- the same surface form the QA eval prompt
    ends with. With `fewshot`, the prompt is the full few-shot evaluation
    prompt (cfg.write_fewshot), so the branch is written in the context it
    will be read in; the loss still covers the answer tokens only.
    Returns (token ids, number of prompt tokens)."""
    if fewshot is not None:
        prompt = tok.encode(build_qa_prompt(fewshot, fact["question"]))
    else:
        prompt = tok.encode(f"Q: {fact['question'].strip()}\nA:")
    answer = tok.encode(f" {fact['answers'][0].strip()}\n")
    return prompt + answer, len(prompt)


ROLES = ("shots", "q_tag", "question", "a_tag", "answer")
# positions a position-restricted write (cfg.write_positions="qa") lets gradient through
WRITE_ROLE_IDS = (ROLES.index("question"), ROLES.index("a_tag"), ROLES.index("answer"))


def token_roles(tok: TokenizerAdapter, fact: dict, fewshot: Optional[List[dict]] = None) -> List[int]:
    """Role index (into ROLES) of every token of `encode_fact(tok, fact, fewshot)`:
    `shots` = header and few-shot examples, `q_tag` = the "Q:" of the target
    question, `a_tag` = the "\nA:" after it. Boundaries come from token counts
    of the prompt pieces and can be off by one token where the tokenizer
    merges across a boundary."""
    seq, n_prompt = encode_fact(tok, fact, fewshot)
    n_shots = 0
    if fewshot is not None:
        full = build_qa_prompt(fewshot, fact["question"])
        tail = f"Q: {fact['question'].strip()}\nA:"
        n_shots = min(len(tok.encode(full[: len(full) - len(tail)])), n_prompt)
    n_pre = min(len(tok.encode("Q:")), n_prompt - n_shots)
    n_suf = min(len(tok.encode("\nA:")), n_prompt - n_shots - n_pre)
    n_q = n_prompt - n_shots - n_pre - n_suf
    return [0] * n_shots + [1] * n_pre + [2] * n_q + [3] * n_suf + [4] * (len(seq) - n_prompt)


def role_batch(
    tok: TokenizerAdapter, facts: List[dict], fewshot: Optional[List[dict]] = None,
    shots_per_fact: Optional[List[List[dict]]] = None,
) -> torch.Tensor:
    """[B, T] role ids padded with -1, aligned with make_fact_batch (same arguments)."""
    if shots_per_fact is not None:
        rows = [token_roles(tok, f, s) for f, s in zip(facts, shots_per_fact)]
    else:
        rows = [token_roles(tok, f, fewshot) for f in facts]
    out = torch.full((len(rows), max(len(r) for r in rows)), -1, dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r)
    return out


def write_position_mask(roles: torch.Tensor) -> torch.Tensor:
    """[B, T, 1] bool: positions whose branch output may carry gradient in a
    position-restricted write (question, "\nA:", answer)."""
    return torch.isin(roles, torch.tensor(WRITE_ROLE_IDS)).unsqueeze(-1)


def silenced_prompt_tokens(tok: TokenizerAdapter, fewshot: List[dict]) -> int:
    """Length of the QA prompt prefix a gated branch is silent on: header, few-shot
    examples and the "Q:" tag of the target question."""
    full = build_qa_prompt(fewshot, "x")
    tail = "Q: x\nA:"
    return len(tok.encode(full[: len(full) - len(tail)])) + len(tok.encode("Q:"))


def make_silence_hook(mounted: Dict[int, ParallelMemoryFFN], n_silent: int):
    """`model.pre_generate_hook` for eval_qa: called with the left-padded prompt batch
    (ids, attention_mask) before each generate, and with (None, None) when the evaluation
    ends. Silences the branch on the first `n_silent` real tokens of every prompt."""

    def hook(ids, mask) -> None:
        if ids is None:
            for w in mounted.values():
                w.read_mask = None
            return
        pad = (mask == 0).sum(dim=1, keepdim=True)  # left padding
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        silent = (pos >= pad) & (pos < pad + n_silent)
        m = (~silent).unsqueeze(-1).float()
        for w in mounted.values():
            w.read_mask = m

    return hook


def mixed_shots(fewshot: List[dict], first_index: int, n: int, counts=(0, 2, 5)) -> List[List[dict]]:
    """Per-fact shot lists for cfg.write_shots_mix: the fact at global stream
    index i is written with the first counts[i % len(counts)] shots (0 = no
    examples), so every prompt style appears equally often and the choice is
    a function of the stream position only (frozen, no RNG)."""
    return [fewshot[: min(counts[(first_index + j) % len(counts)], len(fewshot))] for j in range(n)]


def segment_edges(n_facts: int, batch_size: int, n_seg: int = 4) -> List[int]:
    """Fact-index edges of `n_seg` stream segments, aligned to write batches
    (a batch never straddles two segments). Segment k is facts
    [edges[k], edges[k+1])."""
    n_batches = -(-n_facts // batch_size)
    return [min((k * n_batches // n_seg) * batch_size, n_facts) for k in range(n_seg)] + [n_facts]


def segment_of(start: int, edges: List[int]) -> int:
    """Segment index of the write batch that starts at fact `start`."""
    return max(k for k in range(len(edges) - 1) if edges[k] <= start)


def snapshot_params(params) -> List[torch.Tensor]:
    """CPU copies of the trainable tensors (a point on the update path)."""
    return [p.detach().to("cpu", copy=True) for p in params]


@torch.no_grad()
def subtract_segment_delta(params, snap_before, snap_after) -> Dict[str, float]:
    """Revoke one segment by weight subtraction: params -= (after - before).
    Returns the size of that delta: elements, nonzero elements, L2 norm."""
    numel = nonzero = 0
    sq = 0.0
    for p, a, b in zip(params, snap_before, snap_after):
        d = (b - a).to(p.device, dtype=p.dtype)
        p.sub_(d)
        numel += d.numel()
        nonzero += int((d != 0).sum())
        sq += float(d.double().pow(2).sum())
    return {"numel": numel, "nonzero": nonzero, "l2": math.sqrt(sq)}


def make_fact_batch(
    tok: TokenizerAdapter, facts: List[dict], device, fewshot: Optional[List[dict]] = None,
    shots_per_fact: Optional[List[List[dict]]] = None,
) -> Dict[str, torch.Tensor]:
    """Right-padded batch; the loss covers answer tokens only. `shots_per_fact`
    (one shot list per fact) overrides `fewshot`."""
    if shots_per_fact is not None:
        assert len(shots_per_fact) == len(facts)
        enc = [encode_fact(tok, f, s) for f, s in zip(facts, shots_per_fact)]
    else:
        enc = [encode_fact(tok, f, fewshot) for f in facts]
    width = max(len(ids) for ids, _ in enc)
    ids = torch.full((len(enc), width), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(enc), width), dtype=torch.long)
    labels = torch.full((len(enc), width), -100, dtype=torch.long)
    for i, (seq, n_prompt) in enumerate(enc):
        ids[i, : len(seq)] = torch.tensor(seq)
        mask[i, : len(seq)] = 1
        labels[i, n_prompt : len(seq)] = torch.tensor(seq[n_prompt:])
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device), "labels": labels.to(device)}


def replay_backward(model, mounted, stream_iter, n_batches: int, weight: float, device) -> int:
    """Plan B replay: accumulate the gradient of `weight` x the mean next-token loss over `n_batches`
    background batches (a separate backward per batch, so only one graph is alive at a time).
    The write-position masks of the fact batch do not fit the background batches' shape, so they are
    lifted for the duration and restored. Returns the number of tokens processed."""
    from evaluate import lm_loss

    saved = {idx: (w.grad_mask, w.read_mask) for idx, w in mounted.items()}
    for w in mounted.values():
        w.grad_mask = w.read_mask = None
    tokens = 0
    try:
        for _ in range(n_batches):
            ids = next(stream_iter).to(device)
            (weight * lm_loss(model, ids) / n_batches).backward()
            tokens += ids.numel()
    finally:
        for idx, w in mounted.items():
            w.grad_mask, w.read_mask = saved[idx]
    return tokens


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


@torch.no_grad()
def stream_document_frequency(
    model, mounted: Dict[int, ParallelMemoryFFN], tok: TokenizerAdapter, facts: List[dict],
    batch_size: int, device,
) -> Tuple[Dict[int, torch.Tensor], int]:
    """df[i] = number of fact batches of the stream in which slot i was accessed
    (pad positions excluded). Returns (df per layer, number of batches)."""
    df = {idx: torch.zeros(w.memory.total_experts, dtype=torch.long) for idx, w in mounted.items()}
    n = 0
    for start in range(0, len(facts), batch_size):
        batch = make_fact_batch(tok, facts[start : start + batch_size], device)
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        for idx, w in mounted.items():
            df[idx] += (batch_slot_counts(w, batch["attention_mask"]) > 0).long()
        n += 1
    return df, n


def tfidf_top_slots(
    counts: torch.Tensor, df: torch.Tensor, n_background: int, top_t: int, positive_only: bool = False
) -> torch.Tensor:
    """Indices of the top-t slots by TF-IDF: tf = share of this batch's
    accesses, idf = log((|B|+1) / (df+1)). Only slots the batch actually
    accessed are eligible, so fewer than t may be returned."""
    total = counts.sum().clamp(min=1)
    tf = counts.double() / total
    idf = torch.log((n_background + 1.0) / (df.double() + 1.0))
    score = tf * idf
    eligible = counts > 0
    if positive_only:  # idf = 0 means "accessed in every batch": never worth writing
        eligible = eligible & (score > 0)
    k = min(top_t, int(eligible.sum()))
    if k == 0:
        return torch.empty(0, dtype=torch.long)
    score = score.masked_fill(~eligible, float("-inf"))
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

def build_optimizer(params: List[nn.Parameter], cfg: Config, method: str) -> torch.optim.Optimizer:
    """Fresh optimizer for the sparse methods (sparse_adam calls this again at every batch)."""
    if method == "sparse_adam":
        return torch.optim.AdamW(params, lr=cfg.update_lr_sparse_adam, weight_decay=0.0)
    return torch.optim.SGD(params, lr=cfg.update_lr_sparse)  # plain SGD: a masked slot truly does not move


ROUTER_PARAM_SUFFIXES = (
    "keys1",
    "keys2",
    "bank_bias",
    "query_projs.0.weight",
    "query_projs.0.bias",
    "query_norms.0.weight",
    "query_norms.0.bias",
)


def router_param_names(mem) -> list:
    """Full names of the addressing parameters of one memory layer."""
    return [n for n, _ in mem.named_parameters() if any(n.endswith(s) or n == s for s in ROUTER_PARAM_SUFFIXES)]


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
    elif method == "recombo_chain":
        # v4: the basis is locked, only the chain programs are written
        for w in mounted.values():
            mem = w.memory
            assert mem.program_table is not None, (
                "recombo_chain needs enable_program_table=true in the config"
            )
            mem.freeze_micro_experts()
            mem.assert_micro_experts_frozen()
            # the blanket requires_grad_(False) above also hit the table: re-open only
            # what a write may learn (chain weights, step scales, step encodings) and keep
            # the address keys and the expert ids frozen
            table = mem.program_table
            for lst in (table.logits, table.step_scales, table.step_pos):
                for p in lst:
                    p.requires_grad_(True)
            for lst in (table.keys, table.slot_ids):
                for p in lst:
                    p.requires_grad_(False)
        params = [p for w in mounted.values() for p in w.memory.program_table.parameters() if p.requires_grad]
        if not cfg.freeze_micro_experts:  # contrast arm: the write may also move the basis
            for w in mounted.values():
                for bank in w.memory.banks:
                    for emb in (bank.w_up, bank.w_down):
                        emb.weight.requires_grad_(True)
                        params.append(emb.weight)
        assert params, "recombo_chain has no trainable parameters yet -- call register_programs first"
        if cfg.freeze_micro_experts:
            opt = torch.optim.AdamW(params, lr=cfg.update_lr_program, weight_decay=0.0)
        else:
            # the atoms need a far smaller step than the mixture logits (see update_lr_experts)
            atom_ids = {id(p) for w in mounted.values() for bank in w.memory.banks
                        for emb in (bank.w_up, bank.w_down) for p in [emb.weight]}
            program = [p for p in params if id(p) not in atom_ids]
            atoms = [p for p in params if id(p) in atom_ids]
            opt = torch.optim.AdamW(
                [{"params": program, "lr": cfg.update_lr_program},
                 {"params": atoms, "lr": cfg.update_lr_experts}],
                weight_decay=0.0,
            )
            print(
                f"[stage3] recombo_chain contrast arm: {len(program)} program tensors at lr "
                f"{cfg.update_lr_program}, {len(atoms)} atom tensors at lr {cfg.update_lr_experts}"
            )
    elif method == "sparse_edit":
        # every expert row is *eligible*, but only the selected ones may move: the caller
        # masks the gradients each step (mask_slot_gradients), so the journal stays exact
        params = []
        for w in mounted.values():
            for bank in w.memory.banks:
                for emb in (bank.w_up, bank.w_down):
                    emb.weight.requires_grad_(True)
                    params.append(emb.weight)
        if cfg.edit_scope == "atoms+router":
            # the last untested explanation for the gap to K5a (which trains keys/query too)
            for w in mounted.values():
                for name, p in w.memory.named_parameters():
                    if any(name.endswith(sfx) or name == sfx for sfx in ROUTER_PARAM_SUFFIXES):
                        p.requires_grad_(True)
                        params.append(p)
        opt = torch.optim.AdamW(params, lr=cfg.update_lr_experts, weight_decay=0.0)
    elif method == "sparse_edit":
        # every expert row is *eligible*, but only the selected ones may move: the caller
        # masks the gradients each step (mask_slot_gradients), which keeps the journal exact
        params = []
        for w in mounted.values():
            for bank in w.memory.banks:
                for emb in (bank.w_up, bank.w_down):
                    emb.weight.requires_grad_(True)
                    params.append(emb.weight)
        opt = torch.optim.AdamW(params, lr=cfg.update_lr_experts, weight_decay=0.0)
    else:  # sparse_memory / sparse_adam: slot values only; keys, biases and query projections stay frozen
        params = []
        for w in mounted.values():
            for bank in w.memory.banks:
                for emb in (bank.w_up, bank.w_down):
                    emb.weight.requires_grad_(True)
                    params.append(emb.weight)
        opt = build_optimizer(params, cfg, method)
    return params, opt


# ---------- v4: threshold-triggered chain programs ----------

def set_program_gate(mounted: Dict[int, ParallelMemoryFFN], mode: str) -> None:
    """`strict` = the tau gate decides (the deployed rule, and what the unit tests
    of "zero output below tau" check). `open` = every entry fires where it is the
    nearest address; used only while writing, so a small gate at the write
    positions cannot starve the chain of gradient."""
    assert mode in {"strict", "open"}, mode
    for w in mounted.values():
        if w.memory.program_table is not None:
            w.memory.program_table.gate_mode = mode


@torch.no_grad()
def register_programs(
    model,
    mounted: Dict[int, ParallelMemoryFFN],
    cfg: Config,
    batch: Dict[str, torch.Tensor],
    roles: Optional[torch.Tensor] = None,
    segment_id: int = 0,
) -> List[dict]:
    """Create the chain-program entr(y/ies) a write batch is going to learn
    (spec/come_v4_recombination_spec.md §2.3). `program_granularity=per_batch`
    registers one entry for the whole batch, `per_fact` one entry per fact.

    One no-grad forward supplies both ingredients: the address query of the write
    positions (the layer's own step-0 query, so an entry's key lives in the same
    space as the queries it will be matched against) and the frozen experts the
    batch actually fires (mean sigmoid activation), which seed the candidate pool
    every chain step chooses from. The *order* is what the update loop then learns.

    Returns one info dict per (layer, entry) with the write-time similarity, so a
    program that can never fire at its own write positions is visible immediately.
    """
    assert cfg.enable_program_table, "--method recombo_chain requires enable_program_table=true"
    for w in mounted.values():
        assert w.memory.program_table is not None, "layer has no program table (enable_program_table=false)"
        w.capture_x = True
    try:
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    finally:
        for w in mounted.values():
            w.capture_x = False

    keep = batch["attention_mask"].bool().cpu()
    if cfg.program_address_positions == "qa" and roles is not None:
        keep = keep & write_position_mask(roles).squeeze(-1)

    info: List[dict] = []
    for idx, w in mounted.items():
        mem = w.memory
        table = mem.program_table
        x = w._last_x.detach()  # [B, T, d] float32, the branch input of the capture pass
        q = mem._step_queries[0].detach()  # [B, T, h, d_q] from the same pass
        kb = keep.to(x.device)
        batch_size, _, d_q = x.shape[0], x.shape[1], q.shape[-1]
        qf = q.reshape(batch_size, x.shape[1], -1, d_q).mean(2)  # per-position address [B,T,d_q]
        groups = []  # (positions [n,d], position addresses [n,d_q], n_facts)
        if cfg.program_granularity == "per_fact":
            for b in range(batch_size):
                if not bool(kb[b].any()):
                    continue
                groups.append((x[b][kb[b]], torch.nn.functional.normalize(qf[b][kb[b]], dim=-1), 1))
        else:
            flat = kb.reshape(-1)
            if not bool(flat.any()):
                continue
            groups.append(
                (
                    x.reshape(-1, x.shape[-1])[flat],
                    torch.nn.functional.normalize(qf.reshape(-1, d_q)[flat], dim=-1),
                    batch_size,
                )
            )
        for pos_x, pos_addr, n_facts in groups:
            address = torch.nn.functional.normalize(pos_addr.mean(0), dim=-1)
            if cfg.program_pool_init == "random":
                g = torch.Generator().manual_seed(cfg.seed + len(table))
                pool = torch.randperm(mem.total_experts, generator=g)[: table.P].sort().values
            else:
                pool = candidate_pool_from_scores(mem.activation_scores(pos_x), table.P)
            pool = pool.to(pos_x.device)
            entry = table.add_program(
                address=address,
                slot_ids=pool.unsqueeze(0).repeat(table.C, 1),
                segment_id=segment_id,
                n_facts=n_facts,
            )
            sims = table.similarity(pos_addr)[:, entry]  # each write position vs its own entry
            gate = torch.sigmoid(table.kappa * (sims - table.tau))
            info.append(
                {
                    "layer": idx,
                    "entry": entry,
                    "segment": segment_id,
                    "n_facts": n_facts,
                    "positions": int(pos_addr.shape[0]),
                    "pool_size": int(pool.numel()),
                    "pool": pool.tolist(),
                    "s_max_write_min": float(sims.min()),
                    "s_max_write_mean": float(sims.mean()),
                    "gate_at_write_mean": float(gate.mean()),
                    "below_tau_frac": float((sims < table.tau).float().mean()),
                }
            )
    return info


def program_stats(mounted: Dict[int, ParallelMemoryFFN]) -> List[dict]:
    """One dict per mounted layer: table configuration plus the gate statistics of
    the most recent forward (how many positions fired, how similar they were)."""
    out = []
    for idx, w in mounted.items():
        table = w.memory.program_table
        if table is None:
            continue
        stats = table.to_dict()
        stats["layer"] = idx
        last = table.last or {}
        if "s_max" in last:
            stats["last_s_max_mean"] = float(last["s_max"].float().mean())
            stats["last_s_max_max"] = float(last["s_max"].float().max())
            stats["last_hit_frac"] = last.get("hit_frac", 0.0)
            stats["last_programs_used"] = last.get("programs_used", 0)
            if "gate" in last:
                stats["last_gate_mean"] = float(last["gate"].float().mean())
        out.append(stats)
    return out


# ---------- v5-A: which atoms may a segment edit? ----------

@torch.no_grad()
def select_edit_atoms(
    model,
    mounted: Dict[int, ParallelMemoryFFN],
    cfg: Config,
    batch: Dict[str, torch.Tensor],
    roles: Optional[torch.Tensor] = None,
    edited_ids: Optional[Dict[int, torch.Tensor]] = None,
    slots: Optional[Dict[int, torch.Tensor]] = None,
    scores: Optional[Dict[int, torch.Tensor]] = None,
) -> Dict[int, torch.Tensor]:
    """Global expert ids a write may touch, per layer (spec/come_v5_spec.md §2.1 step 2).

    Selected by how strongly the write positions actually fire each expert
    (`count_share * mean sigma(u_j . x)`), not by similarity to an address -- v4 showed
    a query-cosine address cannot separate written from unwritten text.

    `edited_ids` (per layer) excludes rows an earlier segment already owns, so each row
    belongs to exactly one segment and revocation is exact in any order.
    """
    for w in mounted.values():
        w.capture_x = True
    try:
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    finally:
        for w in mounted.values():
            w.capture_x = False

    keep = batch["attention_mask"].bool().cpu()
    if cfg.program_address_positions == "qa" and roles is not None:
        keep = keep & write_position_mask(roles).squeeze(-1)

    out: Dict[int, torch.Tensor] = {}
    for idx, w in mounted.items():
        mem = w.memory
        x = w._last_x.detach()  # [B, T, d] float32
        kp = keep.to(x.device)
        if not bool(kp.any()):
            out[idx] = torch.empty(0, dtype=torch.long, device=x.device)
            continue
        counts = batch_slot_counts(w, batch["attention_mask"]).to(x.device)  # non-pad positions
        if slots is not None and idx in slots:
            # an external rule chose the candidates (edit_select_rule="tfidf")
            cand = slots[idx].to(x.device).to(torch.long).unique()
        elif scores is not None and idx in scores:
            # gradient rule: every atom the batch routed is a candidate
            cand = (scores[idx] > 0).nonzero().squeeze(-1).to(x.device)
        else:
            cand = counts.nonzero().squeeze(-1)
        if cand.numel() and cfg.edit_exclude_previous and edited_ids and edited_ids.get(idx) is not None:
            taken_ids = edited_ids[idx]
            if taken_ids.numel():
                taken = torch.zeros(mem.total_experts, dtype=torch.bool, device=cand.device)
                taken[taken_ids.to(cand.device)] = True
                cand = cand[~taken[cand]]
        if cand.numel() == 0:
            out[idx] = cand
            continue
        if scores is not None and idx in scores:
            score = scores[idx].to(x.device)[cand]
        elif cfg.edit_select_rule == "count":
            score = counts[cand].float()
        else:
            rows = mem.gather_experts(cand)[0]  # w_down rows of the candidates [n_cand, d]
            act = torch.sigmoid(rows @ x[kp].t())  # [n_cand, n_pos]
            score = (counts[cand].float() / counts.sum().clamp(min=1)) * act.mean(dim=1)
        take = min(cfg.edit_top_atoms, cand.numel())
        out[idx] = cand[score.topk(take).indices].sort().values
    return out

@torch.no_grad()
def grad_norm_scores(mounted: Dict[int, ParallelMemoryFFN]) -> Dict[int, torch.Tensor]:
    """Per-atom squared gradient norm of the write loss, summed over both matrices.

    Only atoms that the batch actually routed have a non-zero gradient, so this is a
    gradient-driven candidate ranking (spec §6, `edit_select_rule="grad"`). Call it right
    after the write loss has been back-propagated.
    """
    out: Dict[int, torch.Tensor] = {}
    for idx, w in mounted.items():
        rows = []
        for bank in w.memory.banks:
            for emb in (bank.w_down, bank.w_up):
                g = emb.weight.grad
                rows.append(
                    torch.zeros(emb.weight.shape[0], device=emb.weight.device)
                    if g is None
                    else g.detach().pow(2).sum(dim=1)
                )
        total = rows[0].clone()
        for r in rows[1:]:
            total = total + r
        out[idx] = total
    return out
