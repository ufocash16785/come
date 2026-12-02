"""Parallel mount (spec/come_spec_v3.md §1.2): put a zero-initialised
`DynamicCoEPEERLayer` *next to* a pretrained decoder layer's FFN instead of
replacing it.

    h_out = FFN_orig(h) + delta_mem(h)

Every Bank's `w_up` starts at zero, so at mount time `delta_mem == 0` and
the model is bit-for-bit the pretrained model -- no healing phase needed.
The branch always runs in float32 (input cast up, output cast back) so a
bf16 backbone never forces bf16 parameter updates on the memory.
"""
from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn

from config import Config
from dynamic_bank_pool import DynamicCoEPEERLayer


class ParallelMemoryFFN(nn.Module):
    """Drop-in for a decoder layer's `.mlp`: original FFN + memory delta."""

    def __init__(self, orig_ffn: nn.Module, memory: DynamicCoEPEERLayer):
        super().__init__()
        self.orig_ffn = orig_ffn
        self.memory = memory
        self.memory_enabled = True
        # [B, T, 1] bool or None. Where False, the branch output is detached: the
        # forward value is unchanged, but a write sends no gradient through that
        # position (cfg.write_positions). Set per batch by the caller, then cleared.
        self.grad_mask = None
        # [B, T, 1] float or None. Multiplies the branch output (forward value AND gradient): the
        # branch is silent at positions where it is 0. Applied only to a pass whose length is T
        # (the prompt pass of generate; one-token decode steps are left alone).
        self.read_mask = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.orig_ffn(x)
        if not self.memory_enabled:
            return out
        delta = self.memory.forward_delta(x.to(torch.float32))
        if self.read_mask is not None and self.read_mask.shape[1] == delta.shape[1]:
            delta = delta * self.read_mask.to(delta.dtype)
        if self.grad_mask is not None:
            delta = torch.where(self.grad_mask, delta, delta.detach())
        return out + delta.to(out.dtype)


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """The list of decoder blocks of a HF causal LM (Qwen2 / Llama style)."""
    base = getattr(model, "model", None)
    layers = getattr(base, "layers", None)
    if layers is None:
        raise ValueError("unsupported backbone: expected `model.model.layers` (Qwen2/Llama layout)")
    return layers


def mount_memory(model: nn.Module, cfg: Config) -> Dict[int, ParallelMemoryFFN]:
    """Freeze the whole backbone and mount one memory branch per index in
    `cfg.mount_layer_indices`. Returns {layer_idx: wrapper}. Sets
    `cfg.d_model` from the backbone when it is not given."""
    layers = decoder_layers(model)
    hidden = model.config.hidden_size
    if cfg.d_model is None:
        cfg.d_model = hidden
    assert cfg.d_model == hidden, f"cfg.d_model={cfg.d_model} != backbone hidden_size={hidden}"
    assert all(0 <= i < len(layers) for i in cfg.mount_layer_indices), (
        f"mount_layer_indices {cfg.mount_layer_indices} out of range for {len(layers)} layers"
    )

    for p in model.parameters():
        p.requires_grad_(False)

    device = next(model.parameters()).device
    mounted: Dict[int, ParallelMemoryFFN] = {}
    for idx in cfg.mount_layer_indices:
        layer = layers[idx]
        if isinstance(layer.mlp, ParallelMemoryFFN):
            raise ValueError(f"layer {idx} already has a memory branch mounted")
        memory = DynamicCoEPEERLayer(cfg)
        for bank in memory.banks:
            nn.init.zeros_(bank.w_up.weight)
        memory.to(device=device, dtype=torch.float32)
        wrapper = ParallelMemoryFFN(layer.mlp, memory)
        layer.mlp = wrapper
        mounted[idx] = wrapper
    return mounted


def memory_parameters(mounted: Dict[int, ParallelMemoryFFN]) -> List[nn.Parameter]:
    return [p for w in mounted.values() for p in w.memory.parameters() if p.requires_grad]


def set_memory_enabled(mounted: Dict[int, ParallelMemoryFFN], enabled: bool) -> None:
    for w in mounted.values():
        w.memory_enabled = enabled


def memory_state_dict(mounted: Dict[int, ParallelMemoryFFN]) -> Dict[str, Dict[str, torch.Tensor]]:
    """Only the branch weights -- the frozen backbone is never re-saved.
    Tensors are cloned so the snapshot does not alias the live parameters."""
    out = {}
    for idx, w in mounted.items():
        layer_state = {k: v.detach().clone() for k, v in w.memory.state_dict().items()}
        # which banks are the competing base pool; the rest are additive grown banks
        layer_state[N_BASE_KEY] = torch.tensor(w.memory.n_base)
        out[str(idx)] = layer_state
    return out


N_BASE_KEY = "__n_base__"


def load_memory_state_dict(
    mounted: Dict[int, ParallelMemoryFFN], state: Dict[str, Dict[str, torch.Tensor]]
) -> None:
    """Load branch weights, rebuilding any grown banks the snapshot holds.

    Grown banks are not in `cfg.bank_grid_sides`, so a freshly mounted layer
    lacks them; they are re-created here (side inferred from the tensor
    shape) as additive banks before the weights are loaded. A snapshot whose
    base-pool size differs from the layer's is refused: listing a grown
    bank's side in `bank_grid_sides` would silently turn it into a competing
    base bank and compute a different function. `requires_grad` flags are
    not part of a snapshot -- re-apply freezing after loading."""
    for idx, w in mounted.items():
        layer_state = dict(state[str(idx)])
        mem = w.memory
        n_base = layer_state.pop(N_BASE_KEY, None)  # absent in snapshots older than grown banks
        if n_base is not None and int(n_base) != mem.n_base:
            raise ValueError(
                f"layer {idx}: snapshot has a base pool of {int(n_base)} bank(s) but the layer was built "
                f"with {mem.n_base} (cfg.bank_grid_sides); grown banks must not be listed in bank_grid_sides"
            )
        n_banks = 1 + max(int(k.split(".")[1]) for k in layer_state if k.startswith("banks."))
        for b in range(len(mem.banks), n_banks):
            n_slots = layer_state[f"banks.{b}.w_down.weight"].shape[0]
            side = math.isqrt(n_slots)
            assert side * side == n_slots, f"layer {idx} bank {b}: {n_slots} slots is not a square"
            mem.append_grown_bank(side)
        mem.load_state_dict(layer_state)
