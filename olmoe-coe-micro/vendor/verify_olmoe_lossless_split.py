"""Lossless Expert Splitting verification script for allenai/OLMoE-1B-7B-0924.

Verifies that splitting 64 coarse SwiGLU experts (intermediate_size=1024) in a
target Transformer layer into 64 * S micro-experts (width = 1024 // S) produces
mathematically identical layer outputs and full-model logits (0 error in fp32,
machine-epsilon in bf16) when equivalent micro-expert groups are routed.

Usage:
  # 1. Quick CPU/GPU sanity check on tiny random OlmoeConfig (< 5 sec):
  python3 verify_olmoe_lossless_split.py --dry-run

  # 2. Full verification on RTX 4090 (bf16, ~14 GB VRAM, < 5 min incl. load):
  python3 verify_olmoe_lossless_split.py --layer-idx 8 --slices-per-expert 16
"""

from __future__ import annotations

import argparse
import time
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, OlmoeConfig, OlmoeForCausalLM


def extract_expert_weights(
    mlp: nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract (W_gate, W_up, W_down) with shapes [E, I, H], [E, I, H], [E, H, I]."""
    experts = mlp.experts
    if hasattr(experts, "gate_up_proj"):
        # Newer transformers fused OlmoeExperts:
        # gate_up_proj: [E, 2*I, H], down_proj: [E, H, I]
        w_gu = experts.gate_up_proj.detach()
        w_down = experts.down_proj.detach()
        inter = w_down.shape[-1]
        w_gate = w_gu[:, :inter, :]
        w_up = w_gu[:, inter:, :]
        return w_gate, w_up, w_down

    # Classic ModuleList of OlmoeMLP
    w_gate = torch.stack([e.gate_proj.weight.detach() for e in experts], dim=0)
    w_up = torch.stack([e.up_proj.weight.detach() for e in experts], dim=0)
    w_down = torch.stack([e.down_proj.weight.detach() for e in experts], dim=0)
    return w_gate, w_up, w_down


class SplitMicroExpertLayer(nn.Module):
    """Exact lossless micro-expert replacement for OlmoeSparseMoeBlock."""

    def __init__(self, orig_mlp: nn.Module, slices_per_expert: int) -> None:
        super().__init__()
        w_gate, w_up, w_down = extract_expert_weights(orig_mlp)
        n_coarse, inter_size, hidden_size = w_gate.shape
        assert inter_size % slices_per_expert == 0, (
            f"intermediate_size ({inter_size}) must be divisible by slices_per_expert ({slices_per_expert})"
        )

        self.n_coarse = n_coarse
        self.slices_per_expert = slices_per_expert
        self.d_micro = inter_size // slices_per_expert
        self.n_micro = n_coarse * slices_per_expert
        self.top_k = orig_mlp.top_k
        self.norm_topk_prob = getattr(orig_mlp, "norm_topk_prob", False)

        # Keep exact router weight from pretrained OLMoE
        router_w = orig_mlp.gate.weight.detach().clone()
        self.router_weight = nn.Parameter(router_w)

        # Flatten [E, S, d_micro, H] -> [E*S, d_micro, H]
        self.micro_gate = nn.Parameter(
            w_gate.reshape(self.n_micro, self.d_micro, hidden_size).contiguous()
        )
        self.micro_up = nn.Parameter(
            w_up.reshape(self.n_micro, self.d_micro, hidden_size).contiguous()
        )
        # w_down: [E, H, S, d_micro] -> [E, S, H, d_micro] -> [E*S, H, d_micro]
        self.micro_down = nn.Parameter(
            w_down.reshape(n_coarse, hidden_size, slices_per_expert, self.d_micro)
            .permute(0, 2, 1, 3)
            .reshape(self.n_micro, hidden_size, self.d_micro)
            .contiguous()
        )

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        x = hidden_states.reshape(-1, hidden_dim)

        # Exact same routing calculation as OlmoeSparseMoeBlock (softmax in fp32)
        router_logits = F.linear(x, self.router_weight)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
        topk_weights, topk_coarse_idx = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        topk_weights = topk_weights.to(x.dtype)

        # Expand each selected coarse expert e -> all S micro-experts [e*S, ..., e*S + S - 1]
        s = self.slices_per_expert
        offsets = torch.arange(s, device=x.device, dtype=topk_coarse_idx.dtype)
        micro_idx = (topk_coarse_idx.unsqueeze(-1) * s + offsets).reshape(-1, self.top_k * s)
        micro_weights = topk_weights.unsqueeze(-1).expand(-1, -1, s).reshape(-1, self.top_k * s)

        # Gather micro-experts and compute SwiGLU:
        # w_g, w_u: [N_tok, K*S, d_micro, H]; w_d: [N_tok, K*S, H, d_micro]
        w_g = self.micro_gate[micro_idx]
        w_u = self.micro_up[micro_idx]
        w_d = self.micro_down[micro_idx]

        gate_act = F.silu(torch.einsum("nd,nkmd->nkm", x, w_g))
        up_val = torch.einsum("nd,nkmd->nkm", x, w_u)
        hidden = gate_act * up_val
        micro_out = torch.einsum("nkm,nkdm->nkd", hidden, w_d)
        out = torch.einsum("nkd,nk->nd", micro_out, micro_weights)

        return out.reshape(batch_size, seq_len, hidden_dim), router_logits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0924")
    parser.add_argument("--layer-idx", type=int, default=8)
    parser.add_argument("--slices-per-expert", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    if args.dry_run:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float32
        cfg = OlmoeConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_experts=8,
            num_experts_per_tok=2,
            norm_topk_prob=False,
        )
        model = OlmoeForCausalLM(cfg).to(device=device, dtype=dtype)
        args.layer_idx = 2
        input_ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        print(f"Loading {args.model_id} in {dtype} on {device}...")
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id, torch_dtype=dtype, device_map=device
        )
        prompts = [
            "The Eiffel Tower is located in the city of",
            "In quantum mechanics, the uncertainty principle states that",
        ]
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        input_ids = tokenizer(prompts, return_tensors="pt", padding=True).input_ids.to(device)

    model.eval()
    target_block = model.model.layers[args.layer_idx]
    orig_mlp = target_block.mlp

    # Hook to capture exact layer MLP output before replacement
    captured = {}

    def hook_fn(_mod, _inp, output):
        captured["mlp_out"] = (output[0] if isinstance(output, tuple) else output).detach().clone()

    handle = orig_mlp.register_forward_hook(hook_fn)
    with torch.no_grad():
        logits_orig = model(input_ids=input_ids).logits.detach().clone()
    handle.remove()
    mlp_out_orig = captured["mlp_out"]

    # Replace target layer's MLP with lossless SplitMicroExpertLayer
    split_mlp = SplitMicroExpertLayer(orig_mlp, slices_per_expert=args.slices_per_expert).to(
        device=device, dtype=dtype
    )
    split_mlp.eval()
    target_block.mlp = split_mlp

    captured.clear()
    handle = split_mlp.register_forward_hook(hook_fn)
    with torch.no_grad():
        logits_split = model(input_ids=input_ids).logits.detach().clone()
    handle.remove()
    mlp_out_split = captured["mlp_out"]

    mlp_max_diff = (mlp_out_orig - mlp_out_split).abs().max().item()
    mlp_mean_diff = (mlp_out_orig - mlp_out_split).abs().mean().item()
    logit_max_diff = (logits_orig - logits_split).abs().max().item()
    logit_mean_diff = (logits_orig - logits_split).abs().mean().item()
    top1_match = torch.equal(logits_orig.argmax(dim=-1), logits_split.argmax(dim=-1))

    tol = 1e-5 if dtype == torch.float32 else 2e-2  # bf16 accumulation order tolerance
    print("=== OLMoE Lossless Expert Splitting Report ===")
    print(f"layer_idx={args.layer_idx}, coarse_experts={split_mlp.n_coarse}, "
          f"micro_experts={split_mlp.n_micro}, d_micro={split_mlp.d_micro}, dtype={dtype}")
    print(f"Layer MLP output max_abs_diff = {mlp_max_diff:.6e}, mean_abs_diff = {mlp_mean_diff:.6e}")
    print(f"Full model logits max_abs_diff = {logit_max_diff:.6e}, mean_abs_diff = {logit_mean_diff:.6e}")
    print(f"Greedy argmax token match = {top1_match}")
    print(f"Elapsed: {time.time() - t0:.1f}s")

    assert top1_match, "Argmax predictions diverged after lossless split!"
    assert mlp_max_diff <= tol, f"MLP diff {mlp_max_diff} exceeded tolerance {tol}"
    assert logit_max_diff <= tol, f"Logit diff {logit_max_diff} exceeded tolerance {tol}"
    print("STATUS: LOSSLESS_SPLIT_VERIFIED")


if __name__ == "__main__":
    main()