"""Minimal diagnosis of the Stage-1 training-step crash (cudaErrorNotReady).

No step-0 evals: load -> build micro arm -> one forward -> backward -> optim step,
printing VRAM after every phase. Flags let one hypothesis be tested per process, since a
CUDA fault poisons the context.

  --optim {adam8bit,adamw}      optimizer under test
  --table-dtype {param,float32} keep trainable tables in bf16, or store fp32 and cast
                                the gathered slice to bf16 for compute
  --ckpt                        gradient checkpointing on
  --steps N                     number of steps (default 2)
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stage1_train import MicroLayer  # noqa: E402


def vram(tag):
    if torch.cuda.is_available():
        print(f"  [{tag}] allocated={torch.cuda.memory_allocated()/2**20:.0f} MB "
              f"peaked={torch.cuda.max_memory_allocated()/2**20:.0f} MB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="allenai/OLMoE-1B-7B-0125")
    ap.add_argument("--layer-idx", type=int, default=8)
    ap.add_argument("--arm", default="micro_coe", choices=["orig", "micro_flat", "micro_coe"])
    ap.add_argument("--optim", default="adam8bit", choices=["adam8bit", "adamw"])
    ap.add_argument("--table-dtype", default="param", choices=["param", "float32"])
    ap.add_argument("--ckpt", action="store_true")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=32)
    args = ap.parse_args()

    dev, dt = "cuda", torch.bfloat16
    print(f"config: arm={args.arm} optim={args.optim} tables={args.table_dtype} "
          f"ckpt={args.ckpt} chunk={args.chunk}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dt, device_map=dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    vram("after load")

    blk = model.model.layers[args.layer_idx]
    orig_mlp = blk.mlp
    if args.arm == "orig":
        for pp in orig_mlp.parameters():
            pp.requires_grad_(True)
        module = orig_mlp
        groups = [{"params": list(orig_mlp.parameters()), "lr": 5e-5}]
        micro = None
    else:
        micro = MicroLayer(
            orig_mlp,
            slices_per_expert=16,
            chain_depth=2 if args.arm == "micro_coe" else 1,
            top_k_per_step=64 if args.arm == "micro_coe" else 128,
            gamma2=0.1,
            chunk=args.chunk,
            routing_mode="free_micro",
        )
        if args.table_dtype == "float32":
            micro.micro_gate.data = micro.micro_gate.data.float()
            micro.micro_up.data = micro.micro_up.data.float()
            micro.micro_down.data = micro.micro_down.data.float()
            micro.router1.data = micro.router1.data.float()
            micro.router2.data = micro.router2.data.float()
            micro._cast_to_bf16 = True
        blk.mlp = micro
        module = micro
        groups = [
            {"params": [micro.micro_gate, micro.micro_up, micro.micro_down], "lr": 5e-5},
            {"params": [micro.router1, micro.router2], "lr": 2e-4},
        ]
    if args.ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    vram("after micro build")

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable = {n_train/1e6:.2f}M", flush=True)

    if args.optim == "adam8bit":
        import bitsandbytes as bnb

        optim = bnb.optim.Adam8bit(groups)
    else:
        optim = torch.optim.AdamW(groups)
    print(f"optimizer = {type(optim).__name__}", flush=True)

    ids = torch.randint(0, 1024, (args.batch, args.seq_len), device=dev)
    for step in range(args.steps):
        t0 = time.time()
        try:
            out = model(input_ids=ids, labels=ids)
            loss = out.loss
            vram(f"step{step} fwd (loss={loss.item():.4f})")
            aux = module.aux_loss if micro is not None else torch.zeros((), device=dev)
            (loss + 0.01 * aux.to(loss.device)).backward()
            vram(f"step{step} bwd")
            gn = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optim.step()
            optim.zero_grad(set_to_none=True)
            vram(f"step{step} optim")
            print(f"  step {step} OK loss={loss.item():.4f} aux={float(aux):.4f} "
                  f"gnorm={float(gn):.3f} {time.time()-t0:.1f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  step {step} FAILED: {type(exc).__name__}: {exc}", flush=True)
            raise
    print("DIAG_OK", flush=True)


if __name__ == "__main__":
    main()
