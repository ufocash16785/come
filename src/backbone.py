"""Backbone + tokenizer loading. Real runs load a pretrained HF causal LM;
`--dry-run` builds a tiny randomly-initialised Qwen2 with a byte-level
tokenizer so every code path runs on CPU with nothing downloaded.
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from config import Config


class TokenizerAdapter:
    """The minimal tokenizer surface the rest of the repo uses."""

    pad_token_id: int
    eos_token_id: int

    def encode(self, text: str) -> List[int]:
        raise NotImplementedError

    def decode(self, ids: List[int]) -> str:
        raise NotImplementedError


class ByteTokenizer(TokenizerAdapter):
    """UTF-8 bytes as tokens; ids 256/257 are pad/eos. Dry-run only."""

    vocab_size = 258
    pad_token_id = 256
    eos_token_id = 257

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: List[int]) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class HFTokenizer(TokenizerAdapter):
    def __init__(self, tok):
        self.tok = tok
        self.eos_token_id = tok.eos_token_id
        self.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def encode(self, text: str) -> List[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: List[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_backbone(cfg: Config, dry_run: bool = False) -> Tuple[nn.Module, TokenizerAdapter, torch.device]:
    device = pick_device()
    if dry_run:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(cfg.seed)
        tok = ByteTokenizer()
        tiny = Qwen2Config(
            vocab_size=tok.vocab_size,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=1024,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            bos_token_id=tok.eos_token_id,
        )
        model = Qwen2ForCausalLM(tiny).to(device)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = getattr(torch, cfg.backbone_dtype) if device.type == "cuda" else torch.float32
        tok = HFTokenizer(AutoTokenizer.from_pretrained(cfg.backbone_name))
        model = AutoModelForCausalLM.from_pretrained(cfg.backbone_name, torch_dtype=dtype).to(device)
    model.eval()
    return model, tok, device
