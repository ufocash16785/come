"""Config for CoME v3 (spec/come_spec_v3.md): a frozen pretrained backbone
with a parallel-mounted, zero-initialised DynamicCoEPEERLayer branch.

Only the fields the memory branch, the fixed data protocol and the stage
1/2 scripts actually read live here -- the from-scratch backbone, MoE/CoE
baselines and synthetic multi-hop axes of v1/v2 are intentionally gone.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional

import yaml

QUERY_NORM_TYPES = {"rmsnorm", "batchnorm", "layernorm"}
ROUTER_SHARING = {"independent", "shared"}
RESIDUAL_SCALE_MODES = {"inv_sqrt_c", "none", "learnable"}
NEW_BANK_KEY_INITS = {"query_kmeans", "query_sample", "random"}
NEW_BANK_V_INITS = {"zero", "small_normal"}
BANK_BIAS_MODES = {"learnable", "none"}
# --- v4 ReCo-PEER (spec/come_v4_recombination_spec.md §3) ---
REORDERING_MODES = {"discrete_ste", "soft_topk_chain", "permutation_pair"}
PROGRAM_GRANULARITIES = {"per_batch", "per_fact"}
BASIS_INIT_MODES = {"warmup_pool", "ffn_svd_split", "hybrid_ortho"}
PROGRAM_POOL_INITS = {"activation", "random"}
PROGRAM_ADDRESS_POSITIONS = {"qa", "all"}

# Single RTX 4090 (24GB) cap on the total number of micro-experts per
# mounted layer. Configs beyond it must set allow_large_memory (cloud).
MAX_EXPERTS_4090 = 65536


@dataclass
class Config:
    # --- run identity ---
    run_id: str = "dev"
    seed: int = 0
    allow_large_memory: bool = False

    # --- backbone (spec §1.1) ---
    backbone_name: str = "Qwen/Qwen2.5-0.5B"
    backbone_dtype: str = "bfloat16"  # dtype on CUDA; CPU always runs float32
    d_model: Optional[int] = None  # filled from the backbone by mount_memory()
    mount_layer_indices: List[int] = field(default_factory=lambda: [12])

    # --- memory branch (spec §1.2 / §3) ---
    bank_grid_sides: List[int] = field(default_factory=lambda: [256])
    chain_depth: int = 1
    n_retrieval_heads: int = 4
    total_active_neurons: int = 32
    query_dim: int = 256
    query_norm_type: str = "batchnorm"
    router_sharing: str = "independent"
    routing_window: int = 1
    window_fusion_alpha: float = 0.0
    inner_residual: bool = True
    residual_scale_mode: str = "inv_sqrt_c"
    residual_lambda: float = 1.0
    n_shared_neurons: int = 0
    bank_bias_mode: str = "learnable"
    use_homogeneous_batching: bool = True
    use_activation_checkpointing: bool = False

    # --- Bank growth cold-start (used from stage 4 on; kept so add_bank works) ---
    max_total_experts: int = 65536
    max_banks: int = 12
    new_bank_key_init: str = "query_kmeans"
    new_bank_v_init: str = "zero"
    # top-k each grown bank retrieves per head and chain step (None = top_k_per_step)
    grown_bank_top_k: Optional[int] = None
    base_bank_freeze_on_grow: bool = True

    # --- v4 ReCo-PEER: frozen micro-expert basis + ordered chain programs
    # (spec/come_v4_recombination_spec.md §2, variables in §3) ---
    # v3 behaviour is the default, so every v3 run stays bit-for-bit: the v4
    # config (configs/qwen05b_4090_v4.yaml) turns these on.
    enable_program_table: bool = False
    # lock every micro-expert's w_down / w_up (requires_grad = False): the only
    # thing a write may learn is the ordering / mixing of frozen experts
    freeze_micro_experts: bool = False
    # experts per program chain step (None = top_k_per_step, i.e. iso-compute with the base chain)
    k_per_step: Optional[int] = None
    # chain depth of the *program* chain (None = chain_depth). Kept separate because the
    # warmed-up checkpoint has per-step key tables only for its own C: varying the program
    # depth from a C=1 warm-up keeps the frozen basis identical across the comparison.
    program_chain_depth: Optional[int] = None
    # discrete_ste: hard top-k, straight-through gradient; soft_topk_chain: soft
    # weights over the whole candidate pool; permutation_pair: k=1 over a pair
    reordering_mode: str = "discrete_ste"
    # tau of the similarity gate; s_max < tau means the program is not applied at all
    program_routing_threshold: float = 0.75
    program_granularity: str = "per_batch"
    # learnable per-step scales gamma_t (False = pure recombination, the Test 1 ablation)
    allow_step_scalars: bool = False
    basis_init_mode: str = "warmup_pool"
    # sigma(kappa * (s_max - tau)): how hard the gate switches on above tau
    program_gate_sharpness: float = 20.0
    # candidate frozen experts a program step may choose from (>= k_per_step)
    program_candidate_pool: int = 16
    program_pool_init: str = "activation"
    # "strict": the tau gate decides. "open": entries fire wherever they are the nearest
    # address -- only for writing (a small gate at the write positions would starve the chain).
    program_gate_mode: str = "strict"
    # AdamW lr for the program parameters (logits / step scales / step encodings)
    update_lr_program: float = 0.05
    # AdamW lr for the micro-experts when freeze_micro_experts=false (the contrast arm).
    # Kept separate: the logits' lr applied to 117.4M atom coordinates destroys the basis.
    update_lr_experts: float = 3e-4
    # which positions of the write prompt supply the address key c_m and the candidate pool
    program_address_positions: str = "qa"
    # optional per-step position vector p_t inside the chain
    use_step_encoding: bool = False
    program_max_entries: int = 512

    # --- v5-A: sparse atom edits (spec/come_v5_spec.md §2, §6) ---
    # atoms a segment may edit, chosen by how strongly the write positions fire them
    edit_top_atoms: int = 2000
    edit_select_rule: str = "activation"
    edit_selection_scope: str = "per_batch"  # per_batch (8 facts) or per_segment (a quarter)
    edit_scope: str = "atoms"  # atoms | atoms+router (router = keys / query / norms / bank bias)  # activation | count
    # keep each expert row owned by one segment: that is what makes revocation exact
    edit_exclude_previous: bool = True
    journal_mode: str = "nonzero_rows"  # nonzero_rows | none
    revoke_mode: str = "journal"  # journal | weight_delta (the v3 contrast arm)

    # --- fixed data protocol (spec §2) ---
    data_dir: str = "data"
    data_seed: int = 20261201
    n_fewshot: int = 5
    max_new_tokens: int = 16
    eval_batch_size: int = 16
    eval_limit: Optional[int] = None  # cap examples per eval set (None = all)
    # stage 3 mid-stream points use this many examples per set; the before
    # and final points always use the full sets (None = full everywhere)
    eval_limit_intermediate: Optional[int] = 200

    # --- stage 2 warm-up ---
    seq_len: int = 512
    micro_batch_size: int = 8
    grad_accum_steps: int = 2
    warmup_steps: int = 3000
    warmup_lr: float = 1e-3
    weight_decay: float = 0.0
    lr_warmup_ratio: float = 0.05
    clip_grad: float = 1.0
    log_interval: int = 200
    val_batches: int = 16

    # --- stage 3 continual update (spec §4.2) ---
    fact_batch_size: int = 8
    update_steps_per_batch: int = 4
    update_lr_full_ft: float = 1e-5
    update_lr_lora: float = 1e-4
    update_lr_sparse: float = 2.0
    update_lr_memory_adam: float = 3e-4
    # "all": every branch parameter (keys and query projection move, so the
    # addresses of already-written facts drift); "values": only w_up / w_down
    memory_adam_scope: str = "all"
    update_lr_backbone_ft: float = 1e-6
    # Plan B (handover 9.w): replay. Every optimisation step of the write adds this many background
    # language-modelling batches (proxy for the pre-training data, which we do not have), weighted by
    # replay_weight, to the fact loss. 0 = no replay (every earlier run).
    replay_batches_per_step: int = 0
    replay_weight: float = 1.0
    replay_batch_size: int = 8
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    sparse_top_t: int = 500
    # sparse_adam: AdamW (fresh state every batch) on the TF-IDF-selected slots only.
    # sparse_df_source: what "common" means for the TF-IDF idf term --
    #   background: slot access over pre-training-style text (the sparse_memory baseline)
    #   stream:     slot access over the fact batches themselves, so slots that every
    #               fact (and the Q:/A: template) uses get idf ~ 0 and are never written
    update_lr_sparse_adam: float = 3e-3
    # write the stream facts inside the 5-shot evaluation prompt instead of the bare `Q: ..\nA:` form
    write_fewshot: bool = False
    # write each fact with 0, 2 or 5 shots in turn (needs write_fewshot=true); tests whether storage
    # that was written in one prompt style is readable in the others
    write_shots_mix: bool = False
    # "all": every position of the written prompt sends gradient into the memory branch.
    # "qa":  only the target question, its "\nA:" and the answer do; few-shot examples and
    #        the "Q:" tag (identical in every prompt) are read through but not written through.
    # "qa_gated": like "qa", and the branch is also silent at the other positions in the forward
    #        pass (during the write and in the QA evaluations of the run): no collateral output on
    #        positions the write never optimised. GSM8K NLL is measured with the branch fully on.
    write_positions: str = "all"
    sparse_df_source: str = "background"
    tfidf_background_batches: int = 200
    eval_every_facts: int = 250

    # --- gates (spec §4) ---
    gate_min_nq_f1: float = 5.0
    gate_max_nq_f1_drop: float = 1.0
    # Routing-collapse gate. Raw slot usage % is only reported: a low value
    # on an additive branch means spare capacity, not necessarily collapse.
    gate_min_effective_slots_pct: float = 5.0
    gate_max_top1pct_share: float = 50.0

    # derived by validate()
    top_k_per_step: Optional[int] = None
    init_total_experts: Optional[int] = None
    program_k_per_step: Optional[int] = None

    def __post_init__(self) -> None:
        """Coerce and type-check scalar fields. PyYAML reads `1e-6` (no
        decimal point) as a *string*, so a YAML file or `--override lr=1e-6`
        would otherwise hand a str to the optimizer long after startup."""
        for name, f in self.__dataclass_fields__.items():
            kind = str(f.type).replace("typing.", "")
            optional = kind.startswith("Optional[")
            if optional:
                kind = kind[len("Optional["):-1]
            if kind not in {"float", "int", "bool", "str"}:
                continue
            value = getattr(self, name)
            if value is None:
                assert optional, f"{name} must not be null"
                continue
            try:
                if kind == "float" and not isinstance(value, bool):
                    value = float(value)
                elif kind == "int" and isinstance(value, str):
                    value = int(value)
            except ValueError:
                raise TypeError(f"config field {name}={value!r} is not a valid {kind}") from None
            ok = {
                "float": isinstance(value, float),
                "int": isinstance(value, int) and not isinstance(value, bool),
                "bool": isinstance(value, bool),
                "str": isinstance(value, str),
            }[kind]
            if not ok:
                raise TypeError(f"config field {name}={value!r} must be {kind}, got {type(value).__name__}")
            setattr(self, name, value)

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> "Config":
        assert self.query_norm_type in QUERY_NORM_TYPES
        assert self.router_sharing in ROUTER_SHARING
        assert self.residual_scale_mode in RESIDUAL_SCALE_MODES
        assert self.new_bank_key_init in NEW_BANK_KEY_INITS
        assert self.new_bank_v_init in NEW_BANK_V_INITS
        assert self.bank_bias_mode in BANK_BIAS_MODES
        assert self.backbone_dtype in {"bfloat16", "float16", "float32"}
        assert len(self.mount_layer_indices) >= 1
        assert len(set(self.mount_layer_indices)) == len(self.mount_layer_indices)
        assert self.chain_depth >= 1 and self.n_retrieval_heads >= 1
        assert self.query_dim % 2 == 0, "query_dim must be even for Product Key splitting"

        assert len(self.bank_grid_sides) >= 1 and all(m >= 2 for m in self.bank_grid_sides)
        assert len(self.bank_grid_sides) <= self.max_banks
        assert self.grown_bank_top_k is None or self.grown_bank_top_k >= 1
        assert self.memory_adam_scope in {"all", "values"}
        assert self.replay_batches_per_step >= 0 and self.replay_weight >= 0 and self.replay_batch_size >= 1
        assert self.sparse_df_source in {"background", "stream"}
        assert self.write_positions in {"all", "qa", "qa_gated"}
        assert not self.write_shots_mix or self.write_fewshot, "write_shots_mix requires write_fewshot=true"
        self.init_total_experts = sum(m * m for m in self.bank_grid_sides)
        cap = self.max_total_experts if self.allow_large_memory else min(
            self.max_total_experts, MAX_EXPERTS_4090
        )
        assert self.init_total_experts <= cap, (
            f"init_total_experts={self.init_total_experts} exceeds the cap {cap}; "
            "set allow_large_memory=true (and raise max_total_experts) for cloud runs"
        )

        denom = self.chain_depth * self.n_retrieval_heads
        assert self.total_active_neurons % denom == 0, (
            "total_active_neurons must be divisible by chain_depth * n_retrieval_heads"
        )
        self.top_k_per_step = self.total_active_neurons // denom
        assert self.top_k_per_step >= 1
        assert sum(min(m, self.top_k_per_step) for m in self.bank_grid_sides) >= self.top_k_per_step, (
            "combined per-bank candidate pool must be >= top_k_per_step"
        )

        # --- v4 ReCo-PEER ---
        assert self.reordering_mode in REORDERING_MODES
        assert self.program_granularity in PROGRAM_GRANULARITIES
        assert self.basis_init_mode in BASIS_INIT_MODES
        assert self.program_pool_init in PROGRAM_POOL_INITS
        assert self.program_address_positions in PROGRAM_ADDRESS_POSITIONS
        assert self.program_gate_mode in {"strict", "open"}
        assert self.update_lr_program > 0 and self.update_lr_experts > 0
        assert self.edit_select_rule in {"activation", "count", "tfidf", "grad"}
        assert self.edit_selection_scope in {"per_batch", "per_segment"}
        assert self.edit_scope in {"atoms", "atoms+router"}
        assert self.journal_mode in {"nonzero_rows", "none"}
        assert self.revoke_mode in {"journal", "weight_delta"}
        assert self.edit_top_atoms >= 1  # clamped to the pool size at use time
        assert self.revoke_mode != "journal" or self.journal_mode == "nonzero_rows", (
            "revocation by journal needs journal_mode=nonzero_rows"
        )
        assert 0.0 < self.program_routing_threshold <= 1.0, "program_routing_threshold is a cosine threshold in (0, 1]"
        assert self.program_gate_sharpness > 0.0
        assert 1 <= self.program_max_entries
        assert self.k_per_step is None or self.k_per_step >= 1
        assert self.program_chain_depth is None or self.program_chain_depth >= 1
        self.program_k_per_step = self.k_per_step or self.top_k_per_step
        if self.reordering_mode == "permutation_pair":
            # an explicit pair: each step picks one of exactly two frozen experts
            assert self.program_k_per_step == 1, "permutation_pair needs k_per_step=1"
            assert self.program_candidate_pool == 2, "permutation_pair needs program_candidate_pool=2"
        else:
            assert self.program_candidate_pool >= self.program_k_per_step, (
                "program_candidate_pool must be >= k_per_step"
            )
        assert self.init_total_experts >= self.program_candidate_pool, (
            "the frozen pool must be at least as large as a program's candidate pool"
        )
        return self


def load_config(path: str, overrides: Optional[List[str]] = None) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    for item in overrides or []:
        key, _, value = item.partition("=")
        assert key in Config.__dataclass_fields__, f"unknown config key: {key}"
        raw[key] = yaml.safe_load(value)
    return Config(**raw).validate()
