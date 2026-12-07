"""Per-segment journal of the micro-expert rows a sparse write touched
(spec/come_v5_spec.md §2).

v3 revoked a segment by subtracting the weight difference, which assumes the
update is expressible as a linear delta and leaves a residue in practice (the
handover's E = 0.94 / 0.97). v5 instead records **the rows as they were before the
write** and revokes by assigning them back:

    revoke(segment)  <=>  w[rows] = snapshot[rows]

That is bit-exact by construction -- no arithmetic on the weights at all -- as long
as no two segments edit the same row (the selection excludes atoms an earlier
segment already edited, `edit_exclude_previous`). Overlap is counted and reported,
not assumed away.

Only rows that actually changed are kept, so a segment costs
`n_atoms * 2 * d_model * 4` bytes (2,000 atoms at d=896 -> ~14 MB) instead of the
258 MB of a dense difference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class SegmentEdit:
    segment: int
    # one entry per bank: {"bank": int, "local": LongTensor[n], "down": [n,d], "up": [n,d]}
    rows: List[dict] = field(default_factory=list)
    n_facts: int = 0
    n_positions: int = 0
    n_overlap: int = 0  # rows this segment shares with an earlier one (0 = revocable in any order)

    @property
    def n_atoms(self) -> int:
        return sum(int(r["local"].numel()) for r in self.rows if r.get("kind") != "param")

    @property
    def exact_revocable(self) -> bool:
        return self.n_overlap == 0


class EditJournal:
    """Snapshot / commit / revoke of the edited expert rows, per stream segment."""

    def __init__(self) -> None:
        self.edits: Dict[int, SegmentEdit] = {}
        self._owner = None  # the memory module this journal describes (guards cross-layer use)

    def _check_owner(self, mem) -> None:
        """One journal belongs to one layer: restoring rows into another layer's weights is
        silently wrong (the rows exist there too) and must not pass."""
        if self._owner is None:
            self._owner = mem
        assert self._owner is mem, (
            "this journal belongs to a different layer than the memory passed in; "
            "revoking it would write one layer's saved rows into another layer"
        )

    # ---------- bookkeeping ----------

    @property
    def edited_ids(self) -> torch.Tensor:
        """Global ids edited by any segment so far (so the next segment can avoid them)."""
        out = []
        for edit in self.edits.values():
            for row in edit.rows:
                if row.get("kind") == "param":
                    continue
                out.append(row["local"] + row["offset"])
        return torch.cat(out) if out else torch.empty(0, dtype=torch.long)

    def cost_bytes(self, segment: Optional[int] = None) -> Dict[str, int]:
        # whole-tensor (router) entries count by their own size
        edits = [self.edits[segment]] if segment is not None else list(self.edits.values())
        n_atoms = sum(e.n_atoms for e in edits)
        n_bytes = sum(
            int(r["down"].numel() + r["up"].numel()) * 4
            if r.get("kind") != "param"
            else int(r["before"].numel()) * 4
            for e in edits
            for r in e.rows
        )
        return {"segments": len(edits), "atoms": n_atoms, "bytes": n_bytes}

    # ---------- snapshot / commit ----------

    @torch.no_grad()
    def snapshot(self, mem, ids: torch.Tensor) -> List[dict]:
        """CPU copies of the given global ids' w_down / w_up rows, grouped per bank."""
        self._check_owner(mem)
        ids = ids.to(torch.long).cpu()
        snap: List[dict] = []
        for b, (bank, offset) in enumerate(zip(mem.banks, mem.expert_offsets())):
            mask = (ids >= offset) & (ids < offset + bank.n_experts)
            if not bool(mask.any()):
                continue
            local = (ids[mask] - offset).to(bank.w_down.weight.device)
            snap.append(
                {
                    "bank": b,
                    "offset": offset,
                    "local": local.cpu(),
                    "down": bank.w_down.weight.data[local].detach().to("cpu", copy=True),
                    "up": bank.w_up.weight.data[local].detach().to("cpu", copy=True),
                }
            )
        return snap

    @torch.no_grad()
    def commit(
        self,
        segment: int,
        mem,
        snap: List[dict],
        n_facts: int = 0,
        n_positions: int = 0,
    ) -> SegmentEdit:
        """Keep only the rows that actually changed; store their *before* values."""
        self._check_owner(mem)
        already = set()
        for other_seg, other in self.edits.items():
            if other_seg == segment:
                continue
            for row in other.rows:
                if row.get("kind") == "param":
                    continue
                already.update(int(i) + int(row["offset"]) for i in row["local"])
        edit = SegmentEdit(segment=segment, n_facts=n_facts, n_positions=n_positions)
        for row in snap:
            b, local = row["bank"], row["local"]
            bank = mem.banks[b]
            now_down = bank.w_down.weight.data[local.to(bank.w_down.weight.device)]
            now_up = bank.w_up.weight.data[local.to(bank.w_up.weight.device)]
            changed = (now_down != row["down"].to(now_down.device)).any(dim=1) | (
                now_up != row["up"].to(now_up.device)
            ).any(dim=1)
            if not bool(changed.any()):
                continue
            keep = changed.cpu()
            kept_local = local[keep]
            edit.n_overlap += sum(1 for i in kept_local.tolist() if int(i) + row["offset"] in already)
            edit.rows.append(
                {
                    "bank": b,
                    "offset": row["offset"],
                    "local": kept_local,
                    "down": row["down"][keep].clone(),
                    "up": row["up"][keep].clone(),
                }
            )
        prev = self.edits.get(segment)
        if prev is None:
            self.edits[segment] = edit
            return edit

        # Same segment, later batch: keep the snapshot the segment started from and never
        # overwrite a row that an earlier batch of this segment already saved.
        seen = set()
        for row in prev.rows:
            if row.get("kind") == "param":
                continue
            seen.update(int(i) + int(row["offset"]) for i in row["local"])
        for row in edit.rows:
            ids = [int(i) + int(row["offset"]) for i in row["local"]]
            keep = torch.tensor(
                [j for j, gid in enumerate(ids) if gid not in seen],
                dtype=torch.long,
            )
            if keep.numel() == 0:
                continue
            row = {
                "bank": row["bank"],
                "offset": row["offset"],
                "local": row["local"][keep],
                "down": row["down"][keep],
                "up": row["up"][keep],
            }
            seen.update(int(i) + int(row["offset"]) for i in row["local"])
            matched = False
            for slot, old in enumerate(prev.rows):
                if old.get("kind") == "param":
                    continue
                if old["bank"] == row["bank"]:
                    prev.rows[slot] = {
                        "bank": old["bank"],
                        "offset": old["offset"],
                        "local": torch.cat([old["local"], row["local"]]),
                        "down": torch.cat([old["down"], row["down"]]),
                        "up": torch.cat([old["up"], row["up"]]),
                    }
                    matched = True
                    break
            if not matched:
                # the segment's first atom rows arriving after a whole-tensor entry: append,
                # never drop (dropping them silently loses the before-image)
                prev.rows.append(row)
        prev.n_facts = max(prev.n_facts, edit.n_facts)
        prev.n_positions += edit.n_positions
        prev.n_overlap += edit.n_overlap
        return prev

    # ---------- revocation ----------

    @torch.no_grad()
    def revoke(self, mem, segment: int) -> dict:
        """Restore the segment's rows to their pre-write values (assignment, not subtraction).

        Returns counts plus a bit-exactness check over exactly those rows.
        """
        self._check_owner(mem)
        edit = self.edits.get(segment)
        if edit is None:
            return {"segment": segment, "atoms": 0, "restored": 0, "exact": True, "segments_left": len(self.edits)}
        restored = mismatched = 0
        for row in edit.rows:
            if row.get("kind") == "param":
                name = row["name"]
                tgt = dict(mem.named_parameters())[name]
                tgt.data.copy_(row["before"].to(tgt.device))
                restored += int(tgt.numel())
                mismatched += int((tgt.data != row["before"].to(tgt.device)).any())
                continue
            bank = mem.banks[row["bank"]]
            local = row["local"].to(bank.w_down.weight.device)
            bank.w_down.weight.data[local] = row["down"].to(bank.w_down.weight.device)
            bank.w_up.weight.data[local] = row["up"].to(bank.w_up.weight.device)
            restored += int(local.numel())
            mismatched += int(
                (
                    (bank.w_down.weight.data[local] != row["down"].to(bank.w_down.weight.device)).any(dim=1)
                    | (bank.w_up.weight.data[local] != row["up"].to(bank.w_up.weight.device)).any(dim=1)
                ).sum()
            )
        del self.edits[segment]
        return {
            "segment": segment,
            "atoms": edit.n_atoms,
            "restored": restored,
            "mismatched_rows": mismatched,
            "exact": mismatched == 0 and edit.exact_revocable,
            "segments_left": len(self.edits),
        }

    # ---------- reporting ----------

    def summary(self) -> List[dict]:
        return [
            {
                "segment": e.segment,
                "atoms": e.n_atoms,
                "facts": e.n_facts,
                "positions": e.n_positions,
                "bytes": sum(
                    int(r["down"].numel() + r["up"].numel()) * 4
                    if r.get("kind") != "param"
                    else int(r["before"].numel()) * 4
                    for r in e.rows
                ),
                "router_tensors": sum(1 for r in e.rows if r.get("kind") == "param"),
                "overlap_with_earlier": e.n_overlap,
                "exact_revocable": e.exact_revocable,
            }
            for e in sorted(self.edits.values(), key=lambda x: x.segment)
        ]

    # ---------- whole-tensor entries (the router) ----------
    ROUTER_SUFFIXES = ("keys1", "keys2", "bank_bias", "query_projs.0.weight", "query_projs.0.bias",
                       "query_norms.0.weight", "query_norms.0.bias")

    @torch.no_grad()
    def snapshot_tensor(self, mem, name: str) -> Dict[str, object]:
        """Before-image of one whole tensor (router tensors are small: ~1.2 M params)."""
        self._check_owner(mem)
        t = dict(mem.named_parameters())[name]
        return {"kind": "param", "name": name, "before": t.detach().to("cpu", torch.float32).clone()}

    @torch.no_grad()
    def commit_tensor(self, segment: int, mem, snap: Dict[str, object]) -> int:
        """Record the tensor only if this segment's batches actually moved it."""
        self._check_owner(mem)
        edit = self.edits.get(segment)
        if edit is None:
            edit = SegmentEdit(segment=segment)
            self.edits[segment] = edit
        name = snap["name"]
        if any(r.get("kind") == "param" and r["name"] == name for r in edit.rows):
            return 0  # an earlier batch of this segment already saved the before-image
        t = dict(mem.named_parameters())[name].detach()
        before = snap["before"].to(t.device)
        if torch.equal(t, before):
            return 0
        edit.rows.append({"kind": "param", "name": name, "before": snap["before"]})
        return 1
