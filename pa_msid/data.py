"""Factual training reader with strictly aligned, verified healthy companions."""
from pathlib import Path

import torch

from shifted_attention.data import Corpus, collate
from .pairs import PairStore


class PairedCorpus(Corpus):
    def __init__(self, split, cache, *, audit_healthy=False):
        super().__init__(split)
        self.cache = Path(cache)
        self.audit_healthy = audit_healthy
        self.store = PairStore(self.split, self.cache)
        self.pair_contract = self.store.contract

    def __getstate__(self):
        return {"split": self.split, "cache": self.cache, "audit_healthy": self.audit_healthy}

    def __setstate__(self, state):
        self.__init__(state["split"], state["cache"], audit_healthy=state["audit_healthy"])

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        row = self.table[sample["index"]]
        uid = row["id"].decode("ascii")
        tag = Path(self.meta["shards"][int(row["shard"])]).name
        normal, fault, eligible = self.store.get(tag, uid, sample, audit_healthy=self.audit_healthy)
        sample["normal_values"] = torch.from_numpy(normal)
        sample["is_fault"] = fault
        sample["mechanism_ok"] = eligible
        return sample


def collate_pairs(samples):
    batch = collate(samples)
    normal = torch.zeros_like(batch["values"])
    for i, sample in enumerate(samples):
        t, c = sample["normal_values"].shape
        normal[i, :t, :c] = sample["normal_values"]
    batch["normal_values"] = normal
    for flag in ("is_fault", "mechanism_ok"):
        batch[flag] = torch.tensor([s[flag] for s in samples], dtype=torch.bool)
    return batch
