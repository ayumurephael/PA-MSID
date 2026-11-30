"""Publish verified, source-bound health companions for the SSTER training release.

Records are published atomically per UID, grouped on disk by the original shard.
Only the four public inputs and two pairing flags may leave the data layer.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile

import numpy as np

VERSION = "pa-msid-aligned-normal-v1"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _file_hash(path):
    with Path(path).open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _lock(path):
    """Process-death-safe lock for shared release receipts."""
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if not stream.tell():
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _publish(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _read(path):
    return json.loads(path.read_bytes())


def _stat(path):
    value = path.stat()
    return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns]


def _verified_file(path, expected, receipt):
    """Reuse a full hash only for the identical, unchanged source inode."""
    stamp = [expected, _stat(path)]
    if receipt.is_file() and _read(receipt) == stamp:
        return
    if _file_hash(path) != expected or _stat(path) != stamp[1]:
        raise IOError(f"published file changed or failed SHA-256: {path.name}")
    _publish(receipt, _encode(stamp))


def _release_shards(split, cache, expected):
    # The finalizer binds the two SHA values for every shard in increasing
    # numeric width/offset order. Do not trust an isolated local receipt.
    path = cache / "shards.json"
    with _lock(cache / "headers.lock"):
        if path.is_file():
            headers = _read(path)
        else:
            headers = {}
            for receipt in sorted((split / "receipts").glob("n*.json")):
                # Canonical generator JSON emits its four header fields before
                # the large rows array. Alternate serialization is still valid.
                with receipt.open("rb") as stream:
                    head = stream.read(1024)
                before, sep, _ = head.partition(b',"rows":')
                rec = json.loads(before + b"}") if sep else _read(receipt)
                tag = receipt.stem + ".tar"
                if rec["public"] != "shards/" + tag or rec["private"] != "private/" + tag:
                    raise ValueError(f"shard receipt identity mismatch: {tag}")
                headers[tag] = [rec["public_sha256"], rec["private_sha256"]]
        digest = hashlib.sha256()
        for tag, (pub, priv) in sorted(headers.items()):
            digest.update(_encode(["shards/" + tag, pub]))
            digest.update(_encode(["private/" + tag, priv]))
        if digest.hexdigest() != expected:
            raise IOError("release archive-list SHA mismatch")
        if not path.is_file():
            _publish(path, _encode(headers))
    return headers


def _array_hash(array):
    arr = np.ascontiguousarray(array)
    h = hashlib.sha256(_encode([str(arr.dtype), list(arr.shape)]))
    h.update(memoryview(arr).cast("B"))
    return h.hexdigest()


def _generator_hash():
    import sster_data
    folder = Path(sster_data.__file__).resolve().parent
    return _sha(_encode({p.name: _file_hash(p) for p in sorted(folder.glob("*.py"))}))


def _devices():
    devices = os.environ.get("PA_REPLAY_DEVICES", os.environ.get("SSTER_GP_DEVICE", "cpu")).split(",")
    return [d.strip() for d in devices if d.strip()]


@contextmanager
def _backend(device):
    # Each loader worker runs __getitem__ sequentially. Do not call this
    # process-global generator configuration from parallel threads.
    old = os.environ.get("SSTER_GP_DEVICE")
    os.environ["SSTER_GP_DEVICE"] = device
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("SSTER_GP_DEVICE", None)
        else:
            os.environ["SSTER_GP_DEVICE"] = old


class PairStore:
    def __init__(self, split, cache):
        from shifted_attention.data import _release_info
        self.split = Path(split).resolve()
        self.marker, self.audit = _release_info(self.split)
        if self.audit["split"] != "train":
            raise ValueError("health companions may only be used for training")
        self.devices = _devices()
        if not self.devices:
            raise ValueError("at least one generator backend is required")
        self.contract = dict(version=VERSION, manifest=self.marker["manifest_sha256"],
                             audit=self.marker["audit_sha256"], generator=_generator_hash(),
                             backends=[d.split(":")[0] for d in self.devices])
        self.cache = Path(cache).resolve() / _sha(_encode(self.contract))
        self.cache.mkdir(parents=True, exist_ok=True)
        with _lock(self.cache / "manifest.lock"):
            _verified_file(self.split / "manifest.jsonl", self.contract["manifest"], self.cache / "manifest.ok")
        self.headers = _release_shards(self.split, self.cache, self.audit["archive_list_sha256"])
        self._headers_by_tag = lru_cache(8)(self._open_shard)
        self._plan_for = lru_cache(7)(self._load_plan)
        self._verified_world = lru_cache(64)(self._check_world)

    def _open_shard(self, tag):
        hashes = self.headers[tag]
        cache = self.cache / tag[:-4]
        cache.mkdir(exist_ok=True)
        with _lock(cache / "shard.lock"):
            for folder, expected in zip(("shards", "private"), hashes):
                _verified_file(self.split / folder / tag, expected, cache / (folder + ".ok"))
        private = self.split / "private" / tag
        with tarfile.open(private, "r:") as archive:
            offsets = {m.name: (m.offset_data, m.size) for m in archive if m.name.endswith(".replay.json")}
        rows = _read(self.split / "receipts" / (tag[:-4] + ".json"))["rows"]
        begin = int(tag[:-4].split("-")[1])
        locations = {row["id"]: (begin+i, row) for i, row in enumerate(rows)}
        return offsets, locations

    def _load_plan(self, width):
        from sster_data import round1
        build = self.split / "build"
        plan = build / f"plan-{width}.npy"
        if self.marker.get("training_edition") == round1.EDITION:
            # Use the publisher's selection receipt, whose digest is signed
            # by audit.json. This avoids re-generating 15,000 worlds per rank
            # just to locate a single published episode in the frozen plan.
            sel = build / f"round1-{width}.json"
            selection = _read(sel)
            expected = self.audit["selection_sha256"][str(width)]
            if _file_hash(sel) != expected or selection["training_edition"] != round1.EDITION:
                raise IOError("selected plan does not belong to train release")
            for key, p in (("plan_sha256", plan), ("parent_sha256", build / "parent" / plan.name),
                           ("source_rows_sha256", build / f"source-rows-{width}.npy")):
                _verified_file(p, selection[key], self.cache / f"{width}-{key}.ok")
            ledger = self.audit.get("ancestor_replacement_sha256", {}).get(str(width))
            if ledger:
                _verified_file(plan.with_suffix(".ancestors.json"), ledger, self.cache / f"{width}-ledger.ok")
            return (np.load(plan, mmap_mode="r", allow_pickle=False),
                    np.load(build / "parent" / plan.name, mmap_mode="r", allow_pickle=False),
                    np.load(build / f"source-rows-{width}.npy", mmap_mode="r", allow_pickle=False))
        if not self.marker["smoke"]:
            raise ValueError("PA-MSID expects the frozen round-one train release")
        return np.load(plan, mmap_mode="r", allow_pickle=False), None, None

    @staticmethod
    def _check_world(split, width, family, ancestor):
        from sster_data.ancestry import validate_world
        validate_world(split, width, family, ancestor)
        return True

    def _aligned_view(self, inputs, targets, meta, order, traces):
        ticks = inputs["time"].astype(np.int64)
        mask = inputs["observed"]
        center = np.asarray(meta["prefix_center"], dtype=np.float64)
        scale = np.asarray(meta["prefix_scale"], dtype=np.float64)
        if (not np.array_equal(inputs["time"], ticks) or np.any(np.diff(ticks) <= 0)
                or not len(ticks) or ticks[0] < 0 or ticks[-1] >= len(traces["normal"])
                or center.shape != (len(order),) or scale.shape != center.shape
                or not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
            raise ValueError("invalid paired clock or prefix calibration")
        def export(trace):
            values = np.clip((trace[ticks]-center)/scale, -30., 30.).astype(np.float32)
            return np.where(mask, values[:,order], np.float32(0))
        factual = export(traces["reading"])
        if not np.array_equal(factual, inputs["values"]):
            raise ArithmeticError("factual observation normalization differs")
        clean = export(traces["normal"])
        if not np.isfinite(clean).all():
            raise ValueError("nonfinite health companion")
        direct = traces["direct"][ticks][:,order]
        witness = mask & (abs(factual.astype(np.float64)-clean) > 1e-5)
        root = targets["R"]
        visible = (witness & direct).any(axis=0)
        rk = ~root | visible if not root.any() or visible.any() else np.zeros_like(root)
        yk = ~targets["Y"] | (witness & (direct | (traces["delta"][ticks][:,order] >= .25*meta["scale"]))).any(axis=1)
        if not np.array_equal(rk, targets["R_known"]) or not np.array_equal(yk, targets["Y_known"]):
            raise ArithmeticError("companion and factual visibility labels do not agree")
        return clean

    def _regenerate(self, ep, meta, order, inputs, targets):
        from sster_data.episodes import realize
        errors = []
        for device in self.devices:
            with _backend(device):
                inp, tgt, _, traces = realize(ep, meta["scale"], meta["retry"], audit=True)
            try:
                for expected, generated in ((inputs, inp), (targets, tgt)):
                    for key, arr in generated.items():
                        actual = arr if key in ("time", "Y", "Y_known") else np.take(arr, order, axis=-1)
                        if not np.array_equal(actual, expected[key]):
                            raise ArithmeticError(f"replayed {key} differs")
                return self._aligned_view(inputs, targets, meta, order, traces), device
            except ArithmeticError as err:
                errors.append(f"{device}: {err}")
        raise ArithmeticError(f"no exact factual replay for UID {ep.id}: {'; '.join(errors)}")

    def get(self, tag, uid, sample, *, audit_healthy=False):
        from sster_data.episodes import require_frozen_seasons
        from sster_data.planning import Episode, encode
        from shifted_attention.data import INPUTS, TARGETS
        from sster_data.replay import verify_ancestor
        offsets, locations = self._headers_by_tag(tag)
        ticket, rec = locations[uid]
        inp = {k: np.asarray(sample[k]) for k in INPUTS}
        tgt = {k: np.asarray(sample[k]) for k in TARGETS}
        is_fault = rec["K"] != 0
        if not is_fault and not audit_healthy:
            if tgt["R"].any() or tgt["Y"].any():
                raise ValueError("healthy source ticket disagrees with its published labels")
            return inp["values"], False, False
        begin, size = offsets[uid + ".replay.json"]
        with (self.split / "private" / tag).open("rb") as data:
            data.seek(begin)
            raw = data.read(size)
        meta = json.loads(raw)
        require_frozen_seasons(meta, meta["retry"])
        ep = Episode(meta["split"], meta["N"], meta["family"], meta["ancestor"], meta["episode"],
                     meta["K"], meta["mode"], tuple(meta["focal"]) if meta["focal"] else None, meta["smoke"])
        if ep.id != uid or ep.split != "train" or ep.smoke != self.marker["smoke"] or ep.k != rec["K"]:
            raise ValueError(f"private replay ticket mismatch: {uid}")
        plan, parent, selected = self._plan_for(ep.n)
        if Episode(ep.split, ep.n, *encode(*plan[ticket]), smoke=ep.smoke) != ep:
            raise ValueError(f"replay differs from frozen plan: {uid}")
        if parent is None:
            verify_ancestor(self.split, ep)
        elif not np.array_equal(plan[ticket], parent[selected[ticket]]):
            raise ValueError(f"episode not selected from published parent: {uid}")
        self._verified_world(ep.split, ep.n, ep.family, ep.ancestor)
        order = np.argsort(meta["physical_to_exported"])
        if not np.array_equal(np.asarray(meta["physical_to_exported"])[order], np.arange(ep.n)):
            raise ValueError("invalid channel permutation")
        binding = dict(uid=uid, release=self.contract, archives=self.headers[tag], ticket_sha256=_sha(raw),
                       inputs={k: _array_hash(v) for k, v in inp.items()},
                       targets={k: _array_hash(v) for k, v in tgt.items()})
        identity = _sha(_encode(binding))
        path = self.cache / tag[:-4] / (uid + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as cached:
                normal = cached["normal_values"]
                if (cached["binding"].item() != identity or _array_hash(normal) != cached["normal_sha256"].item()
                        or normal.dtype != np.float32 or normal.shape != inp["values"].shape):
                    raise IOError(f"damaged/stale health companion {uid}")
        else:
            normal, device = self._regenerate(ep, meta, order, inp, tgt)
            if not is_fault and not np.array_equal(normal, inp["values"]):
                raise ArithmeticError("healthy replay and factual signal differ")
            out = io.BytesIO()
            np.savez(out, normal_values=normal, binding=identity, normal_sha256=_array_hash(normal), backend=device)
            _publish(path, out.getvalue())
        # This released generator has additive process/observation interventions
        # on a fixed SCM. Restrict eligibility explicitly to its supported modes.
        return normal, is_fault, is_fault and ep.mode in ("process", "observation", "mixed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--indices", nargs="+", type=int)
    parser.add_argument("--indices-file", help="Numpy .npy vector of factual dataset indices in desired order")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--audit-healthy", action="store_true")
    args = parser.parse_args()
    from .data import PairedCorpus
    from torch.utils.data import DataLoader
    corpus = PairedCorpus(args.split, args.cache, audit_healthy=args.audit_healthy)
    if args.indices_file and args.indices is not None:
        parser.error("choose --indices or --indices-file")
    indices = np.load(args.indices_file, mmap_mode="r", allow_pickle=False) if args.indices_file else args.indices
    if indices is None:
        indices = range(len(corpus))
    options = {"multiprocessing_context": "spawn"} if args.workers else {}
    loader = DataLoader(corpus, batch_size=None, sampler=indices, num_workers=args.workers,
                        collate_fn=_receipt, **options)
    count = 0
    for count, row in enumerate(loader, start=1):
        if count <= 8 or count % 256 == 0:
            print(json.dumps(dict(count=count, **row)), flush=True)
    print(json.dumps({"verified": count, "pair_contract": corpus.pair_contract}), flush=True)


def _receipt(sample):
    return dict(index=sample["index"], is_fault=sample["is_fault"],
                eligible=sample["mechanism_ok"], normal_sha256=_array_hash(sample["normal_values"]))


if __name__ == "__main__":
    main()
