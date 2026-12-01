"""Measure paired PA-MSID optimizer updates on the same six-rank pretraining window stream.

Only benchmark measurements are persisted. No production training state is modified.
"""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from pa_msid.config import ModelConfig
from pa_msid.data import PairedCorpus, collate_pairs
from pa_msid.model import PAMSID, structural_counts
from pa_msid.train import RankIndices, learning_rate, masks, scaled_loss, task_weights

SCHEDULE = 30_000
GLOBAL_BATCH = 24
LAYERS = {"8": None, "4": (2, 4, 6, 8), "2": (4, 8)}


def fixed_model(variant, seed):
    """Share ALL common weights by name, including readouts after removed modules."""
    torch.manual_seed(seed)
    reference = PAMSID(ModelConfig())
    if variant == "old8":
        return reference
    cfg = ModelConfig(decomposition_layers=LAYERS[variant[-1]],
                      solver_kind="original" if variant.startswith("old") else "shared_huber")
    model = PAMSID(cfg)
    source = reference.state_dict()
    model.load_state_dict({name: source[name] for name in model.state_dict()}, strict=True)
    return model


def common_checksum(model):
    """Public witness for the readouts, tokenizer and all eight temporal subblocks."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name.startswith("blocks.") and not name.split(".")[2].startswith("time_"):
            continue
        digest.update(name.encode())
        digest.update(tensor.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def shape_record(batch, cfg):
    """Compute per-window rank workload metadata outside the timed region (microbatch=1)."""
    rows = int(batch["row_valid"][0].sum())
    valid = batch["observed"][0, :rows, batch["channel_valid"][0]].T
    width = valid.shape[0]
    padded = torch.nn.functional.pad(valid, (0, (-rows) % cfg.patch_width))
    v = padded.reshape(width, -1, cfg.patch_width).any(-1)
    lag = min(cfg.max_lag, v.shape[1] - 1)
    patterns = 0
    if lag:
        donor = v.any(0).unfold(0, lag, 1)[:-1].any(-1)
        support = v[:, lag:] & donor
        patterns = int(torch.unique(support[support.any(-1)], dim=0).shape[0]) if support.any() else 0
    return {"index": int(batch["index"][0]), "t": rows, "n": width,
            "fault": bool(batch["is_fault"][0]), "eligible": bool(batch["mechanism_ok"][0]),
            "nonempty_equation_patterns": patterns}


def update(net, opt, batches, step, device):
    cfg = net.module.config
    local_masks = [masks(b) for b in batches]
    count = torch.zeros(4, dtype=torch.int64)
    for b, m in zip(batches, local_masks):
        n, a = structural_counts(b["observed"], b["row_valid"], b["channel_valid"],
                                 b["is_fault"], b["mechanism_ok"], config=cfg)
        count += torch.stack((m[0].sum(), m[1].sum(), n, a))
    count = count.to(device)
    dist.all_reduce(count)
    if not count.any():
        raise ValueError("Benchmark update has no supervised or structural labels")
    weights = task_weights(count, dist.get_world_size()) * count.new_tensor([1., 1., .1, .1],
                                                                            dtype=torch.float32)
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = learning_rate(step, SCHEDULE, 3000)
    sums = torch.zeros_like(weights)
    stats = [0, 0]
    for i, (cpu, m) in enumerate(zip(batches, local_masks)):
        sample = {k: t.to(device, non_blocking=True) for k, t in cpu.items()
                  if k not in ("index", "ordinal")}
        keep = tuple(t.to(device, non_blocking=True) for t in m)
        sync = net.no_sync() if i + 1 < len(batches) else nullcontext()
        with sync:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(*(sample[k] for k in ("values", "observed", "time", "channel_valid", "row_valid")),
                          normal_values=sample["normal_values"], is_fault=sample["is_fault"],
                          mechanism_ok=sample["mechanism_ok"], collect_training=True)
            loss, terms = scaled_loss(out, sample, keep, weights)
            loss.backward()
        sums += terms
        stats[0] += out["solver_factorizations"]
        stats[1] += out["solver_fp64_refactors"]
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return sums, count, stats, norm


def run(args):
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 6:
        raise ValueError("This protocol requires six ranks")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    if os.environ.get("PA_REPLAY_DEVICES") == "cpu,cuda:local":
        os.environ["PA_REPLAY_DEVICES"] = f"cpu,cuda:{device.index}"
    data = PairedCorpus(args.dataset / "train", args.pair_cache)
    total = args.warmup_steps + args.steps
    accum = GLOBAL_BATCH // world
    stream = RankIndices(data.table, args.seed, SCHEDULE * GLOBAL_BATCH, args.start_step * GLOBAL_BATCH,
                         rank, world, accum, balance=args.balance_ranks)
    sampler = list(islice(stream, total * accum))
    loader = DataLoader(data, batch_size=1, sampler=sampler, collate_fn=collate_pairs, pin_memory=True,
                        num_workers=args.workers, multiprocessing_context="spawn" if args.workers else None,
                        persistent_workers=bool(args.workers), generator=torch.Generator().manual_seed(args.seed + rank))
    model = fixed_model(args.variant, args.seed)
    fingerprint = common_checksum(model) if rank == 0 else None
    model.to(device).train()
    opt = torch.optim.AdamW(model.decay_parameter_groups(.05), lr=.0003, betas=(.9, .95), eps=1e-8)
    net = DistributedDataParallel(model, device_ids=[device.index], find_unused_parameters=True,
                                  broadcast_buffers=False)
    iterator = iter(loader)
    times = []
    def emit(record):
        if rank == 0:
            line = json.dumps({"variant": args.variant, **record}, allow_nan=False)
            with args.output.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            print(line, flush=True)

    emit(dict(event="start", train_manifest=data.meta["manifest_sha256"], pair_contract=data.pair_contract,
              seed=args.seed, config=model.config.to_dict(), parameters=sum(p.numel() for p in model.parameters()),
              common_weights_sha256=fingerprint, optimizer="AdamW", global_batch=GLOBAL_BATCH, world=world,
              microbatch=1, accumulation=accum, warmup_steps=args.warmup_steps, measured_steps=args.steps,
              start_step=args.start_step, balance_ranks=args.balance_ranks, workers=args.workers,
              gpu=torch.cuda.get_device_name(device), precision="mixed BF16; FP32/FP64 solver",
              timer="max rank: obtain four prefetched CPU batches, masks, H2D, forward, backward, clipping, AdamW and CUDA sync; excludes inter-step reporting, validation and checkpoint writing"))
    for idx in range(total):
        dist.barrier(device_ids=[device.index])
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        batches = [next(iterator) for _ in range(accum)]
        loaded = perf_counter()
        sums, counts, counts_solve, grad_norm = update(net, opt, batches, args.start_step + idx + 1, device)
        torch.cuda.synchronize(device)
        end = perf_counter()

        elapsed = end - start
        wait = loaded - start
        compute = end - loaded
        max_time = torch.tensor([elapsed, wait, compute], dtype=torch.float64, device=device)
        dist.all_reduce(max_time, op=dist.ReduceOp.MAX)
        dist.all_reduce(sums)
        solves = torch.tensor(counts_solve, dtype=torch.int64, device=device)
        dist.all_reduce(solves)
        per_rank = dict(rank=rank, wall_s=elapsed, data_wait_s=wait, update_s=compute,
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                        windows=[shape_record(b, model.config) for b in batches])
        ranks = [None] * world
        dist.all_gather_object(ranks, per_rank)
        wall, wait_max, update_max = max_time.tolist()
        measured = idx >= args.warmup_steps
        if measured:
            times.append(wall)
        emit(dict(event="update", step=args.start_step + idx + 1, measured=measured,
                  wall_s=wall, data_wait_s=wait_max, update_s=update_max,
                  factors=int(solves[0]), fp64_retries=int(solves[1]),
                  loss_means=(sums/counts.clamp_min(1)).tolist(), loss_counts=counts.tolist(),
                  grad_norm=float(grad_norm), ranks=ranks))
    emit(dict(event="summary", n=len(times), mean_s=float(np.mean(times)),
              median_s=float(np.median(times)), min_s=min(times), max_s=max(times),
              steps_per_hour=3600 / np.mean(times)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=[s+n for s in ("old", "shared") for n in LAYERS], required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--pair-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file, one record per optimizer update")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--steps", type=int, default=6, help="Measured updates, in addition to warmup")
    parser.add_argument("--start-step", type=int, default=0, help="Window order and LR offset; initialization still uses seed")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--balance-ranks", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.steps <= 0 or min(args.workers, args.warmup_steps, args.start_step) < 0:
        parser.error("Steps must be positive; workers, warmup and offset must be nonnegative")
    if args.start_step + args.steps + args.warmup_steps > SCHEDULE:
        parser.error("Selected updates exceed the 30,000-step schedule")
    if args.output.exists():
        parser.error("Output already exists: choose a new benchmark JSONL path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(hours=1))
    try:
        run(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
