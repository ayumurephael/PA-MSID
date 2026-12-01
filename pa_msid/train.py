"""Pretrain PA-MSID on supervised factual windows and verified healthy replays."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .config import ModelConfig
from shifted_attention.data import Corpus, atomic_json, build_index, collate, consumption_order, production_edition, selection_subset, validation_halves, MODES
from .model import PAMSID, structural_counts
from .data import PairedCorpus, collate_pairs
from .resources import ResourceMeter,parameter_ledger


def masks(batch):
    seen = batch["observed"] & batch["channel_valid"][:,None,:] & batch["row_valid"][:,:,None]
    return (batch["channel_valid"] & batch["R_known"] & batch["E"] & seen.any(1),
            batch["row_valid"] & batch["Y_known"] & seen.any(2))


MASK_VERSION = "pa-joint-valid-v1"
NORMALIZATION_VERSION = "sster-prefix64-median-iqr-clip30-v1"
LOSS_VERSION = "pa-msid-rca-tsad-normal-invariance-v1"


def scaled_loss(output, batch, valid, weights):
    sums = []
    for key, label, keep in (("root_logits", "R", valid[0]), ("anomaly_logits", "Y", valid[1])):
        # Exclude unknown targets before any arithmetic, including nonfinite sentinels.
        logits = output[key][keep].float()
        targets = batch[label][keep].float()
        sums.append(torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="sum"))
    sums.extend(output[key].float().reshape(()) for key in ("normal_sum", "invariance_sum"))
    numerators = torch.stack(sums)
    if numerators.shape != weights.shape:
        raise ValueError("model losses and training task weights disagree")
    return (numerators * weights).sum(), numerators.detach()


def task_weights(counts, world):
    """DDP averages per-rank gradients; every task has its own whole-update denominator."""
    return (world / counts.float().clamp_min(1)) * (counts > 0)


def learning_rate(step,total,warmup,peak=3e-4,end=3e-5):
    if step<=warmup:
        return peak*step/warmup
    return end+(peak-end)*.5*(1+math.cos(math.pi*(step-warmup)/(total-warmup)))


def rank_info():
    return (dist.get_rank(),dist.get_world_size()) if dist.is_initialized() else (0,1)


def barrier():
    if dist.is_initialized():
        dist.barrier()


def reduce_sum(x):
    if dist.is_initialized():
        dist.all_reduce(x)
    return x


def atomic_save(payload,path):
    temp = path.with_name(path.name + f".{os.getpid()}.part")
    torch.save(payload,temp)
    os.replace(temp,path)


def publish_checkpoint(snapshot, path):
    """Atomically publish an alias on filesystems with or without hard links."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    tmp.unlink(missing_ok=True)
    try:
        try:
            os.link(snapshot, tmp)
        except OSError:
            shutil.copyfile(snapshot, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def versions():
    import platform
    files=sorted(Path(__file__).parent.glob("*.py"))
    digest=hashlib.sha256()
    for f in files:
        digest.update(f.name.encode())
        digest.update(f.read_bytes())
    return dict(python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),
                cuda=torch.version.cuda,source_sha256=digest.hexdigest())


def save_checkpoint(path,model,opt,state,config,device):
    rank,world=rank_info()
    rng = dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
               cuda=torch.cuda.get_rng_state(device) if device.type=="cuda" else None)
    all_rng=[None]*world
    if world>1:
        dist.all_gather_object(all_rng,rng)
    else:
        all_rng[0]=rng
    if rank==0:
        atomic_save(dict(model_config=asdict(config),model=model.state_dict(),optimizer=opt.state_dict(),
                         rng=all_rng,versions=versions(),**state),path)
    barrier()


RANK_BALANCE_VERSION = "within-update-lpt-v1"


def rank_offsets(records, block, world, effective):
    """Canonical offsets in physical [rank, local draw] order, as in the six-GPU pilot."""
    if len(block) != world * effective:
        raise ValueError("rank balancing requires a complete global batch")
    n = records["n"][block].astype(np.float64)
    t = np.clip((records["il"][block].astype(np.float64) - 760) / (3*n + .65), 128., 2048.)
    cost = (n+3) * t * (1 + n/192 + t/3072)
    bins = [[] for _ in range(world)]
    load = np.zeros(world, dtype=np.float64)
    for offset in np.argsort(-cost, kind="stable"):
        rank = int(load.argmin())
        bins[rank].append(int(offset))
        load[rank] += cost[offset]
        if len(bins[rank]) == effective:
            load[rank] = np.inf
    return np.asarray(bins, dtype=np.int64)


class RankIndices:
    def __init__(self, records, seed, budget, cursor, rank, world, effective, *, balance=False):
        self.records,self.seed,self.budget = records,seed,budget
        self.cursor,self.rank,self.world,self.effective = cursor,rank,world,effective
        self.balance = balance

    def __iter__(self):
        pos=self.cursor
        size=len(self.records)
        epoch=-1
        batch_size = self.effective * self.world
        while True:
            # A single update may include the tail of one corpus pass and the head of the next.
            block = np.empty(batch_size, dtype=np.int64)
            filled = 0
            while filled < batch_size:
                generation, idx = divmod(pos+filled, size)
                if generation!=epoch:
                    order=consumption_order(self.records,self.seed,min(size,self.budget),generation)
                    epoch=generation
                take = min(size-idx, batch_size-filled)
                block[filled:filled+take] = order[idx:idx+take]
                filled += take
            if self.balance:
                offsets = rank_offsets(self.records,block,self.world,self.effective)[self.rank]
                for offset in offsets:
                    yield pos+int(offset), int(block[offset])
            else:
                begin = self.rank*self.effective
                yield from map(int,block[begin:begin+self.effective])
            pos += batch_size


def canonical_visits(physical, first_ordinal):
    """Restore canonical IDs and retain the observed physical slot of every window."""
    ordinal, indices = physical[...,0], physical[...,1]
    turns, slots = ordinal.shape
    inverse = np.argsort(ordinal, axis=1)
    expected = np.arange(first_ordinal,first_ordinal+turns*slots).reshape(turns,slots)
    if not np.array_equal(np.take_along_axis(ordinal,inverse,axis=1),expected):
        raise ValueError("observed sample ordinals are missing, repeated, or assigned to the wrong update")
    canonical = np.take_along_axis(indices,inverse,axis=1).reshape(-1)
    return canonical.astype(np.uint32), inverse.reshape(-1).astype(np.uint32)


def gather_consumed(local_visits, effective, first_ordinal):
    """Gather the actual (ordinal, reader index) pairs from each rank after data loading."""
    rank, world = rank_info()
    local = np.asarray(local_visits,dtype=np.int64).reshape(-1,effective,2)
    parts = [local]
    if world > 1:
        parts = [None]*world
        dist.all_gather_object(parts,local)
    if rank == 0:
        physical = np.stack(parts,axis=1).reshape(-1,effective*world,2)
        return canonical_visits(physical, first_ordinal)
    return None, None


def id_sequence_digest(table, indices):
    digest=hashlib.sha256()
    for start in range(0,len(indices),16384):
        ids=table["id"][indices[start:start+16384]].tolist()
        digest.update(b"\n".join(ids)+b"\n")
    return digest.hexdigest()


def prior_indices(table, seed, budget, cursor):
    """Reconstruct the prefix only for older checkpoints without an observed ledger."""
    result=np.empty(cursor,dtype=np.uint32)
    offset=0
    for epoch,start in enumerate(range(0,cursor,len(table))):
        take=min(len(table),cursor-start)
        result[offset:offset+take]=consumption_order(table,seed,min(budget,len(table)),epoch)[:take]
        offset+=take
    return result


def check_checkpoint_contract(saved, contract):
    # Releases prior to the sparse-layer experiments always used the all-layer original solver.
    saved_contract = dict(saved["contract"])
    old_config = dict(saved_contract["model_config"])
    old_config.setdefault("solver_kind", "original")
    old_config.setdefault("decomposition_layers", None)
    saved_contract["model_config"] = old_config
    if saved_contract!=contract:
        raise ValueError("checkpoint resume contract differs from saved data, schedule, world or architecture")


def run(args):
    from shifted_attention.validation import validate
    torch.set_float32_matmul_precision("highest")

    world=int(os.environ.get("WORLD_SIZE","1"))
    local=int(os.environ.get("LOCAL_RANK","0"))
    device=torch.device(args.device if args.device!="cuda" else f"cuda:{local}")
    if device.type=="cuda":
        torch.cuda.set_device(device)
        # DataLoader spawn workers inherit the backend for their own parent rank.
        if os.environ.get("PA_REPLAY_DEVICES") == "cpu,cuda:local":
            os.environ["PA_REPLAY_DEVICES"] = f"cpu,cuda:{local}"
    if world>1:
        dist.init_process_group("nccl" if device.type=="cuda" else "gloo",timeout=timedelta(hours=18))
    rank,world=rank_info()
    config = training_config(args)
    plan = training_plan(args, world, config)
    effective = args.global_batch // world
    edition = None if args.fixture else production_edition(args.dataset)
    meter=ResourceMeter(device,perf_counter())
    if rank==0:
        print(json.dumps({"plan": plan}), flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    if rank==0:
        for split in ("train","validation","test"):
            build_index(args.dataset/split)
    barrier()
    train=PairedCorpus(args.dataset/"train", args.pair_cache)
    val=Corpus(args.dataset/"validation")
    test=Corpus(args.dataset/"test")
    select,cal=validation_halves(val.table,tiny=args.fixture)
    subset = None
    if args.selection_windows is not None:
        select, subset = selection_subset(val.table,select,args.selection_windows)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model=PAMSID(config).to(device)
    opt=torch.optim.AdamW(model.decay_parameter_groups(.05),lr=3e-4,betas=(.9,.95),eps=1e-8)
    net=DistributedDataParallel(model,device_ids=[local] if device.type=="cuda" else None,
                                broadcast_buffers=False, find_unused_parameters=True) if world>1 else model
    contract=dict(dataset=[d.meta["manifest_sha256"] for d in (train,val,test)],seed=args.seed,
                  steps=args.steps,global_batch=args.global_batch,warmup=args.warmup,interval=args.interval,
                  world=world,microbatch=args.microbatch,model_config=asdict(config),
                  normalization_version=NORMALIZATION_VERSION,mask_version=MASK_VERSION,loss_version=LOSS_VERSION,
                  pair_protocol=train.pair_contract, loss_weights=[1.0,1.0,0.1,0.1])
    if edition:
        contract["training_edition"]=edition
    if args.balance_ranks:
        contract["rank_assignment"]=RANK_BALANCE_VERSION
    if subset is not None:
        contract["selection_subset"]={k:subset[k] for k in ("version","source_windows","selected_windows","id_sha256")}
    latest=args.output/"latest.pt"
    best=args.output/"best.pt"
    if args.resume and not latest.is_file():
        raise FileNotFoundError(f"--resume requires a complete checkpoint: {latest}")
    cursor=step=empty=0
    best_score=None
    consumed=np.empty(0,dtype=np.uint32)
    physical_slots=np.empty(0,dtype=np.uint32)
    reconstructed_prefix=0
    counts=np.zeros((129,7,4,3),dtype=np.int64)
    if latest.exists():
        if not args.resume:
            raise FileExistsError(f"{latest} exists; pass --resume")
        saved=torch.load(latest,map_location="cpu",weights_only=False)
        check_checkpoint_contract(saved,contract)
        if ModelConfig(**saved["model_config"]) != config:
            raise ValueError("checkpoint model metadata differs from training configuration")
        model.load_state_dict(saved["model"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        step,cursor,empty,best_score=(saved[k] for k in ("step","cursor","empty","best_score"))
        counts[:]=saved["exposure"]
        if "resources" in saved:
            meter.state.update(saved["resources"])
        else:
            meter.state["unmeasured_prefix_windows"]=cursor
        if rank==0:
            if args.balance_ranks:
                physical_slots=saved["physical_slots"]
                if len(physical_slots)!=cursor:
                    raise ValueError("saved rank assignment ledger does not match sampler cursor")
            if "consumed_indices" in saved:
                consumed=saved["consumed_indices"]
                reconstructed_prefix=saved.get("reconstructed_prefix",0)
            else:
                consumed=prior_indices(train.table,args.seed,args.steps*args.global_batch,cursor)
                reconstructed_prefix=cursor
            if len(consumed)!=cursor:
                raise ValueError("saved consumption ledger does not match sampler cursor")
        r=saved["rng"][rank]
        random.setstate(r["python"])
        np.random.set_state(r["numpy"])
        torch.set_rng_state(r["torch"])
        if r["cuda"] is not None:
            torch.cuda.set_rng_state(r["cuda"],device)
        del saved
    if rank==0:
        if subset is not None:
            atomic_json(args.output/"selection-subset.json",subset)
        atomic_json(args.output/"parameter-ledger.json",parameter_ledger(model))
        atomic_json(args.output/"run.json",dict(contract=contract,plan=plan,versions=versions(),model_parameters=sum(
            p.numel() for p in model.parameters()),selection_windows=len(select),calibration_windows=len(cal)))
    sampler=RankIndices(train.table,args.seed,args.steps*args.global_batch,cursor,rank,world,effective,
                        balance=args.balance_ranks)
    loader=DataLoader(train,batch_size=args.microbatch,sampler=sampler,collate_fn=collate_pairs,
                      pin_memory=device.type=="cuda",num_workers=args.workers,
                      multiprocessing_context="spawn" if args.workers else None,
                      persistent_workers=args.workers>0,generator=torch.Generator().manual_seed(args.seed+rank))
    iterator=iter(loader)
    local_exposure=np.zeros_like(counts)
    local_consumed=[]
    session_start_step = step
    meter.train()
    while step<args.steps:
        step_started = perf_counter()
        microbatches=[next(iterator) for _ in range(effective//args.microbatch)]
        for micro_idx,batch in enumerate(microbatches):
            if not args.balance_ranks:
                first = cursor+rank*effective+micro_idx*args.microbatch
                batch["ordinal"]=torch.arange(first,first+len(batch["index"]))
        meter.count(microbatches)
        valid_cpu=[masks(batch) for batch in microbatches]
        numbers=sum(torch.stack([mask.sum() for mask in m]) for m in valid_cpu).to(device)
        pair_counts = [structural_counts(b["observed"], b["row_valid"], b["channel_valid"],
                                         b["is_fault"], b["mechanism_ok"], config=config) for b in microbatches]
        pair_counts = torch.stack([torch.stack(count) for count in pair_counts]).sum(0).to(device)
        numbers = torch.cat((numbers, pair_counts))
        reduce_sum(numbers)
        cursor+=args.global_batch
        for batch in microbatches:
            local_consumed.extend(zip(batch["ordinal"].tolist(),batch["index"].tolist()))
            for i,idx in enumerate(batch["index"].tolist()):
                row=train.table[idx]
                known=(batch["R"][i]&batch["R_known"][i]&batch["E"][i]&batch["channel_valid"][i]).sum().item()
                local_exposure[int(row["n"]),int(row["k"]),int(row["mode"])]+= (1,int(row["k"]),known)
        if not numbers.any():
            empty+=1
            if cursor>=len(train) and step==0:
                raise ValueError("an entire corpus pass contains no supervised coordinates")
            continue
        weights = task_weights(numbers,world) * torch.tensor(contract["loss_weights"],device=device)
        rate=learning_rate(step+1,args.steps,args.warmup)
        for group in opt.param_groups:
            group["lr"]=rate
        opt.zero_grad(set_to_none=True)
        logsum=torch.zeros_like(weights)
        factors = refactors = 0
        for i,(cpu,m_cpu) in enumerate(zip(microbatches,valid_cpu)):
            batch={k:v.to(device,non_blocking=True) for k,v in cpu.items() if k not in ("index","ordinal")}
            valid=tuple(m.to(device,non_blocking=True) for m in m_cpu)
            sync=net.no_sync() if world>1 and i+1<len(microbatches) else nullcontext()
            with sync:
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                    result=net(*(batch[k] for k in ("values","observed","time","channel_valid","row_valid")),
                               normal_values=batch["normal_values"], is_fault=batch["is_fault"],
                               mechanism_ok=batch["mechanism_ok"], collect_training=True)
                loss,subtotal=scaled_loss(result,batch,valid,weights)
                loss.backward()
            factors += result["solver_factorizations"]
            refactors += result["solver_fp64_refactors"]
            logsum+=subtotal
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        step+=1
        if step-session_start_step<=5 or step%50==0:
            sums_logged=reduce_sum(logsum)
            solve_counts = reduce_sum(torch.tensor([factors, refactors],device=device)).tolist()
            loss_logged=sums_logged/numbers.clamp_min(1)
            if rank==0:
                if device.type=="cuda":
                    torch.cuda.synchronize(device)
                now = perf_counter()
                print(json.dumps(dict(step=step,cursor=cursor,lr=rate,bce=loss_logged[:2].tolist(),
                                      recorded_at_utc=datetime.now(timezone.utc).isoformat(),
                                      step_seconds=now-step_started,
                                      cumulative_training_seconds=meter.state["training_seconds"]+now-meter.train_start,
                                      normal_mse=float(loss_logged[2]),invariance_mse=float(loss_logged[3]),
                                      solver_factorizations=solve_counts[0],solver_fp64_refactors=solve_counts[1],
                                      task_order=["RCA","TSAD","healthy_innovation","paired_coefficients"],
                                      sums=sums_logged.tolist(),counts=numbers.tolist(),grad_norm=float(norm))),flush=True)
        select_due = step%args.interval==0 or step==args.steps
        if select_due or (args.recovery_interval and step%args.recovery_interval==0):
            meter.pause_train()
            summary, wins = None, False
            if select_due:
                summary=validate(model,val,select,args.output/f"selection-{step:06d}.json",device,
                                 args.eval_batch,args.workers,purpose="selection")
                score=summary["selection_score"]
                if score is None and not args.fixture:
                    raise ValueError("undefined checkpoint-selection statistic")
                wins=best_score is None or (score is not None and score>best_score)
                if wins:
                    best_score=score if score is not None else 0.0
            counts+=reduce_sum(torch.as_tensor(local_exposure,device=device)).cpu().numpy()
            local_exposure.fill(0)
            recent,slots=gather_consumed(local_consumed,effective,cursor-len(local_consumed)*world)
            if rank==0:
                consumed=np.concatenate((consumed,recent))
                if args.balance_ranks:
                    physical_slots=np.concatenate((physical_slots,slots))
                if len(consumed)!=cursor:
                    raise ValueError("observed consumption count differs from global sampler cursor")
            local_consumed.clear()
            measured=meter.record_job()
            if rank==0:
                atomic_json(args.output/"performance.json",measured)
            state=dict(step=step,cursor=cursor,empty=empty,best_score=best_score,selection=summary,
                       checkpoint_kind="selection" if select_due else "recovery",
                       exposure=counts,contract=contract,consumed_indices=consumed,
                       reconstructed_prefix=reconstructed_prefix,resources=dict(meter.state))
            if args.balance_ranks and rank==0:
                state["physical_slots"]=physical_slots
            snapshot=args.output/f"step-{step:06d}.pt"
            save_checkpoint(snapshot,model,opt,state,config,device)
            if rank==0:
                for path in ([best,latest] if wins else [latest]):
                    publish_checkpoint(snapshot,path)
            barrier()
            model.train()
            meter.train()
    if args.defer_final_evaluation:
        if rank == 0 and not (args.output/"complete.json").exists():
            atomic_json(args.output/"training-complete.json",dict(step=step,consumed=cursor,
                        best_score=best_score,best_checkpoint="best.pt",final_evaluation="deferred"))
        barrier()
        if dist.is_initialized():
            dist.destroy_process_group()
        return
    selected=torch.load(best,map_location="cpu",weights_only=False)
    check_checkpoint_contract(selected,contract)
    model.load_state_dict(selected["model"])
    best_step=selected["step"]
    del selected
    calibration=validate(model,val,cal,args.output/"calibration.json",device,args.eval_batch,args.workers,
                         purpose="calibration")
    if not args.fixture and calibration["threshold"] is None:
        raise ValueError("calibration has no eligible known-negative windows")
    result=validate(model,test,np.arange(len(test)),args.output/"synthetic-test.json",device,args.eval_batch,
                    args.workers,purpose="test")
    measured=meter.record_job()
    if rank==0:
        atomic_json(args.output/"performance.json",measured)
        exposure=[dict(N=n,K=k,mode=MODES[m],windows=int(row[0]),direct=int(row[1]),known_positive=int(row[2]))
                  for (n,k,m) in zip(*np.nonzero(counts[:,:,:,0])) for row in [counts[n,k,m]]]
        atomic_json(args.output/"consumption.json",[{k:int(v) if isinstance(v,np.integer) else v
                                                    for k,v in r.items()} for r in exposure])
        atomic_json(args.output/"complete.json",dict(step=step,consumed=cursor,best_step=best_step,
                    consumed_id_sha256=id_sequence_digest(train.table,consumed),
                    consumed_id_encoding="one ASCII window ID plus LF per consumed position",
                    reconstructed_prefix=reconstructed_prefix,
                    threshold=calibration["threshold"],root_map=result["root_map"],point_ap=result["point_ap"]))
        if (args.output/"training-complete.json").exists():
            atomic_json(args.output/"training-complete.json",dict(step=step,consumed=cursor,
                        best_score=best_score,best_checkpoint="best.pt",final_evaluation="complete"))
    barrier()
    if dist.is_initialized():
        dist.destroy_process_group()


def training_config(args):
    if args.fixture:
        cfg = ModelConfig(stream_width=16, blocks=2, temporal_heads=2, decomposition_heads=2,
                           readout_heads=2, patch_width=4)
    else:
        cfg = ModelConfig()
    overrides = {key: getattr(args,key) for key in (
        "head_batch_size","group_batch_size","patch_chunk_size","solver_kind","decomposition_layers"
    ) if getattr(args,key,None) is not None}
    return replace(cfg, **overrides)


def training_plan(args, world, config):
    if min(world, args.steps, args.microbatch, args.interval, args.eval_batch) < 1:
        raise ValueError("positive world, training/evaluation batch, step and selection intervals required")
    if args.global_batch <= 0 or args.global_batch % (world * args.microbatch):
        raise ValueError("global batch must be divisible by world size times physical microbatch")
    if not 1 <= args.warmup <= args.steps or args.workers < 0 or args.recovery_interval < 0:
        raise ValueError("invalid warmup, workers or recovery interval")
    return dict(architecture_id=config.architecture_id, world_size=world, steps=args.steps,
                warmup_steps=args.warmup, global_batch=args.global_batch, microbatch=args.microbatch,
                accumulation=args.global_batch//(world*args.microbatch), scheduled_windows=args.steps*args.global_batch,
                checkpoint_interval=args.interval, recovery_interval=args.recovery_interval,
                selection_windows=args.selection_windows, model_config=asdict(config))


@contextmanager
def output_lock(directory):
    """Protect direct CLI launches as well as the shell launcher's process group."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".trainer.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                if not handle.tell():
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another trainer owns {directory}") from error
        yield


def parse_decomposition_layers(value):
    if value == "all":
        return None
    try:
        return tuple(int(part) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use all or comma-separated one-based indices such as 4,8") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path)
    parser.add_argument("--pair-cache",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--steps",type=int,default=30000)
    parser.add_argument("--warmup",type=int,default=3000)
    parser.add_argument("--interval",type=int,default=8000)
    parser.add_argument("--recovery-interval",type=int,default=1000)
    parser.add_argument("--global-batch",type=int,default=24)
    parser.add_argument("--microbatch",type=int,default=1)
    parser.add_argument("--eval-batch",type=int,default=2)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--head-batch-size",type=int,help="Exact solver tiling for shared GPUs")
    parser.add_argument("--group-batch-size",type=int,help="Number of equal-size support groups per solve batch")
    parser.add_argument("--patch-chunk-size",type=int,help="Number of patches per exact point-head tile")
    parser.add_argument("--solver-kind", choices=("original","shared_huber"), default="original")
    parser.add_argument("--decomposition-layers", type=parse_decomposition_layers,
                        help="Temporal layers performing structural decomposition, e.g. 4,8 (default: all)")
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--balance-ranks",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--fixture",action="store_true",help="Small integration-test model and smoke corpus")
    parser.add_argument("--selection-windows",type=int,help="Optional pilot-only selection subset")
    parser.add_argument("--defer-final-evaluation",action="store_true",help="Optional pilot-only switch")
    parser.add_argument("--print-plan",action="store_true")
    args=parser.parse_args()
    if args.print_plan:
        print(json.dumps(training_plan(args,int(os.environ.get("WORLD_SIZE","6")),training_config(args)),indent=2))
        return
    if any(p is None for p in (args.dataset,args.pair_cache,args.output)):
        parser.error("--dataset, --pair-cache and --output are required for training")
    guard = output_lock(args.output) if int(os.environ.get("RANK", "0")) == 0 else nullcontext()
    with guard:
        run(args)


if __name__ == "__main__":
    main()
