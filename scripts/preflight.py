"""Six-rank BF16 forward/backward preflight with the complete training objective."""
import json
import os
from time import perf_counter
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from pa_msid.config import ModelConfig
from pa_msid.model import PAMSID, structural_counts
from pa_msid.train import masks, scaled_loss, task_weights


def main():
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda",rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    torch.manual_seed(17)
    config = ModelConfig()
    model = PAMSID(config).to(device)
    net = DDP(model,device_ids=[rank],broadcast_buffers=False,find_unused_parameters=True)
    opt = torch.optim.AdamW(model.decay_parameter_groups(.05),lr=1e-7,betas=(.9,.95))
    for n,t,fragmented in ((1,256,False), (16,512,True), (128,2048,False), (128,2048,True)):
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        g = torch.Generator(device=device).manual_seed(700+n+rank)
        clean = torch.randn((1,t,n),device=device,generator=g)
        fault = clean.clone()
        fault[:, t//2:t//2+8, 0] += 2
        obs = torch.ones_like(clean,dtype=torch.bool)
        if fragmented:
            idx = torch.arange(n,device=device)
            start = (idx % (t//8-3)) * 8 + 24
            times = torch.arange(t,device=device)[:,None]
            obs[0] = (times < start) | (times >= start+8)
        row = torch.ones((1,t),device=device,dtype=torch.bool)
        chan = torch.ones((1,n),device=device,dtype=torch.bool)
        yes = torch.ones(1,device=device,dtype=torch.bool)
        targets = dict(observed=obs,channel_valid=chan,row_valid=row,R_known=chan,E=chan,
                       Y_known=row,R=torch.zeros_like(chan),Y=torch.zeros_like(row))
        targets["R"][:,0]=True
        targets["Y"][:,t//2:t//2+8]=True
        keep = masks(targets)
        nc,ac = structural_counts(obs,row,chan,yes,yes,config=config)
        counts = torch.stack((keep[0].sum(),keep[1].sum(),nc,ac)).to(device)
        dist.all_reduce(counts)
        weights = task_weights(counts,dist.get_world_size()) * torch.tensor([1.,1.,.1,.1],device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out=net(fault,obs,torch.arange(t,device=device,dtype=torch.float64)[None],chan,row,
                    normal_values=clean,is_fault=yes,mechanism_ok=yes,collect_training=True)
        loss,terms=scaled_loss(out,targets,keep,weights)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        peak=torch.cuda.max_memory_reserved()
        record=dict(rank=rank,n=n,t=t,fragmented=fragmented,seconds=perf_counter()-started,
                    peak_gib=peak/2**30,loss_sums=terms.tolist(),grad_norm=float(norm))
        print(json.dumps(record),flush=True)
        if peak>72*(2**30):
            raise RuntimeError("preflight exceeded the memory budget")
        dist.barrier()
    dist.destroy_process_group()

if __name__=="__main__":
    main()
