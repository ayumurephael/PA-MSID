"""Audit the shipped PA-MSID solver against an independent dense CPU FP64 oracle.

Example: python scripts/audit_solver.py --device cuda:0 --output solver-audit.json
Timings measure solver forward on the selected device, excluding reusable geometry
and reference calculations. This standalone audit needs PyTorch and this checkout.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa_msid.solver import BACKWARD_ERROR_LIMIT, RIDGE_FLOOR, decompose, prepare_layout


@dataclass
class System:
    target: int
    head: int
    rows: list
    features: int
    x: torch.Tensor
    b: torch.Tensor
    anchor: torch.Tensor
    smoother: torch.Tensor
    gram: torch.Tensor
    ridge: float
    beta: float


def fixture(name, seed):
    """Generate on CPU in FP64 so different audit devices see the same examples."""
    c,p,h,e = {"full": (4,12,2,4), "short_wide": (12,6,2,3),
               "collinear_missing": (6,12,2,4), "weak_impulse": (1,7,1,32)}[name]
    rng = torch.Generator().manual_seed(seed)
    z = torch.randn(c,p,h,e, dtype=torch.float64, generator=rng)
    g = torch.randn(c,p, dtype=torch.float64, generator=rng).sigmoid()
    valid = torch.ones(c,p, dtype=torch.bool)
    if name == "collinear_missing":
        z[1] = z[0]
        z[2] = z[0] + .0001*z[2]
        valid[1,5] = False
        valid[2,6:9] = False
        valid[3,1:4] = False
        valid[-1,:] = False
    if name == "weak_impulse":
        z.zero_()
        z[...,0] = 1
        z[0,-1,0,1] = .4
        g.fill_(.5)
    one = torch.ones(h,dtype=z.dtype)
    return z,g,valid,one,one.clone(),.5*one


def systems(args):
    """Explicit column construction, penalized scalar anchor and dense residual Q."""
    z, gate, valid, gamma, alpha, beta = args
    c,p,h,e = z.shape
    lag = min(3,p-1)
    for i in range(c):
        rows = [r for r in range(lag,p) if valid[i,r] and valid[:,r-lag:r].any()]
        if not rows:
            continue
        for head in range(h):
            y = z[i,rows,head].flatten()
            columns, slopes = [], []
            for j in range(c):
                for tau in range(1,lag+1):
                    idx = [r-tau for r in rows]
                    donor = z[j,idx,head] * valid[j,idx,None]
                    w = gate[i,rows]*gate[j,idx]*valid[j,idx]
                    columns.append(donor.flatten())
                    slopes.append((w[:,None]*donor*y.reshape(-1,e)).sum() /
                                  ((w[:,None]*donor.square()).sum()+gamma[head]))
            x = torch.stack(columns,dim=1)
            raw = torch.stack(slopes)
            m = gate[i,rows].repeat_interleave(e)
            v = m*(x@raw)
            anchor = raw*((m*y)@v)/(v@v+1e-5)
            ridge = float(alpha[head]*x.square().sum()/y.numel()+1e-5)
            gram = x.T@x+ridge*torch.eye(x.shape[1], dtype=x.dtype)
            # The oracle uses a dense residual operator and never calls production code.
            identity = torch.eye(len(y),dtype=x.dtype)
            q = ridge*torch.linalg.solve(x@x.T+ridge*identity,identity)
            yield System(i,head,rows,e,x,y-x@anchor,anchor,q,gram,ridge,float(beta[head]))


def prox(v, features, beta):
    groups = v.reshape(-1,features)
    n = torch.linalg.vector_norm(groups,dim=1,keepdim=True)
    return (groups*(1-beta/n.clamp_min(1e-300)).clamp_min(0.)).flatten()


def certificate(s, u):
    residual = s.b-u
    t = s.smoother@residual
    obj = float(.5*(residual@t) + s.beta*u.reshape(-1,s.features).norm(dim=1).sum())
    scale = max(1.,float(t.reshape(-1,s.features).norm(dim=1).max())/s.beta)
    dual = t/scale
    lower = float(dual@s.b-.5*(dual@dual+(s.x.T@dual).square().sum()/s.ridge))
    gap = obj-lower
    if gap < -1e-9*max(1.,abs(obj)):
        raise ArithmeticError("negative primal-dual certificate beyond roundoff")
    return {"objective":obj, "gap":max(0.,gap),
            "relative_gap":max(0.,gap)/max(1.,float(.5*s.b@(s.smoother@s.b))),
            "prox_residual":float((u-prox(u+t,s.features,s.beta)).abs().max())}


def reference_path(problems, cap, tol):
    """Advance each target's FISTA until the same iteration meets all certificates."""
    state = [(s.b*0,s.b*0) for s in problems]
    snapshots = {}
    momentum = 1.
    for k in range(1,cap+1):
        next_t = (1+math.sqrt(1+4*momentum**2))/2
        new_state = []
        for s,(last,w) in zip(problems,state):
            out = prox(w+s.smoother@(s.b-w),s.features,s.beta)
            new_state.append((out,out+(momentum-1)/next_t*(out-last)))
        momentum,state = next_t,new_state
        if k in (1,5) or k % 10 == 0 or k == cap:
            us = [u for u,_ in state]
            if k in (1,5):
                snapshots[k] = us
            if k>5 and (max(certificate(s,u)["relative_gap"]
                               for s,u in zip(problems,us)) <= tol or k==cap):
                snapshots[k] = us
                return snapshots
    raise AssertionError("long-reference cap must exceed five")


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def bench(args, layout, k, cfg):
    device = args[0].device
    def call():
        return decompose(*args,steps=k,layout=layout,checkpoint_groups=False)
    times = []
    with torch.no_grad():
        for _ in range(cfg.warmup):
            call()
        sync(device)
        if device.type=="cuda":
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        out = None
        for _ in range(cfg.repeats):
            del out
            start = time.perf_counter()
            out = call()
            sync(device)
            times.append(time.perf_counter()-start)
        peak = torch.cuda.max_memory_allocated(device)-baseline if device.type=="cuda" else None
    return out, {"median_seconds":statistics.median(times),"min_seconds":min(times),
                 "peak_extra_allocated_bytes":peak,"repeats":cfg.repeats}


def compare(problems, us, out, near):
    n_groups = zero_groups = 0
    u_error = a_error = gap = prox_err = rel_gap = 0.
    traces = []
    all_u = out.innovation.detach().cpu().double()
    all_a = out.coefficients.detach().cpu().double()
    for s,reference in zip(problems,us):
        u = all_u[s.target,s.rows,s.head].flatten()
        a = all_a[s.head,:,:,s.target].flatten()
        true_a = s.anchor+torch.linalg.solve(s.gram,s.x.T@(s.b-reference))
        torch.testing.assert_close(u,reference,rtol=near,atol=near)
        torch.testing.assert_close(a,true_a,rtol=near,atol=near)
        u_error = max(u_error,float((u-reference).abs().max()))
        a_error = max(a_error,float((a-true_a).abs().max()))
        c = certificate(s,u)
        gap, rel_gap, prox_err = max(gap,c["gap"]),max(rel_gap,c["relative_gap"]),max(prox_err,c["prox_residual"])
        grouped = u.reshape(-1,s.features)
        n_groups += grouped.shape[0]
        zero_groups += int((grouped==0).all(dim=1).sum())
        traces.append(float(s.smoother.trace()/len(s.b)))
    count = out.innovation.shape[0]*out.innovation.shape[1]*out.innovation.shape[2]
    assert n_groups==int(out.equation_mask.sum())*out.innovation.shape[2]
    return {"max_absolute_innovation_error":u_error,"max_absolute_coefficient_error":a_error,
            "max_target_primal_dual_gap":gap,"max_target_relative_gap":rel_gap,
            "max_target_prox_residual":prox_err,"min_target_conditional_trace_fraction":min(traces),
            "supported_patch_head_groups":n_groups,"excluded_patch_head_groups":count-n_groups,
            "exact_zero_innovation_groups":zero_groups,"supported_zero_fraction":zero_groups/n_groups}


def gradients(inputs,device):
    """Float64 on the requested device, away from a threshold kink."""
    z,g,v,gm,al,beta = inputs
    params = [p.to(device).double().detach().requires_grad_() for p in (z,g,gm,al,beta)]
    valid = v.to(device)
    layout = prepare_layout(valid)
    def f(pp):
        z,g,gm,al,be = pp
        a = decompose(z,g,valid,gm,al,be,layout=layout)
        return a.innovation.square().sum()+a.coefficients.square().sum()
    dirs = [torch.linspace(-.2,.7,p.numel(),dtype=p.dtype,device=device).reshape_as(p)
            for p in params]
    ad = sum((v*d).sum() for v,d in zip(torch.autograd.grad(f(params),params),dirs))
    eps = 1e-6
    with torch.no_grad():
        fd = (f([p+eps*d for p,d in zip(params,dirs)])-
              f([p-eps*d for p,d in zip(params,dirs)]))/(2*eps)
    torch.testing.assert_close(ad,fd,atol=5e-6,rtol=2e-6)
    return {"autograd":float(ad),"central_difference":float(fd),"absolute_error":float((ad-fd).abs())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--dtype",choices=["float32","float64"],default="float32")
    parser.add_argument("--seed",type=int,default=20261130)
    parser.add_argument("--long-cap",type=int,default=500)
    parser.add_argument("--gap-tol",type=float,default=1e-6)
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--warmup",type=int,default=1)
    parser.add_argument("--output",type=Path)
    cfg = parser.parse_args()
    if cfg.long_cap<=5 or cfg.repeats<=0 or cfg.warmup<0 or cfg.gap_tol<=0:
        parser.error("use long-cap > 5, repeats >= 1, warmup >= 0 and gap-tol > 0")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    device,dtype = torch.device(cfg.device),getattr(torch,cfg.dtype)
    report = {"torch":str(torch.__version__),"device":str(device),"dtype":cfg.dtype,
              "device_name":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
              "seed":cfg.seed,"long_cap":cfg.long_cap,"relative_gap_tol":cfg.gap_tol,
              "lag_cap":3,"gamma":1.,"alpha":1.,"group_penalty":.5,"ridge_floor":RIDGE_FLOOR,
              "solve_error_limit":BACKWARD_ERROR_LIMIT,"trace_fraction_lower_bound":.5,"cases":{}}
    for case_id,name in enumerate(("full","short_wide","collinear_missing","weak_impulse")):
        raw = fixture(name,cfg.seed+case_id)
        args = [t.to(device=device,dtype=dtype if t.is_floating_point() else t.dtype) for t in raw]
        # Reference the actual rounded inputs, independently recomputed on CPU in FP64.
        oracle_input = [t.cpu().double() if t.is_floating_point() else t.cpu() for t in args]
        probs = list(systems(oracle_input))
        path = reference_path(probs,cfg.long_cap,cfg.gap_tol)
        long_k = max(path)
        layout = prepare_layout(args[2])
        record = {"input_shape":list(raw[0].shape),"long_k":long_k,"by_k":{}}
        for k,us in path.items():
            out,cost = bench(args,layout,k,cfg)
            info = compare(probs,us,out,4e-4 if dtype==torch.float32 else 1e-8)
            if info["min_target_conditional_trace_fraction"] < .5-1e-10:
                raise ArithmeticError("conditional trace bound failed")
            if name=="weak_impulse" and info["supported_zero_fraction"]!=1.0:
                raise ArithmeticError("weak planted impulse should be removed")
            info.update(cost)
            record["by_k"][str(k)] = info
        record["long_oracle_meets_tolerance"] = all(
            certificate(s,u)["relative_gap"]<=cfg.gap_tol for s,u in zip(probs,path[long_k]))
        report["cases"][name] = record
    report["directional_derivative_fp64"]=gradients(fixture("full",cfg.seed),device)
    result = json.dumps(report,indent=2,allow_nan=False)
    if cfg.output:
        cfg.output.parent.mkdir(parents=True,exist_ok=True)
        cfg.output.write_text(result+"\n",encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
