"""Compare finite-step outputs on the original joint objective using an independent FP64 reference."""
import argparse
import json
from pathlib import Path

import torch

from audit_solver import certificate, fixture, reference_path, systems
from pa_msid.solver import decompose


def audit(name, raw):
    problems = list(systems(raw))
    path = reference_path(problems, cap=2000, tol=1e-9)
    long_k = max(path)
    feasible = [certificate(s,u) for s,u in zip(problems,path[long_k])]
    upper = sum(v["objective"] for v in feasible)
    lower = upper - sum(v["gap"] for v in feasible)
    scale = max(upper, 1e-12)
    record = {"case":name, "shape":list(raw[0].shape), "reference_iterations":long_k,
              "reference_objective_interval":[lower,upper], "by_solver":{}}
    results = {}
    for kind in ("original","shared_huber"):
        output = decompose(*raw, steps=5, solver_kind=kind)
        total = 0.
        for s in problems:
            u = output.innovation[s.target,s.rows,s.head].flatten()
            delta = output.coefficients[s.head,:,:,s.target].flatten()-s.anchor
            err = s.b-s.x@delta-u
            total += float(.5*(err@err) + .5*s.ridge*(delta@delta) +
                           s.beta*u.reshape(-1,s.features).norm(dim=1).sum())
        if total < lower-1e-9*scale:
            raise ArithmeticError("joint objective below certified lower bound")
        record["by_solver"][kind] = {"joint_objective":total,
            "excess_over_reference_interval_divided_by_upper":[max(0.,total-upper)/scale,
                                                               max(0.,total-lower)/scale]}
        results[kind]=output
    orig,shared = results.values()
    record["max_abs_U_difference"] = float((orig.innovation-shared.innovation).abs().max())
    record["max_abs_A_difference"] = float((orig.coefficients-shared.coefficients).abs().max())
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    records=[]
    for i,name in enumerate(("full","short_wide","collinear_missing","shared_gap","asynchronous_sparse")):
        source = name if name in ("full","short_wide","collinear_missing") else "full"
        raw=fixture(source,1704+i)
        if name=="shared_gap":
            raw[2][:,5:7]=False
        if name=="asynchronous_sparse":
            raw[2][0,5:]=False
            raw[2][1,3:8]=False
            raw[2][2,::2]=False
        records.append(audit(name,raw))
    args.output.write_text(json.dumps(records,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(args.output)


if __name__=="__main__":
    main()
