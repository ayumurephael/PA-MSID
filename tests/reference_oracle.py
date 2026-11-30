"""FP64 reference for one PA-MSID layer/head; CPU only, no benchmark data needed.

Run with the workspace Python. This small oracle materializes tiny matrices for
independent comparisons. Inputs z and gate denote features and gate outputs.
"""
from pathlib import Path
import json
import math

import torch

EPS = 1e-5
torch.set_default_dtype(torch.float64)


def shrink(value, threshold):
    norm = torch.linalg.vector_norm(value, dim=1, keepdim=True)
    active = norm > threshold
    denominator = torch.where(active, norm, torch.ones_like(norm))
    return torch.where(active, value * (1.0 - threshold / denominator), 0.0)


def solve_group(phi, y, anchor, width, gamma_ridge, threshold, iterations, system):
    """Target columns share the same rows. Coordinates within a patch are adjacent."""
    m, q = phi.shape
    eye = torch.eye
    if system == "primal":
        chol = torch.linalg.cholesky(phi.T @ phi + gamma_ridge * eye(q))
        def refine(residual):
            return torch.cholesky_solve(phi.T @ residual, chol)
    elif system == "dual":
        chol = torch.linalg.cholesky(phi @ phi.T + gamma_ridge * eye(m))
        def refine(residual):
            return phi.T @ torch.cholesky_solve(residual, chol)
    else:
        raise ValueError(system)

    y0 = y - phi @ anchor
    u, w = torch.zeros_like(y0), torch.zeros_like(y0)
    t = 1.0
    for _ in range(iterations):
        value = y0 - phi @ refine(y0 - w)
        next_u = shrink(value.reshape(-1, width, y.shape[1]), threshold).reshape_as(y)
        next_t = (1 + math.sqrt(1 + 4 * t*t)) / 2
        w = next_u + (t-1)/next_t * (next_u-u)
        u, t = next_u, next_t
    return u, anchor + refine(y0-u)


def oracle(z, gate, valid, alpha=1.0, gamma=1.0, threshold=0.5, iterations=5,
           system="primal", share=True):
    """Unbatched true-width window. Inputs [N,P,e],[N,P],[N,P]; A[j,tau-1,i]."""
    n, patches, e = z.shape
    lag = min(3, max(0, patches - 1))
    u_out = torch.zeros_like(z)
    a_out = torch.zeros(n * lag, n)
    if not lag:
        return u_out, a_out.reshape(n, lag, n)
    z = torch.where(valid[..., None], z, 0.)
    gate = torch.where(valid, gate, 0.)
    # patch-major, head-coordinate-major rows; donor-major, lag-minor columns
    sources = torch.stack([z[:, lag-k:patches-k] for k in range(1, lag+1)], dim=1)
    x_full = sources.permute(2,3,0,1).reshape(patches-lag, e, n*lag)
    donor_gate = torch.stack([gate[:, lag-k:patches-k] for k in range(1,lag+1)],dim=1)
    donor_gate = donor_gate.reshape(n*lag, patches-lag).T
    inputs_ok = torch.stack([valid[:,lag-k:patches-k] for k in range(1,lag+1)]).any(dim=(0,1))
    groups = {}
    for i in range(n):
        rows = tuple((valid[i,lag:] & inputs_ok).nonzero().flatten().tolist())
        if rows:
            groups.setdefault((rows, None if share else i), []).append(i)
    for (rows,_), targets in groups.items():
        r = list(rows)
        x = x_full[r]
        phi = x.flatten(0,1)
        y3 = z[targets][:,lag:][:,r].permute(1,2,0)
        target_gate = gate[targets][:,lag:][:,r].T
        weights = donor_gate[r, :, None] * target_gate[:, None, :]
        numer = torch.einsum("peq,pei,pqi->qi", x, y3, weights)
        denom = torch.einsum("peq,pqi->qi", x*x, weights) + gamma
        a_raw = numer / denom
        y = y3.flatten(0,1)
        m = target_gate.repeat_interleave(e,dim=0)
        pred = m * (phi @ a_raw)
        rho = (m*y*pred).sum(dim=0) / (pred.square().sum(dim=0) + EPS)
        anchor = a_raw * rho
        ridge = alpha * phi.square().sum() / phi.shape[0] + EPS
        u,a = solve_group(phi,y,anchor,e,ridge,threshold,iterations,system)
        u_by_channel = u.reshape(len(r),e,len(targets)).permute(2,0,1)
        for target,values in zip(targets, u_by_channel):
            u_out[target,torch.tensor(r)+lag] = values
        a_out[:,targets] = a
    return u_out, a_out.reshape(n, lag, n)


def error(a, b):
    return float((a - b).abs().max().detach())


def close(a,b):
    torch.testing.assert_close(a,b,atol=2e-10,rtol=1e-9)


def checks():
    rng = torch.Generator().manual_seed(20261130)
    def rand(*size):
        return torch.randn(size, generator=rng)
    results = {}
    phi, y, a0 = rand(12,8), rand(12,3), rand(8,3)
    phi[:, -1] = phi[:,1]
    ridge = 0.25 * phi.square().sum() / 12 + EPS
    g = phi.T @ phi + ridge * torch.eye(8)
    p = phi @ torch.linalg.solve(g,phi.T)
    q = torch.eye(12)-p
    e = y-phi@a0-rand(12,3)
    delta = torch.linalg.solve(g,phi.T@e)
    joint = ((e-phi@delta).square().sum() + ridge*delta.square().sum()) / 2
    reduced = (e * (q@e)).sum()/2
    close(joint,reduced)
    eig = torch.linalg.eigvalsh(q)
    assert eig.min()>0 and eig.max()<=1+1e-12 and q.trace()>=12*0.25/1.25
    results.update(elimination_abs=error(joint,reduced), trace=float(q.trace()), trace_bound=2.4)
    for k in (1,5,80):
        up,ap = solve_group(phi,y,a0,3,ridge,0.27,k,"primal")
        ud,ad = solve_group(phi,y,a0,3,ridge,0.27,k,"dual")
        close(up,ud)
        close(ap,ad)
        stationarity = phi.T @ (phi@ap + up - y) + ridge*(ap-a0)
        close(stationarity,torch.zeros_like(ap))
        pg = shrink((up + q@(y-phi@a0-up)).reshape(4,3,3),0.27).reshape_as(up)-up
        y0 = y - phi @ a0
        residual = y0 - up
        dual = q @ residual
        largest = dual.reshape(4,3,3).norm(dim=1).max()
        dual = dual / max(1.,float(largest)/0.27)
        primal = (residual * (q @ residual)).sum()/2 + 0.27*up.reshape(4,3,3).norm(dim=1).sum()
        lower = (dual*y0).sum() - (dual.square().sum() + (phi.T @ dual).square().sum()/ridge)/2
        gap = float(primal - lower)
        assert gap >= -1e-12
        results[f"k{k}"] = dict(primal_dual_u_abs=error(up,ud), primal_dual_a_abs=error(ap,ad),
                                a_stationarity_max=float(stationarity.abs().max()),
                                u_prox_mapping_max=float(pg.abs().max()), objective_gap_upper_bound=gap)
    assert results["k80"]["u_prox_mapping_max"] < 2e-5
    # Exact threshold convention including a zero and exactly-equal norm.
    boundary = torch.tensor([[[0.0]], [[0.5]], [[1.5]]])
    close(shrink(boundary,0.5),torch.tensor([[[0.0]],[[0.0]],[[1.0]]]))
    # Conditional trace is large despite the exact unique U being all zero.
    ident = torch.eye(4)
    lam = 1+EPS
    r = torch.full((4,1),0.5)
    u,_ = solve_group(ident,r,torch.zeros_like(r),1,lam,0.5,5,"dual")
    assert not u.any()
    results["zero_u_despite_dof"] = dict(trace=4*lam/(1+lam),threshold=0.5,
                                          max_kkt_input=float((lam*r/(1+lam)).abs().max()))
    # Reachable lag matrix and a data-dependent anchor, with one planted innovation
    # orthogonal to every donor value. The corresponding healthy head input is
    # constant. The threshold alone can suppress this entire innovation.
    constant = torch.zeros(1, 7, 32)
    constant[..., 0] = 1.
    anomaly = constant.clone()
    anomaly[0, -1, 1] = 0.4
    gate_half = torch.full((1, 7), 0.5)
    all_present = torch.ones(1, 7, dtype=torch.bool)
    lag_u, _ = oracle(anomaly, gate_half, all_present)
    local_design = constant[0, 3:].reshape(-1, 1).repeat(1, 3)
    local_target = anomaly[0, 3:].reshape(-1, 1)
    local_ridge = local_design.square().sum() / 128 + EPS
    system_matrix = local_design.T @ local_design + local_ridge * torch.eye(3)
    local_q = torch.eye(128) - local_design @ torch.linalg.solve(system_matrix, local_design.T)
    # Each of three identical donors has squared norm 4, pair weight 1/4.
    raw_anchor = torch.full((3, 1), 0.5)
    prediction = local_design @ raw_anchor
    scalar = 0.25 * (prediction * local_target).sum() / (0.25 * prediction.square().sum() + EPS)
    kkt = (local_q @ (local_target - prediction * scalar)).reshape(4, 32)
    assert (anomaly - constant).norm() == 0.4 and not lag_u.any()
    assert local_q.trace() > 127 and kkt.norm(dim=1).max() < 0.5
    results["planted_innovation_missed"] = dict(equations=128, conditional_trace=float(local_q.trace()),
        trace_fraction=float(local_q.trace() / 128), injected_norm=float((anomaly - constant).norm()),
        max_kkt_input=float(kkt.norm(dim=1).max()), threshold=0.5, max_abs_u5=float(lag_u.abs().max()))
    # Calibration is a weighted window norm bound. A true lag design can overshoot
    # the first scalar when the raw target and donor trajectories are (0,1),(1,1).
    weights = torch.tensor([0.5,0.5])
    h = torch.tensor([1.,1.]) / 6.
    target = torch.tensor([0.,1.])
    rho = ((weights*h)*(weights*target)).sum()/((weights*h).square().sum()+EPS)
    assert (rho*h)[0] > target[0] and (weights*rho*h).norm() <= (weights*target).norm()
    results["pointwise_overshoot"] = float((rho*h)[0])

    z,gate = rand(4,9,3), rand(4,9).sigmoid()
    mask = torch.ones(4,9,dtype=torch.bool)
    mask[:2,4] = False
    mask[2,3::3] = False
    mask[3] = False
    z = torch.where(mask[:,:,None],z,torch.nan)
    gu,ga = oracle(z,gate,mask)
    pu,pa = oracle(z,gate,mask,system="dual",share=False)
    close(gu,pu)
    close(ga,pa)
    assert torch.isfinite(gu).all() and torch.isfinite(ga).all()
    assert not gu[:,:3].any() and not gu[~mask].any() and not ga[3].any() and not ga[:,:,3].any()
    perm = torch.tensor([2,3,1,0])
    uu,aa = oracle(z[perm],gate[perm],mask[perm])
    close(uu,gu[perm])
    close(aa,ga[perm][:,:,perm])
    results["mask_groups_and_permutation"] = dict(grouped_u_abs=error(gu,pu),
        grouped_a_abs=error(ga,pa), permuted_u_abs=error(uu,gu[perm]),permuted_a_abs=error(aa,ga[perm][:,:,perm]))
    valid1 = torch.ones(1,1,dtype=torch.bool)
    u_empty, a_empty = oracle(torch.zeros(2,0,3),torch.zeros(2,0),torch.zeros(2,0,dtype=torch.bool))
    assert u_empty.shape == (2,0,3) and a_empty.shape == (2,0,2)
    u1,a1 = oracle(rand(1,1,3),rand(1,1).sigmoid(),valid1)
    assert not u1.any() and a1.shape==(1,0,1)
    # Nontrivial univariate recurrence, with only self-lags.
    uw,aw = oracle(rand(1,7,3),torch.full((1,7),0.5),torch.ones(1,7,dtype=torch.bool))
    assert uw.any() and aw.any()
    no_history = torch.zeros(2,4,dtype=torch.bool)
    no_history[0,3]=True
    us,aa = oracle(rand(2,4,2),torch.ones(2,4),no_history)
    assert not us.any() and not aa.any()
    # Symmetry of flattening, and no padded donor or target leaking into actual columns.
    mask_pad = torch.cat((mask, torch.zeros(1,9,dtype=torch.bool)))
    pad_u,pad_a = oracle(torch.cat((z,rand(1,9,3))),torch.cat((gate,rand(1,9).sigmoid())),mask_pad)
    close(gu,pad_u[:4])
    close(ga,pad_a[:4,:,:4])
    results["boundary_masks"] = "P=0 or 1, single-channel self-lags, zero donor history, empty padded channel: passed"

    # Directional derivative through the complete five-step computation, including
    # the window-dependent prior, adaptive ridge, final refit and all trainable scalars.
    mask_grad = torch.ones(2,7,dtype=torch.bool)
    z0,gate0 = rand(2,7,2),rand(2,7)
    params = [z0, gate0, torch.tensor(1.0), torch.tensor(1.0),torch.tensor(0.37)]
    direction = [rand(*x.shape) for x in params]
    for x in params:
        x.requires_grad_()
    def scalar(values):
        data, logit, alpha, gamma, thresh = values
        u, a = oracle(data,logit.sigmoid(),mask_grad,alpha,gamma,thresh)
        return u.square().sum() + a.square().sum()
    grads=torch.autograd.grad(scalar(params),params)
    h = 1e-6
    fd=(scalar([x+h*v for x,v in zip(params,direction)]) -
        scalar([x-h*v for x,v in zip(params,direction)]))/(2*h)
    analytic=sum((g*v).sum() for g,v in zip(grads,direction))
    torch.testing.assert_close(fd,analytic,atol=3e-7,rtol=1e-6)
    results["full_fista_gradient"] = dict(autograd=float(analytic),finite_difference=float(fd.detach()),
                                          abs_error=error(fd,analytic))
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = {"precision":"float64","device":"cpu","torch":str(torch.__version__),"seed":20261130,
           "tests":checks()}
    path = Path(__file__).with_name("reference_results.json")
    path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(out,ensure_ascii=False,indent=2))
