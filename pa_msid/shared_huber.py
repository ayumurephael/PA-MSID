"""One differentiable Huber preconditioner per head and window.

C starts at the shared ridge solution. At iteration k the innovation is the
group soft-threshold of the residual at the extrapolated W_k. Return U from
the last such evaluation and C from its gradient update. This staggered pair
recovers the original finite-K prox/refit on a common support.
"""
import logging
import math

import torch
from torch.utils.checkpoint import checkpoint


LOG = logging.getLogger(__name__)


def _huber_iteration(x, y, source_gate, target_gate, observed, gamma, alpha, beta,
                     steps, need_a, dtype, floor, error_limit):
    # x[head, patch, feature, donor_lag], y[head, patch, feature, target].
    x, y = x.to(dtype), y.to(dtype)
    sg, tg = source_gate.to(dtype), target_gate.to(dtype) * observed
    gamma, alpha, beta = (s.to(dtype) for s in (gamma, alpha, beta))
    h, rows, e, q = x.shape
    c = y.shape[-1]
    phi = x.reshape(h,rows*e,q)
    xt = phi.transpose(1,2)
    mask = observed[None,:,None,:]
    energy = x.square().sum(dim=2)
    weighted_x = (x * sg[None,:,None,:]).reshape_as(phi)
    wy = y * tg[None,:,None,:]
    num = weighted_x.transpose(1,2) @ wy.reshape(h,rows*e,c)
    den = (energy * sg).transpose(1,2) @ tg + gamma[:,None,None]
    raw = num / den
    prediction = (phi @ raw).reshape_as(y) * tg[None,:,None,:]
    scale = (prediction * wy).sum((1,2)) / (prediction.square().sum((1,2)) + floor)
    anchor = raw * scale[:,None,:]
    b = torch.where(mask, y - (phi @ anchor).reshape_as(y), 0.)
    # Zero-equation target columns have identically zero RHS and coefficient.
    count = (observed.sum(0) * e).clamp_min(1)
    ridge = alpha[:,None] * (energy.sum(2) @ observed.to(dtype)) / count + floor
    upper = ridge.amax(-1, keepdim=True)
    gap = (upper-ridge)[:,None,:]
    primal = q <= rows*e
    # On the dual path represent every iterate as C=Phi.T @ V. Then
    # G^-1 Phi.T = Phi.T (Phi Phi.T + lambda_bar I)^-1; no Woodbury subtraction.
    kernel = xt @ phi if primal else phi @ xt
    eye = torch.eye(kernel.shape[-1], dtype=dtype, device=x.device)
    gram = kernel + upper[:,:,None] * eye
    chol, info = torch.linalg.cholesky_ex(gram,check_errors=False)
    ok = info == 0
    chol = torch.where(ok[:,None,None], chol, eye)
    with torch.no_grad():
        gram_norm = torch.linalg.vector_norm(gram, dim=(-2,-1))

    def solve(rhs):
        nonlocal ok
        answer = torch.cholesky_solve(rhs,chol)
        with torch.no_grad():
            residual_norm = torch.linalg.vector_norm(gram@answer-rhs,dim=(-2,-1))
            denom = (gram_norm * torch.linalg.vector_norm(answer,dim=(-2,-1))
                     + torch.linalg.vector_norm(rhs,dim=(-2,-1)) + 1e-30)
            ok = ok & (residual_norm/denom <= error_limit)
        return answer

    flat_b = b.reshape(h,rows*e,c)
    previous = solve(xt @ flat_b if primal else flat_b)
    extrap = previous
    momentum = 1.
    for k in range(steps):
        fitted = ((phi if primal else kernel) @ extrap).reshape_as(y)
        resid = torch.where(mask, b - fitted, 0.)
        norm = torch.linalg.vector_norm(resid, dim=2, keepdim=True)
        threshold = beta[:,None,None,None]
        active = norm > threshold
        divisor = torch.where(active,norm,1.)
        innovation = torch.where(active,resid * (1. - threshold/divisor),0.)
        if k == steps-1 and not need_a:
            break
        # G W + Phi.T D(W) - W Lambda equals Phi.T Z + W (barLambda - Lambda):
        # Z uses B-U on each active patch and the extrapolated prediction elsewhere.
        pseudo_response = torch.where(mask,b-innovation,fitted).reshape_as(flat_b)
        rhs = (xt @ pseudo_response if primal else pseudo_response) + gap * extrap
        updated = solve(rhs)
        if k+1 < steps:
            next_momentum = (1. + math.sqrt(1. + 4.*momentum**2)) / 2.
            extrap = updated + (momentum-1.)/next_momentum * (updated-previous)
            previous, momentum = updated, next_momentum

    a = anchor + (updated if primal else xt @ updated) if need_a else None
    ok = ok.all() & torch.isfinite(innovation.detach()).all()
    if need_a:
        ok = ok & torch.isfinite(a.detach()).all()
    return innovation.permute(3,1,0,2), a, ok


def _checked_slice(x, y, sg, tg, mask, gamma, alpha, beta, steps, need_a, dtype, floor, error_limit):
    args = (x, y, sg, tg, mask, gamma, alpha, beta, steps, need_a)
    u, a, ok = _huber_iteration(*args,dtype,floor,error_limit)
    retry = not bool(ok)
    if retry:
        if dtype == torch.float64:
            raise FloatingPointError("shared Huber FP64 solve failed")
        LOG.warning("PA-MSID rebuilding shared Huber system in FP64")
        u, a, ok = _huber_iteration(*args,torch.float64,floor,error_limit)
        u = u.to(dtype)
        ok = ok & torch.isfinite(u.detach()).all()
        if need_a:
            a = a.to(dtype)
            ok = ok & torch.isfinite(a.detach()).all()
        if not bool(ok):
            raise FloatingPointError("shared Huber FP64 retry failed")
    return u, a, retry


def shared_huber(x_all, z, g_all, gates, layout, gamma, alpha, beta, steps, need_a,
                 dtype, head_limit, checkpoint_heads, checkpoint_min, diagnostics,
                 floor, error_limit):
    c,p,h,e = z.shape
    lag, rows = layout.lag, layout.union_rows
    x = x_all.permute(1,0,2,3)
    y = z[:,lag:].permute(2,1,3,0)
    tg = gates[:,lag:].T
    observed = layout.equation_mask[:,lag:].T
    if rows is not None:
        x, y = x.index_select(1,rows), y.index_select(1,rows)
        g_all = g_all.index_select(0,rows)
        tg, observed = tg.index_select(0,rows), observed.index_select(0,rows)
    m, q = x.shape[1]*e, x.shape[-1]
    materialized = max(m*q, min(m,q)**2, m*c)
    heads = head_limit or max(1, (1<<24)//materialized)
    all_u, all_a = [], []
    for offset in range(0,h,heads):
        end = min(offset+heads,h)
        sl = slice(offset,end)
        args = (x[sl],y[sl],g_all,tg,observed,gamma[sl],alpha[sl],beta[sl],
                steps,need_a,dtype,floor,error_limit)
        if checkpoint_heads and torch.is_grad_enabled() and (end-offset)*materialized >= checkpoint_min:
            u,a,retried = checkpoint(_checked_slice,*args,use_reentrant=False,preserve_rng_state=False)
        else:
            u,a,retried = _checked_slice(*args)
        all_u.append(u)
        if need_a:
            all_a.append(a)
        if diagnostics is not None:
            n = end-offset
            diagnostics["factorizations"] = diagnostics.get("factorizations",0)+n
            diagnostics["fp64_refactors"] = diagnostics.get("fp64_refactors",0)+(n if retried else 0)
    joined = torch.cat(all_u,dim=2) if len(all_u)>1 else all_u[0]
    if rows is None:
        result = torch.cat((joined.new_zeros(c,lag,h,e),joined),dim=1)
    else:
        result = joined.new_zeros(c,p,h,e).index_copy(1,rows+lag,joined)
    a = torch.cat(all_a,0).reshape(h,c,lag,c) if need_a else None
    return result,a
