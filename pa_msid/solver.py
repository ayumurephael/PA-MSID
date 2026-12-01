"""Differentiable prior-anchored, DOF-bounded multihead lag decomposition."""
from collections import defaultdict
from dataclasses import dataclass
import logging
import math
from typing import NamedTuple

import torch
from torch.utils.checkpoint import checkpoint

from .fragmented import fragmented_primal, use_fragmented
from .shared_huber import shared_huber


LOG = logging.getLogger(__name__)
RIDGE_FLOOR = 1e-5
BACKWARD_ERROR_LIMIT = 1e-4


class Decomposition(NamedTuple):
    innovation: torch.Tensor
    coefficients: torch.Tensor | None
    support: torch.Tensor
    equation_mask: torch.Tensor


@dataclass(frozen=True)
class SolverLayout:
    lag: int
    donor: torch.Tensor
    equation_mask: torch.Tensor
    support: torch.Tensor
    # Each bucket contains equal-size, but possibly different, row and target lists.
    buckets: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    fragment_buckets: tuple[torch.Tensor, ...]
    # None denotes the full lag timeline. Other rows have no target equations.
    union_rows: torch.Tensor | None


def solver_geometry(valid, max_lag=3):
    """Build masks in original patch coordinates. No features or labels required."""
    if valid.ndim != 2 or valid.dtype != torch.bool or max_lag < 0:
        raise ValueError("valid must be a boolean [C,P] tensor; max_lag must be nonnegative")
    c, p = valid.shape
    lag = min(max_lag, max(0, p - 1))
    if not lag or not c:
        return (lag, valid.new_zeros((p-lag, c*lag)), valid.new_zeros((c,p)),
                valid.new_zeros((c,lag,c)))
    # [row, donor, lag], flatten only the two latter axes.
    donor = valid.unfold(1, lag, 1)[:, :p-lag].flip([-1]).permute(1,0,2).reshape(p-lag,c*lag)
    active = valid[:, lag:] & donor.any(-1)
    # An integer count is only used for its positivity. GPU floating GEMM avoids a
    # [C,L,C,P] temporary; all products are exactly 0 or 1 and nonnegative.
    support = (donor.T.float() @ active.T.float() > 0).reshape(c,lag,c)
    equations = torch.cat((valid.new_zeros((c,lag)), active), dim=1)
    return lag, donor, equations, support


def prepare_layout(valid, max_lag=3, *, solver_kind="original"):
    """Reusable for all layers/views with exactly the same acquisition geometry."""
    lag, donor, equations, support = solver_geometry(valid, max_lag)
    if solver_kind == "shared_huber":
        rows = equations[:,lag:].any(0).nonzero().flatten()
        return SolverLayout(lag, donor, equations, support, (), (),
                            None if rows.numel() == donor.shape[0] else rows)
    if solver_kind != "original":
        raise ValueError(f"unknown PA-MSID solver: {solver_kind}")
    groups = defaultdict(list)
    for target, present in enumerate(equations[:, lag:].detach().cpu().tolist()):
        rows = tuple(index for index, keep in enumerate(present) if keep)
        if rows:
            groups[rows].append(target)
    buckets = defaultdict(list)
    for rows, targets in groups.items():
        buckets[len(rows), len(targets)].append((rows, targets))
    index_buckets = []
    for pairs in buckets.values():
        rows, targets = zip(*pairs)
        index_buckets.append((torch.tensor(rows, dtype=torch.long, device=valid.device),
                              torch.tensor(targets, dtype=torch.long, device=valid.device)))
    by_rhs = defaultdict(list)
    for _, targets in index_buckets:
        by_rhs[targets.shape[1]].append(targets)
    fragment_buckets = tuple(torch.cat(chunks) if len(chunks)>1 else chunks[0]
                             for chunks in by_rhs.values())
    union = sorted({row for rows in groups for row in rows})
    union_rows = (None if len(union) == donor.shape[0] else
                  torch.tensor(union, device=valid.device, dtype=torch.long))
    return SolverLayout(lag, donor, equations, support, tuple(index_buckets), fragment_buckets,
                        union_rows)


def _fit(x, y, source_gate, target_gate, gamma, alpha, beta, steps, need_a, dtype):
    """Inputs x[g,h,r,e,q], y[g,h,r,e,j]; each (g,h) is one linear system."""
    x, y = x.to(dtype), y.to(dtype)
    sg = source_gate.to(dtype)[:, None, :, None, :]
    tg = target_gate.to(dtype)[:, None, :, None, :]
    gamma = gamma.to(dtype)[None, :, None, None]
    alpha = alpha.to(dtype)[None, :, None, None]
    beta = beta.to(dtype)[None, :, None, None, None]
    _, _, rows, features, q = x.shape
    m = rows * features
    phi, response = x.flatten(2,3), y.flatten(2,3)
    weighted_x = (x * sg).flatten(2,3)
    weighted_y = (y * tg).flatten(2,3)
    num = weighted_x.transpose(-1,-2) @ weighted_y
    source_energy = x.square().sum(dim=3) * sg.squeeze(3)
    den = source_energy.transpose(-1,-2) @ tg.squeeze(3) + gamma
    raw = num / den
    pred = ((phi @ raw).reshape_as(y) * tg).flatten(2,3)
    rho = (pred * weighted_y).sum(dim=-2, keepdim=True) / (
        pred.square().sum(dim=-2, keepdim=True) + RIDGE_FLOOR
    )
    anchor = raw * rho
    b = response - phi @ anchor
    ridge = alpha * phi.square().sum(dim=(-1,-2), keepdim=True) / m + RIDGE_FLOOR
    primal = q <= m
    transposed = phi.transpose(-1,-2)
    eye = torch.eye(min(q,m), device=x.device, dtype=dtype)
    gram = (transposed @ phi if primal else phi @ transposed) + ridge * eye
    chol, info = torch.linalg.cholesky_ex(gram, check_errors=False)
    ok = info == 0
    # A bad factor must not reach a vendor solver. The entire failing batch is
    # discarded and rebuilt from its input features in FP64 by the caller.
    chol = torch.where(ok[...,None,None], chol, eye)
    with torch.no_grad():
        gram_norm = torch.linalg.vector_norm(gram, dim=(-2,-1))
    def solve(rhs):
        nonlocal ok
        sol = torch.cholesky_solve(rhs, chol)
        with torch.no_grad():
            def norm(t):
                return torch.linalg.vector_norm(t, dim=(-2,-1))
            rel = norm(gram @ sol - rhs) / (gram_norm * norm(sol) + norm(rhs) + 1e-30)
            ok = ok & (rel <= BACKWARD_ERROR_LIMIT)
        return sol

    u = torch.zeros_like(b)
    momentum_state = u
    t = 1.0
    for _ in range(steps):
        res = b - momentum_state
        if primal:
            proposal = b - phi @ solve(transposed @ res)
        else:
            # Q=residual smoother=ridge*(Phi Phi^T + ridge I)^-1.
            proposal = momentum_state + ridge * solve(res)
        groups = proposal.reshape_as(y)
        norm = torch.linalg.vector_norm(groups, dim=3, keepdim=True)
        active = norm > beta
        safe_norm = torch.where(active, norm, 1.0)
        next_u = torch.where(active, groups * (1.0 - beta / safe_norm), 0.0).flatten(2,3)
        next_t = (1 + math.sqrt(1 + 4*t*t)) / 2
        momentum_state = next_u + ((t-1)/next_t) * (next_u-u)
        u, t = next_u, next_t
    a = None
    if need_a:
        delta = solve(transposed @ (b-u)) if primal else transposed @ solve(b-u)
        a = anchor + delta
        ok = ok & torch.isfinite(a.detach()).all(dim=(-2,-1))
    ok = ok & torch.isfinite(u.detach()).all(dim=(-2,-1))
    return u.reshape_as(y), a, ok


def _gather_and_solve(all_x, all_y, all_sg, all_tg, row, target, absolute,
                      gamma, alpha, beta, steps, need_coefficients, dtype, stats):
    """Gather inside the checkpoint boundary to avoid retaining duplicated designs."""
    x = all_x[row].transpose(1,2)
    y = all_y[target[:,:,None], absolute[:,None,:]].permute(0,3,2,4,1)
    sg = all_sg[row]
    tg = all_tg[target[:,:,None], absolute[:,None,:]].transpose(1,2)
    args = (x, y, sg, tg, gamma, alpha, beta, steps, need_coefficients)
    u, a, ok = _fit(*args, dtype)
    if not bool(ok.all()):
        failed = (~ok).nonzero().detach().cpu().tolist()
        if dtype == torch.float64:
            raise FloatingPointError(f"invalid FP64 PA-MSID system(s): {failed}")
        stats[0] += ok.numel()
        LOG.warning("PA-MSID FP64 refactor: targets=%s, failing (group,head)=%s",
                    target.detach().cpu().tolist(), failed)
        u, a, ok = _fit(*args, torch.float64)
        u = u.to(dtype)
        a = a.to(dtype) if need_coefficients else None
        finite = torch.isfinite(u.detach()).all()
        if need_coefficients:
            finite = finite & torch.isfinite(a.detach()).all()
        if not bool(ok.all() & finite):
            raise FloatingPointError(f"unresolved PA-MSID solve after FP64 retry: {failed}")
    return u, a


def decompose(z, gates, valid, gamma, alpha, beta, max_lag=3, steps=5,
              need_coefficients=True, *, group_batch_size=None, layout=None, diagnostics=None,
              head_batch_size=None, checkpoint_groups=True, checkpoint_min_elements=1 << 20,
              fragmented=None, solver_kind="original"):
    """Decompose one unpadded window z[C,P,H,e]. A[h,j,tau-1,i] predicts i.

    Pass prepare_layout(valid,max_lag) to reuse discrete masks across layers.
    The caller should leave CUDA FP32 matrix multiplication at IEEE precision
    during solver forward *and* backward. Autocast is disabled internally.
    """
    if solver_kind not in ("original", "shared_huber"):
        raise ValueError(f"unknown PA-MSID solver: {solver_kind}")
    if z.ndim != 4 or valid.shape != z.shape[:2] or gates.shape != valid.shape:
        raise ValueError("expected z[C,P,H,e], gates and valid[C,P]")
    c, p, h, e = z.shape
    if min(h,e,steps) <= 0 or any(param.shape != (h,) for param in (gamma,alpha,beta)):
        raise ValueError("positive H,e,steps and one gamma/alpha/beta per head required")
    if head_batch_size is not None and head_batch_size <= 0:
        raise ValueError("head_batch_size must be positive")
    if group_batch_size is not None and group_batch_size <= 0:
        raise ValueError("group_batch_size must be positive")
    dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
    if layout is None:
        layout = prepare_layout(valid, max_lag, solver_kind=solver_kind)
    lag = layout.lag
    if layout.equation_mask.shape != (c,p) or lag != min(max_lag,max(0,p-1)):
        raise ValueError("incompatible solver layout")
    q = lag*c
    # Empty reductions produce exact, differentiable zeros even for masked NaN sentinels.
    zero = sum(t.reshape(-1)[:0].sum().to(dtype) for t in (z,gates,gamma,alpha,beta))
    if not lag or not c or (layout.union_rows is not None and not layout.union_rows.numel()):
        return Decomposition(z.new_zeros((c,p,h,e), dtype=dtype)+zero,
                             z.new_zeros((h,c,lag,c), dtype=dtype)+zero if need_coefficients else None,
                             layout.support, layout.equation_mask)
    if solver_kind == "original" and not layout.buckets:
        raise ValueError("original solver requires a grouped layout")
    with torch.autocast(device_type=z.device.type, enabled=False):
        zz = torch.where(valid[:,:,None,None], z, 0.)
        gg = torch.where(valid, gates, 0.)
        # [row,head,feature,donor*lag], donor-major columns.
        lagged = zz.unfold(1, lag, 1)[:, :p-lag].flip([-1])
        x_all = lagged.permute(1,2,3,0,4).reshape(p-lag,h,e,q)
        g_all = gg.unfold(1,lag,1)[:, :p-lag].flip([-1]).permute(1,0,2).reshape(p-lag,q)
        if solver_kind == "shared_huber":
            u, a = shared_huber(x_all, zz, g_all, gg, layout, gamma, alpha, beta,
                                steps, need_coefficients, dtype, head_batch_size,
                                checkpoint_groups, checkpoint_min_elements, diagnostics,
                                RIDGE_FLOOR, BACKWARD_ERROR_LIMIT)
            return Decomposition(u, a, layout.support, layout.equation_mask)
        if use_fragmented(layout,q,e,fragmented):
            u,a = fragmented_primal(x_all, zz, g_all, gg, layout, gamma, alpha, beta,
                                    steps, need_coefficients, dtype, group_batch_size,
                                    head_batch_size, checkpoint_groups, checkpoint_min_elements,
                                    diagnostics, RIDGE_FLOOR, BACKWARD_ERROR_LIMIT)
            return Decomposition(u,a,layout.support,layout.equation_mask)
        u_parts, u_ids, a_parts, a_ids = [], [], [], []
        for bucket_rows, bucket_targets in layout.buckets:
            nrows, ntargets = bucket_rows.shape[1], bucket_targets.shape[1]
            # Cap each gather at approximately 64 MiB of FP32 design data.
            chunk = group_batch_size or max(1, (1 << 24) // (nrows*e*q*h))
            for row, target in zip(bucket_rows.split(chunk), bucket_targets.split(chunk)):
                absolute = row + lag
                # Group and head slices preserve independent mathematical systems.
                # Split a single wide group too if its design exceeds the memory cap.
                head_chunk = head_batch_size or max(1, (1 << 24) // (len(row)*nrows*e*q))
                chunks_u, chunks_a = [], []
                for first in range(0, h, head_chunk):
                    hs = slice(first, min(first+head_chunk, h))
                    args = (x_all[:,hs], zz[:,:,hs], g_all, gg, row, target, absolute,
                            gamma[hs], alpha[hs], beta[hs], steps, need_coefficients, dtype)
                    stats = [0]
                    elements = len(row)*nrows*e*q*(hs.stop-first)
                    if (checkpoint_groups and torch.is_grad_enabled() and
                            elements >= checkpoint_min_elements):
                        part_u, part_a = checkpoint(_gather_and_solve, *args, stats,
                                                    use_reentrant=False, preserve_rng_state=False)
                    else:
                        part_u, part_a = _gather_and_solve(*args, stats)
                    if diagnostics is not None:
                        systems = len(row)*(hs.stop-first)
                        diagnostics["factorizations"] = diagnostics.get("factorizations",0) + systems
                        diagnostics["fp64_refactors"] = diagnostics.get("fp64_refactors",0) + stats[0]
                    chunks_u.append(part_u)
                    if need_coefficients:
                        chunks_a.append(part_a)
                u = chunks_u[0] if len(chunks_u)==1 else torch.cat(chunks_u,dim=1)
                if need_coefficients:
                    a = chunks_a[0] if len(chunks_a)==1 else torch.cat(chunks_a,dim=1)
                u_parts.append(u.permute(0,4,2,1,3).reshape(-1,h,e))
                u_ids.append((target[:,:,None]*p + absolute[:,None,:]).reshape(-1))
                if need_coefficients:
                    a_parts.append(a.permute(0,3,1,2).reshape(-1,h,q))
                    a_ids.append(target.flatten())
        u_out = torch.zeros((c*p,h,e), device=z.device, dtype=dtype).index_copy(
            0, torch.cat(u_ids), torch.cat(u_parts))
        a_out = None
        if need_coefficients:
            columns = torch.zeros((c,h,q), device=z.device, dtype=dtype).index_copy(
                0, torch.cat(a_ids), torch.cat(a_parts))
            a_out = columns.permute(1,2,0).reshape(h,c,lag,c)
    return Decomposition(u_out.reshape(c,p,h,e), a_out, layout.support, layout.equation_mask)
