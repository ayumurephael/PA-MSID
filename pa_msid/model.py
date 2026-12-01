"""PA-MSID dual-stream encoder, complementary readouts and paired objectives."""
from functools import partial
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .attention import MultiHeadAttention, StateLinear, masked_rows
from .config import ModelConfig
from .solver import decompose, prepare_layout, solver_geometry


class CorrectedProjection(nn.Module):
    """An affine map plus an initially zero learned nonlinear correction."""
    def __init__(self, in_features, out_features, linear_only=False):
        super().__init__()
        self.skip = StateLinear(in_features, out_features)
        self.hidden = None if linear_only else StateLinear(in_features, out_features)
        self.correction = None if linear_only else StateLinear(out_features, out_features)

    def forward(self, x):
        base = self.skip(x)
        if self.correction is None:
            return base
        return base + self.correction(F.gelu(self.hidden(x)))


def feed_forward(dim, bias=True):
    return nn.Sequential(StateLinear(dim, dim * 4, bias=bias), nn.GELU(),
                         StateLinear(dim * 4, dim, bias=bias))


def patch_positions(time, row_valid, patch_width, dim, clock_tick=1.0):
    """Use completed patch centers and a predeclared clock unit."""
    clock = time.double()
    relative = torch.where(row_valid, clock - clock[:, :1], 0.0)
    clocks = relative.unflatten(-1, (-1, patch_width))
    lengths = row_valid.unflatten(-1, (-1, patch_width)).sum(-1).clamp_min(1)
    pos = clocks.sum(-1) / (lengths * (patch_width * clock_tick))
    k = torch.arange(0, dim, 2, device=time.device, dtype=torch.float64)
    phase = pos[..., None] * torch.exp(-k * (math.log(10000.0) / dim))
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


def structural_counts(observed, row_valid, channel_valid, is_fault, mechanism_ok, config=None):
    """Raw preprojection scalar count and jointly supported coefficient count per update.

    The paired view uses the exact same acquisition mask and sequence coordinates.
    Run this on the CPU collation tensors before the distributed denominator reduction.
    """
    cfg = config or ModelConfig()
    w, width, heads = cfg.patch_width, cfg.stream_width, cfg.decomposition_heads
    n_normal = observed.new_zeros((), dtype=torch.int64)
    n_inv = n_normal.clone()
    for b, rows in enumerate(row_valid.sum(-1).tolist()):
        obs = observed[b, :rows] & channel_valid[b] & row_valid[b, :rows, None]
        v = F.pad(obs.T, (0, (-rows) % w)).reshape(obs.shape[1], (rows+w-1)//w, w).any(-1)
        _, _, equations, support = solver_geometry(v, cfg.max_lag)
        n_normal += equations.sum() * (cfg.structural_depth * width)
        if bool(is_fault[b]) and bool(mechanism_ok[b]):
            n_inv += support.sum() * (cfg.structural_depth * heads)
    return n_normal, n_inv


class TemporalBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.stream_width
        self.time_norm = nn.LayerNorm(width)
        self.time_attention = MultiHeadAttention(width, config.temporal_heads)
        self.time_ff_norm = nn.LayerNorm(width)
        self.time_ff = feed_forward(width)

    def temporal(self, states, valid):
        """states: [views, channels, patches, width]; one acquisition mask per pair."""
        visible = valid.expand(states.shape[0], -1, -1)
        mask = visible.flatten(0, 1)
        x = self.time_norm(states).flatten(0, 1)
        context = self.time_attention(x, x, mask, mask, self.config.source_chunk_size, causal=True)
        states = masked_rows(states + context.reshape_as(states), visible)
        return masked_rows(states + self.time_ff(self.time_ff_norm(states)), visible)

    def forward(self, states, valid):
        return self.temporal(states, valid)


class PAEncoderBlock(TemporalBlock):
    def __init__(self, config):
        super().__init__(config)
        width = config.stream_width
        heads = config.decomposition_heads
        self.struct_norm = nn.LayerNorm(width)
        self.z_proj = StateLinear(width, width, bias=False)
        self.gate = nn.Parameter(torch.zeros(width))
        self.gamma_raw = nn.Parameter(torch.full((heads,), math.log(math.expm1(1.0))))
        self.alpha_raw = nn.Parameter(torch.full((heads,), math.log(math.expm1(0.75))))
        self.beta_raw = nn.Parameter(torch.full((heads,), math.log(math.expm1(0.5))))
        self.innovation_proj = StateLinear(width, width, bias=False)
        self.diag_norm = nn.LayerNorm(width, bias=False)
        self.diag_ff = feed_forward(width, bias=False)

    def forward(self, states, diagnostic, valid, *, layout, collect, eligible):
        cfg = self.config
        states = self.temporal(states, valid)
        z = masked_rows(self.z_proj(self.struct_norm(states)), valid)
        z = z.unflatten(-1, (cfg.decomposition_heads, -1))
        scores = F.linear(states, self.gate.unsqueeze(0)).squeeze(-1).to(states.dtype)
        gates = torch.where(valid, torch.sigmoid(scores), 0.0)
        gamma = F.softplus(self.gamma_raw)
        alpha = 0.25 + F.softplus(self.alpha_raw)
        beta = F.softplus(self.beta_raw)
        solver_stats = {}

        def solve(view):
            return decompose(z[view], gates[view], valid, gamma, alpha, beta,
                             cfg.max_lag, cfg.fista_steps, eligible,
                             group_batch_size=cfg.group_batch_size, layout=layout,
                             head_batch_size=cfg.head_batch_size, diagnostics=solver_stats,
                             solver_kind=cfg.solver_kind)

        factual = solve(0)
        projected = self.innovation_proj(factual.innovation.flatten(-2))
        diagnostic = masked_rows(diagnostic + self.diag_ff(self.diag_norm(projected)), valid)
        zero = projected.reshape(-1)[:1].sum() * 0
        normal_sum = zero
        inv_sum = zero
        if collect:
            healthy = solve(1) if states.shape[0] == 2 else factual
            # Unsupported groups have been scattered as exact zeros.
            normal_sum = healthy.innovation.square().sum()
            if eligible:
                diff = factual.coefficients - healthy.coefficients.detach()
                inv_sum = torch.where(layout.support, diff.square(), 0.0).sum()
        return (states, diagnostic, normal_sum, inv_sum,
                solver_stats.get("factorizations", 0), solver_stats.get("fp64_refactors", 0))


class SeedPool(nn.Module):
    """Shared learned seeds; the whole residual path vanishes on empty sets."""
    def __init__(self, dim, heads, seeds, source_chunk=None):
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(seeds, dim))
        nn.init.normal_(self.seeds, std=0.02)
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.attention = MultiHeadAttention(dim, heads)
        self.ff = feed_forward(dim)
        self.source_chunk = source_chunk

    def forward(self, memory, valid):
        seed = self.seeds.unsqueeze(0).expand(memory.shape[0], -1, -1)
        # Match residual dtype to the surrounding features under mixed precision.
        seed = seed.to(memory.dtype)
        query_ok = valid.any(dim=-1, keepdim=True).expand(-1, seed.shape[1])
        a = seed + self.attention(self.q_norm(seed), self.kv_norm(memory), valid,
                                  query_ok, self.source_chunk)
        return masked_rows(a + self.ff(self.ff_norm(a)), query_ok)


class PAMSID(nn.Module):
    """Offline PA-MSID. The single fact-only forward is shared by all benchmarks."""

    def __init__(self, config=None):
        super().__init__()
        self.config = cfg = config or ModelConfig()
        w, s, d = cfg.patch_width, cfg.stream_width, cfg.final_width
        self.tokenizer = CorrectedProjection(3*w, s)
        layers = cfg.decomposition_layers
        self.blocks = nn.ModuleList(
            PAEncoderBlock(cfg) if layers is None or number in layers else TemporalBlock(cfg)
            for number in range(1, cfg.blocks + 1)
        )
        self.t_final = nn.LayerNorm(s)
        self.c_final = nn.LayerNorm(s, bias=False)
        self.root_pool = SeedPool(d, cfg.readout_heads, cfg.root_seeds)
        self.root_compress = CorrectedProjection(cfg.root_seeds*d, d)
        self.root_norm = nn.LayerNorm(d)
        self.root_self = MultiHeadAttention(d, cfg.readout_heads)
        self.root_score = nn.Sequential(nn.LayerNorm(d), StateLinear(d, 1))
        self.unpatch = StateLinear(d, w*d)
        self.point_pool = SeedPool(d, cfg.readout_heads, cfg.point_seeds, cfg.source_chunk_size)
        self.point_compress = CorrectedProjection(cfg.point_seeds*d, d)
        self.point_score = nn.Sequential(nn.LayerNorm(d), StateLinear(d, 1))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, CorrectedProjection) and m.correction is not None:
                nn.init.zeros_(m.correction.weight)
                nn.init.zeros_(m.correction.bias)

    def decay_parameter_groups(self, weight_decay):
        """Decoupled decay applies only to affine projection/FFN weights."""
        decay_ids = {id(m.weight) for m in self.modules() if isinstance(m, nn.Linear)}
        return [
            {"params": [p for p in self.parameters() if p.requires_grad and id(p) in decay_ids],
             "weight_decay": weight_decay},
            {"params": [p for p in self.parameters() if p.requires_grad and id(p) not in decay_ids],
             "weight_decay": 0.0},
        ]

    def tokenize(self, values, observed, time, channel_valid, row_valid=None):
        if values.ndim != 3 or min(values.shape) < 1 or observed.shape != values.shape:
            raise ValueError("Expected nonempty values and observed tensors [batch,time,channel].")
        b, t, c = values.shape
        if time.shape != (b,t) or channel_valid.shape != (b,c):
            raise ValueError("Time and channel masks must match observation axes.")
        if row_valid is None:
            row_valid = torch.ones((b, t), dtype=torch.bool, device=values.device)
        if row_valid.shape != (b,t):
            raise ValueError("row_valid must have shape [batch,time].")
        w = self.config.patch_width
        pad = (-t) % w
        rows = F.pad(row_valid.bool(), (0,pad))
        obs = observed.bool() & channel_valid.bool()[:, None, :] & row_valid.bool()[:, :, None]
        clean = torch.where(obs, values, 0.0)
        x_patch = F.pad(clean.transpose(1, 2), (0,pad)).unflatten(-1, (-1,w))
        observed_padded = F.pad(obs.transpose(1, 2), (0,pad))
        obs_patch = observed_padded.unflatten(-1, (-1,w))
        valid = obs_patch.any(dim=-1)
        row_patch = rows.unflatten(-1, (-1,w))[:,None].expand_as(obs_patch)
        patch_input = torch.cat((x_patch, obs_patch.to(clean.dtype), row_patch.to(clean.dtype)), dim=-1)
        z = self.tokenizer(patch_input)
        pos = patch_positions(F.pad(time, (0,pad)), rows, w, z.shape[-1], self.config.clock_tick)
        return masked_rows(z + pos[:, None].to(z.dtype), valid), valid, observed_padded

    def _run(self, fn, *args, rematerialize):
        if rematerialize and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def root_head(self, encoded, valid):
        b, c, p, d = encoded.shape
        present = valid.any(dim=-1)
        pooled = self.root_pool(encoded.reshape(b*c, p, d), valid.reshape(b*c, p))
        u = masked_rows(self.root_compress(pooled.reshape(b,c,-1)), present)
        z = self.root_norm(u)
        summary = u + self.root_self(z,z,present,present,self.config.source_chunk_size)
        logits = self.root_score(summary).squeeze(-1)
        return torch.where(present, logits, 0.0), present

    def _point_chunk(self, encoded, observed):
        b,c,p,d = encoded.shape
        w = self.config.patch_width
        projected = self.unpatch(encoded)
        points = projected.reshape(b,c,p,w,d)
        features = points.reshape(b,c,p*w,d).transpose(1,2).reshape(b*p*w,c,d)
        valid = observed.transpose(1,2).reshape(b*p*w,c)
        pooled = self.point_pool(features, valid)
        summarised = self.point_compress(pooled.flatten(1))
        logits = self.point_score(summarised).reshape(b,p*w)
        return torch.where(valid.any(-1).reshape(b,p*w), logits, 0.0)

    def forward(self, values, observed, time, channel_valid, row_valid=None, *,
                normal_values=None, is_fault=None, mechanism_ok=None, collect_training=False):
        b, t, c = values.shape
        cfg = self.config
        if row_valid is None:
            row_valid = torch.ones_like(time, dtype=torch.bool)
        if collect_training:
            if is_fault is None or mechanism_ok is None or is_fault.shape != (b,) or mechanism_ok.shape != (b,):
                raise ValueError("Training requires per-window is_fault and mechanism_ok")
            fault_flags = is_fault.bool().tolist()
            mechanism_flags = mechanism_ok.bool().tolist()
            if any(fault_flags) and (normal_values is None or normal_values.shape != values.shape):
                raise ValueError("Each fault anchor requires its matched clean observation")
        else:
            fault_flags = mechanism_flags = [False] * b

        tokens, valid, observed_pad = self.tokenize(values, observed, time, channel_valid, row_valid)
        clean_tokens = {}
        if any(fault_flags):
            fault_ids = [idx for idx, flag in enumerate(fault_flags) if flag]
            take = torch.tensor(fault_ids, device=values.device)
            matched, _, _ = self.tokenize(normal_values[take], observed[take], time[take],
                                          channel_valid[take], row_valid[take])
            clean_tokens = dict(zip(fault_ids, matched.unbind(0)))

        n_sum = tokens.new_zeros(())
        i_sum = tokens.new_zeros(())
        encoded_windows = []
        factorizations = 0
        refactors = 0
        for idx, rows in enumerate(row_valid.sum(-1).tolist()):
            # An all-padding fixture is a single unsupported dummy patch/channel.
            patches = max(1, (rows + cfg.patch_width-1) // cfg.patch_width)
            channels = channel_valid[idx].nonzero().flatten()
            if channels.numel() == 0:
                channels = torch.zeros(1, dtype=torch.long, device=values.device)
            visible = valid[idx, channels, :patches]
            factual = tokens[idx, channels, :patches]
            views = [factual]
            if fault_flags[idx]:
                views.append(clean_tokens[idx][channels, :patches])
            states = torch.stack(views)
            diagnostic = torch.zeros_like(factual)
            layout = prepare_layout(visible, cfg.max_lag, solver_kind=cfg.solver_kind)
            for block in self.blocks:
                if not isinstance(block, PAEncoderBlock):
                    states = self._run(block, states, visible, rematerialize=cfg.checkpoint_blocks)
                    continue
                fn = partial(block, layout=layout, collect=collect_training,
                             eligible=fault_flags[idx] and mechanism_flags[idx])
                states, diagnostic, n, i, factors, retries = self._run(
                    fn, states, diagnostic, visible, rematerialize=cfg.checkpoint_blocks)
                factorizations += factors
                refactors += retries
                n_sum = n_sum + n
                i_sum = i_sum + i
            mixed = masked_rows(torch.cat([self.t_final(states[0]), self.c_final(diagnostic)], -1), visible)
            padded = F.pad(mixed, (0, 0, 0, valid.shape[-1] - patches))
            full = mixed.new_zeros((c, valid.shape[-1], cfg.final_width))
            encoded_windows.append(full.index_copy(0, channels, padded))

        encoded = torch.stack(encoded_windows)
        root_logits, root_valid = self.root_head(encoded, valid)
        w, chunk = cfg.patch_width, cfg.patch_chunk_size
        point_scores = []
        for start in range(0, encoded.shape[2], chunk):
            stop = min(start + chunk, encoded.shape[2])
            point_scores.append(self._run(self._point_chunk, encoded[:, :, start:stop],
                                          observed_pad[:, :, start*w:stop*w],
                                          rematerialize=cfg.checkpoint_decoder))
        output = dict(root_logits=root_logits, root_valid=root_valid,
                      anomaly_logits=torch.cat(point_scores, -1)[:, :t],
                      anomaly_valid=observed_pad.any(dim=1)[:, :t])
        if collect_training:
            output.update(normal_sum=n_sum, invariance_sum=i_sum,
                          solver_factorizations=factorizations, solver_fp64_refactors=refactors)
        return output
