"""Whole-model contracts: padding, coupled pretraining, causality and compatibility."""
import torch

from pa_msid.config import ModelConfig
from pa_msid.model import PAMSID, structural_counts


def small(**overrides):
    sizes = dict(stream_width=16, blocks=2, temporal_heads=2, decomposition_heads=2,
                 readout_heads=2, patch_width=4, patch_chunk_size=2,
                 checkpoint_blocks=False, checkpoint_decoder=False)
    return ModelConfig(**(sizes | overrides))


def fixture():
    rng = torch.Generator().manual_seed(20261130)
    x = torch.randn(2, 25, 4, generator=rng, dtype=torch.float64)
    seen = torch.rand(2, 25, 4, generator=rng) > 0.2
    seen[1, 4:8, 1] = False
    rows = torch.arange(25)[None, :] < torch.tensor([[23], [25]])
    channels = torch.tensor([[True, False, True, False], [True, True, True, True]])
    time = (torch.arange(25, dtype=torch.float64)**1.1).expand(2,-1).clone()
    return x, seen, time, channels, rows


def test_model_ledger_and_checkpoint_identity():
    model = PAMSID()
    assert sum(p.numel() for p in model.parameters()) == 24787650
    assert sum(p.numel() for p in model.blocks[0].parameters()) == 1446168
    assert ModelConfig.from_checkpoint(model.config.to_dict()) == model.config


def test_padded_batch_permutation_and_inference():
    torch.manual_seed(3)
    model = PAMSID(small()).double().eval()
    x, seen, time, channels, rows = fixture()
    order = [2, 0, 3, 1]
    with torch.inference_mode():
        baseline = model(x, seen, time, channels, rows)
        permuted = model(x[:,:,order], seen[:,:,order], time, channels[:,order], rows)
        select = channels[0].nonzero().flatten()
        solo = model(x[:1,:23,select], seen[:1,:23,select], time[:1,:23], channels[:1,select])
    torch.testing.assert_close(permuted["root_logits"], baseline["root_logits"][:,order])
    torch.testing.assert_close(permuted["anomaly_logits"], baseline["anomaly_logits"])
    torch.testing.assert_close(solo["root_logits"][0], baseline["root_logits"][0,select])
    torch.testing.assert_close(solo["anomaly_logits"][0], baseline["anomaly_logits"][0,:23])
    assert torch.equal(baseline["root_valid"], (seen & rows[:,:,None] & channels[:,None]).any(1))


def test_time_stream_uses_fixed_clock_and_diagonal_inclusive_causal_attention():
    torch.manual_seed(7)
    model = PAMSID(small()).double().eval()
    x, seen, time, channels, rows = (arg[1:] for arg in fixture())
    altered, later = x.clone(), time.clone()
    altered[:,16:] += 104
    later[:,16:] *= 2.5
    with torch.no_grad():
        h, valid, _ = model.tokenize(x, seen, time, channels, rows)
        other, _, _ = model.tokenize(altered, seen, later, channels, rows)
        for block in model.blocks:
            h = block.temporal(h, valid[0])
            other = block.temporal(other, valid[0])
        torch.testing.assert_close(h[:,:,:4], other[:,:,:4], atol=0, rtol=0)


def test_paired_objectives_gradients_and_support_counts():
    torch.manual_seed(31)
    model = PAMSID(small(checkpoint_blocks=True, checkpoint_decoder=True)).double().train()
    x, seen, time, channels, rows = fixture()
    is_fault = torch.tensor([False, True])
    eligible = is_fault.clone()
    normal = torch.randn_like(x, requires_grad=True)
    packed = model(x, seen, time, channels, rows, normal_values=normal,
                   is_fault=is_fault, mechanism_ok=eligible, collect_training=True)
    assert packed["normal_sum"] > 0 and packed["invariance_sum"] > 0
    g_i = torch.autograd.grad(packed["invariance_sum"], normal, allow_unused=True, retain_graph=True)[0]
    assert g_i is None or torch.count_nonzero(g_i) == 0
    g_n, = torch.autograd.grad(packed["normal_sum"], normal, retain_graph=True)
    assert torch.count_nonzero(g_n[0]) == 0 and g_n[1].norm() > 0
    loss = sum(packed[k].sum() for k in ("normal_sum","invariance_sum","root_logits","anomaly_logits"))
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.blocks[0].gate.grad.norm() > 0
    counts = structural_counts(seen, rows, channels, is_fault, eligible, config=model.config)
    # Independent set enumeration of target blocks and supported coefficient triples.
    n, i = 0, 0
    for b in range(len(rows)):
        length = int(rows[b].sum())
        mask = (seen[b,:length] & channels[b]).split(model.config.patch_width)
        v = torch.stack([m.any(0) for m in mask])
        lag = min(len(v)-1, model.config.max_lag)
        coefficients = set()
        for p in range(lag,len(v)):
            if v[p-lag:p].any():
                n += int(v[p].sum()) * model.config.blocks * model.config.stream_width
                for target in torch.where(v[p])[0].tolist():
                    for tau in range(1,lag+1):
                        for source in torch.where(v[p-tau])[0].tolist():
                            coefficients.add((target,source,tau))
        if eligible[b]:
            i += len(coefficients) * model.config.blocks * model.config.decomposition_heads
    assert tuple(int(val) for val in counts) == (n, i)


def test_short_and_all_missing_windows_have_neutral_evidence_and_ddp_gradients():
    model = PAMSID(small())
    x = torch.tensor([[[float("nan")]], [[1.0]]])
    observed = torch.isfinite(x)
    channels = torch.ones(2,1,dtype=torch.bool)
    row = channels.clone()
    healthy = torch.tensor([False,False])
    output = model(x, observed, torch.zeros(2,1), channels, row,
                   is_fault=healthy, mechanism_ok=healthy, collect_training=True)
    assert output["root_logits"][0].item() == 0
    assert output["anomaly_logits"][0].item() == 0
    assert not output["root_valid"][0].any()
    assert output["normal_sum"] == 0 and output["invariance_sum"] == 0
    sum(output[k].sum() for k in ("root_logits","anomaly_logits","normal_sum","invariance_sum")).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
