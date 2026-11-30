"""Compare no_sync gradient accumulation with a single global objective on CPU."""
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from pa_msid.config import ModelConfig
from pa_msid.model import PAMSID, structural_counts
from pa_msid.train import masks, scaled_loss, task_weights


def _model():
    torch.manual_seed(1239)
    config = ModelConfig(stream_width=16, blocks=2, temporal_heads=2, decomposition_heads=2,
                         readout_heads=2, patch_width=4, max_lag=2,
                         checkpoint_blocks=True, checkpoint_decoder=True)
    return PAMSID(config).double()


def _inputs():
    rng = torch.Generator().manual_seed(458)
    data = []
    # Rank 0 sees a short healthy window and an all-missing window; neither has a lagged
    # equation. Rank 1 sees a healthy window and a supported paired fault window.
    for j, (length, channels, is_fault) in enumerate(((3, 1, False), (15, 3, False),
                                                      (18, 2, False), (21, 4, True))):
        values = torch.randn(1, length, channels, generator=rng, dtype=torch.float64)
        observed = torch.ones_like(values, dtype=torch.bool)
        if j == 1:
            observed.zero_()
        if j == 3:
            observed[:, 4:8, 1] = False
            observed[:, 12:16, 3] = False
        flags = torch.tensor([is_fault])
        channel_valid = torch.ones((1, channels), dtype=torch.bool)
        row_valid = torch.ones((1, length), dtype=torch.bool)
        known = row_valid.clone()
        known[:, 3::5] = False
        data.append(dict(values=values, time=torch.arange(length, dtype=torch.float64)[None],
                         observed=observed, channel_valid=channel_valid, row_valid=row_valid,
                         normal_values=torch.randn(values.shape, generator=rng, dtype=torch.float64),
                         is_fault=flags, mechanism_ok=flags, R_known=channel_valid, E=channel_valid,
                         R=channel_valid & flags, Y_known=known,
                         Y=torch.arange(length)[None].remainder(3).eq(1) & flags))
    return data


def _counts(batch, config):
    r, y = masks(batch)
    n, i = structural_counts(batch["observed"], batch["row_valid"], batch["channel_valid"],
                             batch["is_fault"], batch["mechanism_ok"], config=config)
    return torch.stack([r.sum(), y.sum(), n, i])


def _components(model, batch):
    features = ("values", "observed", "time", "channel_valid", "row_valid", "normal_values",
                "is_fault", "mechanism_ok")
    return model(**{name: batch[name] for name in features}, collect_training=True)


def _direct_gradient():
    model = _model()
    windows = _inputs()
    denom = sum(_counts(w, model.config) for w in windows)
    scalar_sums = []
    for batch in windows:
        out = _components(model, batch)
        root_ok, point_ok = masks(batch)
        sums = []
        for key, label, ok in (("root_logits", "R", root_ok), ("anomaly_logits", "Y", point_ok)):
            sums.append(torch.nn.functional.binary_cross_entropy_with_logits(
                out[key][ok].float(), batch[label][ok].float(), reduction="sum"))
        sums.extend([out["normal_sum"].float(), out["invariance_sum"].float()])
        scalar_sums.append(torch.stack(sums))
    total = torch.stack(scalar_sums).sum(dim=0)
    loss = (total / denom.float() * torch.tensor([1., 1., .1, .1])).sum()
    loss.backward()
    return denom, total.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}


def _local_pass(net, config, rank, denominator, distributed):
    windows = _inputs()[2*rank:2*rank+2]
    weights = task_weights(denominator, 2) * torch.tensor([1., 1., .1, .1])
    numerator = torch.zeros(4)
    for k, batch in enumerate(windows):
        context = net.no_sync() if distributed and k == 0 else nullcontext()
        with context:
            loss, detached = scaled_loss(_components(net, batch), batch, masks(batch), weights)
            loss.backward()
        numerator += detached
    return numerator


def _rank(rank, store_url, out_path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store_url,
                            timeout=timedelta(seconds=90))
    try:
        model = _model()
        net = DistributedDataParallel(model, broadcast_buffers=False, find_unused_parameters=True)
        counts = sum(_counts(w, model.config) for w in _inputs()[2*rank:2*rank+2])
        if rank == 0:
            assert counts[2:].tolist() == [0, 0]
        else:
            assert (counts[2:] > 0).all()
        dist.all_reduce(counts)
        numer = _local_pass(net, model.config, rank, counts, distributed=True)
        dist.all_reduce(numer)
        if rank == 0:
            gradients = {n:p.grad for n, p in model.named_parameters()}
            torch.save((counts, numer, gradients), out_path)
    finally:
        dist.destroy_process_group()


def test_distributed_accumulation_matches_global_loss(tmp_path):
    torch.set_num_threads(1)
    denom, numer, expected = _direct_gradient()
    assert (denom > 0).all()
    if sys.platform != "win32" and dist.is_available() and dist.is_gloo_available():
        # File-store avoids port allocation races, including parallel pytest workers.
        output = tmp_path / "gradients.pt"
        store_url = (Path(tmp_path) / "gloo_init").resolve().as_uri()
        mp.spawn(_rank, args=(store_url, output), nprocs=2, join=True)
        actual_counts, actual_numer, gradients = torch.load(output, weights_only=True)
        torch.testing.assert_close(actual_counts, denom)
    else:
        # FileStore rendezvous can reject escaped/non-ASCII Windows paths. The two
        # independent replicas implement the same rank average without transport.
        ranks = [_model(), _model()]
        actual_numer = sum(_local_pass(net, net.config, rank, denom, distributed=False)
                           for rank, net in enumerate(ranks))
        gradients = {n: (p.grad + dict(ranks[1].named_parameters())[n].grad) / 2
                     for n, p in ranks[0].named_parameters()}
    torch.testing.assert_close(actual_numer, numer, rtol=2e-6, atol=1e-6)
    assert set(gradients) == set(expected)
    for name, g in gradients.items():
        torch.testing.assert_close(g, expected[name], rtol=3e-6, atol=1e-7,
                                   msg=lambda m: f"{name}: {m}")
