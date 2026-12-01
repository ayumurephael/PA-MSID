"""Sparse structural depth preserves eight temporal updates and both task readouts."""
from dataclasses import replace
import json
import sys

import pytest
import torch

from pa_msid.config import ModelConfig
from pa_msid.model import PAMSID, PAEncoderBlock, structural_counts
from pa_msid.train import check_checkpoint_contract, main
from shifted_attention.evaluation.inference import Predictor


def config(**kwargs):
    return replace(ModelConfig(), stream_width=8, temporal_heads=2, decomposition_heads=2,
                   readout_heads=2, patch_width=2, **kwargs)


@pytest.mark.parametrize("layers", [(4, 8), (2, 4, 6, 8)])
def test_sparse_matches_dense_with_only_selected_diagnostic_updates(layers):
    torch.manual_seed(35)
    dense = PAMSID(config()).double().eval()
    sparse = PAMSID(config(decomposition_layers=layers)).double().train()
    source = dense.state_dict()
    sparse.load_state_dict({name: source[name] for name in sparse.state_dict()}, strict=True)
    for depth, block in enumerate(dense.blocks, start=1):
        if depth not in layers:
            with torch.no_grad():
                block.diag_ff[-1].weight.zero_()
    assert len(sparse.blocks) == 8
    assert tuple(i for i,b in enumerate(sparse.blocks,1) if isinstance(b,PAEncoderBlock)) == layers
    x = torch.randn(1, 17, 3, dtype=torch.float64)
    seen = torch.ones_like(x, dtype=torch.bool)
    seen[:,8:10,1] = False
    rows = torch.ones(1,17,dtype=torch.bool)
    channels = torch.ones(1,3,dtype=torch.bool)
    clock = torch.arange(17, dtype=torch.float64)[None]
    yes = torch.ones(1, dtype=torch.bool)
    args = (x, seen, clock, channels, rows)
    labels = dict(normal_values=.75*x, is_fault=yes, mechanism_ok=yes, collect_training=True)
    active_outputs = []
    for layer in layers:
        dense.blocks[layer-1].register_forward_hook(lambda m, args, result: active_outputs.append(result))
    with torch.no_grad():
        base = dense(*args, **labels)
    out = sparse(*args, **labels)
    for key in ("root_logits", "anomaly_logits"):
        torch.testing.assert_close(out[key], base[key])
    torch.testing.assert_close(out["normal_sum"], sum(v[2] for v in active_outputs))
    torch.testing.assert_close(out["invariance_sum"], sum(v[3] for v in active_outputs))
    assert out["solver_factorizations"] == sum(v[4] for v in active_outputs)
    assert out["solver_factorizations"] * 8 == base["solver_factorizations"] * len(layers)
    active_count = structural_counts(seen, rows, channels, yes, yes, sparse.config)
    dense_count = structural_counts(seen, rows, channels, yes, yes, dense.config)
    assert all(a*8 == b*len(layers) for a,b in zip(active_count,dense_count))
    sum(out[k].sum() for k in ("normal_sum", "invariance_sum", "root_logits", "anomaly_logits")).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in sparse.parameters())
    assert all(b.time_ff[0].weight.grad.norm() > 0 for b in sparse.blocks)


def test_layer_config_roundtrip_and_legacy_contract(tmp_path):
    full = config()
    legacy = full.to_dict()
    del legacy["solver_kind"], legacy["decomposition_layers"]
    snap = dict(model_config=legacy, model=PAMSID(full).state_dict())
    path = tmp_path/"legacy.pt"
    torch.save(snap,path)
    assert Predictor(path, "cpu").model.config == full
    check_checkpoint_contract({"contract":{"model_config":legacy}}, {"model_config":full.to_dict()})
    for change in (dict(solver_kind="shared_huber"), dict(decomposition_layers=(4,8))):
        with pytest.raises(ValueError, match="resume contract"):
            check_checkpoint_contract({"contract":{"model_config":legacy}},
                                      {"model_config":replace(full,**change).to_dict()})
    sparse = config(decomposition_layers=(4,8), solver_kind="shared_huber")
    torch.save(dict(model_config=json.loads(json.dumps(sparse.to_dict())),
                    model=PAMSID(sparse).state_dict()), path)
    assert Predictor(path, "cpu").model.config == sparse
    for invalid in ((), (0, 4), (4, 9), (4, 4), (8, 4), (True, 8), "4,8"):
        with pytest.raises(ValueError, match="decomposition_layers"):
            replace(full, decomposition_layers=invalid)


def test_cli_selects_solver_and_temporal_layers(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["train", "--print-plan", "--solver-kind", "shared_huber",
                                      "--decomposition-layers","2,4,6,8"])
    main()
    plan = json.loads(capsys.readouterr().out)["model_config"]
    assert plan["blocks"] == 8 and plan["decomposition_layers"] == [2,4,6,8]
    assert plan["solver_kind"] == "shared_huber"
