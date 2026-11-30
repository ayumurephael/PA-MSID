"""Use fresh PA-MSID weights to verify deployed score aggregation and identity."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pa_msid.config import ModelConfig
from pa_msid.model import PAMSID
from shifted_attention.evaluation import rca
from shifted_attention.evaluation.inference import Predictor, normalizer
from shifted_attention.evaluation.platform import source_identity


@pytest.fixture
def checkpoint(tmp_path):
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(17)
    with torch.random.fork_rng():
        torch.set_rng_state(rng.get_state())
        cfg = ModelConfig(stream_width=16, blocks=1, temporal_heads=2, decomposition_heads=2,
                          readout_heads=4, fista_steps=5)
        model = PAMSID(cfg)
    path = tmp_path / "model.pt"
    torch.save(dict(model_config=asdict(cfg), model=model.state_dict()), path)
    return path


def test_window_scores_and_given_event_match_frozen_protocol(checkpoint, tmp_path):
    p = Predictor(checkpoint, "cpu")
    assert isinstance(p.model, PAMSID)
    rng = np.random.default_rng(133)
    x = rng.normal(size=(565,3)).astype("float32")
    x[47] = np.nan
    x[:,2] = np.nan
    t = np.cumsum(rng.uniform(0.5,1.5,size=565))
    ref = x[:17]
    center, scale = normalizer(ref)
    tensor = torch.as_tensor
    def oracle(a, b):
        xx = x[a:b]
        mask = np.isfinite(xx)
        data = np.where(mask, np.clip((xx-center)/scale,-30,30), 0.)
        with torch.inference_mode():
            return p.model(tensor(data[None]),tensor(mask[None]),tensor((t[a:b]-t[a])[None]),
                           torch.ones((1,3),dtype=torch.bool))
    point, hits = p.anomaly(x[:63], t[:63], first=17, ref=ref, width=32, stride=16)
    logits_sum, expected_hits = np.zeros(46), np.zeros(46, dtype=np.int32)
    for a in [17,31]:
        pred = oracle(a,a+32)
        valid = pred["anomaly_valid"][0].numpy()
        sl = slice(a-17, a+32-17)
        logits_sum[sl] += np.where(valid,pred["anomaly_logits"][0].float().numpy(),0)
        expected_hits[sl] += valid
    expected = np.where(expected_hits, 1/(1+np.exp(-logits_sum/np.maximum(expected_hits,1))),0)
    np.testing.assert_equal(hits, expected_hits)
    np.testing.assert_allclose(point, expected, atol=1e-7)
    assert hits[47-17] == 0 and point[47-17] == 0

    origins = [17,53]  # frozen event rule: 512-wide, right-align the last window
    preds = [oracle(a,a+512) for a in origins]
    root = np.maximum.reduce([torch.where(out["root_valid"],out["root_logits"].sigmoid(),0)[0].numpy()
                              for out in preds])
    cols = ["sensor-a","sensor-b","sensor-c"]
    arr = tmp_path/"record.npz"
    np.savez(arr,x=x,time=t,reference=ref,columns=cols)
    record = dict(file=arr.name,sha256=hashlib.sha256(arr.read_bytes()).hexdigest(),columns=cols,
                  candidate_ids=cols,events=[dict(id="fault",start=17,stop=565,targets=[cols[0]],status="eligible")],
                  dataset="fixture",truth_unit="direct-channel",release="test",id="r",group="g")
    rows, alarm = rca.score_record(p,tmp_path,record,None)
    assert alarm is None and rows[0]["windows"] == 2
    assert rows[0]["evidence"] == [True,True,False]
    np.testing.assert_allclose(rows[0]["scores"],root,atol=1e-7)
    assert p.identity(checkpoint)["predictor"] == "pa-msid-v1"


def test_pa_checkpoint_id_required(checkpoint,tmp_path):
    payload = torch.load(checkpoint,weights_only=True)
    payload["model_config"].pop("architecture_id")
    path = tmp_path/"untagged.pt"
    torch.save(payload,path)
    with pytest.raises(ValueError,match="architecture_id"):
        Predictor(path,"cpu")


def test_source_identity_covers_independent_backbone(tmp_path):
    for pkg in ("pa_msid","shifted_attention"):
        (tmp_path/pkg).mkdir()
        (tmp_path/pkg/"__init__.py").write_text("",encoding="utf8")
    code = tmp_path/"pa_msid"/"solver.py"
    code.write_text("version = 1\n",encoding="utf8")
    first = source_identity(tmp_path)
    code.write_text("version = 2\n",encoding="utf8")
    assert first["source_sha256"] != source_identity(tmp_path)["source_sha256"]


@pytest.mark.skipif(not os.environ.get("PA_BENCHMARK_FIXTURES"), reason="frozen benchmark assets not supplied")
def test_published_metric_engines_and_msds_event(checkpoint, tmp_path, monkeypatch):
    from shifted_attention.evaluation import tsad
    base = Path(os.environ["PA_BENCHMARK_FIXTURES"])
    name = "657_YAHOO_id_107_WebService_tr_500_1st_1260.csv"
    series = base / "TSB-AD-U" / name
    for paper, counts in ((False,(350,180)), (True,(700,68))):
        for split, expected in zip(("U","M"), counts):
            assert len(tsad.inventory(base,split,paper)) == expected
    monkeypatch.setattr(tsad,"inventory",lambda *unused: [series])
    for suite, nmetrics, nrows in (("tsb",9,1440), ("timercd",16,940)):
        args = SimpleNamespace(data=base,output=tmp_path/suite,action=suite,predictor="pa-msid",
                               device="cpu",width=None,stride=None,checkpoint=checkpoint,split="U",
                               metric_engine="fast" if suite=="timercd" else "official")
        tsad.run(args)
        row = json.loads((args.output / "U" / (series.stem+".json")).read_bytes())
        assert row["metric_status"] == "scored" and len(row["metrics"]) == nmetrics
        assert row["n"] == nrows
    ledger = json.loads((base / "rca/msds.json").read_bytes())
    item = next(r for r in ledger if any(e["status"]=="eligible" for e in r["events"]))
    event = next(e for e in item["events"] if e["status"]=="eligible")
    rows, _ = rca.score_record(Predictor(checkpoint,"cpu"),base,dict(item,events=[event]),None)
    assert len(rows) == 1 and rows[0]["status"] == "eligible"
    assert np.isfinite(list(rows[0]["metrics"].values())).all()
