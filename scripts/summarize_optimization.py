"""Validate paired six-rank benchmark runs, then summarize measured optimizer updates."""
import argparse
import json
from pathlib import Path
from statistics import mean, median


def load_run(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not records or records[0]["event"] != "start" or records[-1]["event"] != "summary":
        raise ValueError(f"{path}: incomplete benchmark file")
    header = records[0]
    rows = records[1:-1]
    if len(rows) != header["warmup_steps"] + header["measured_steps"]:
        raise ValueError(f"{path}: missing updates")
    for offset, row in enumerate(rows):
        if (row["event"] != "update" or row["variant"] != header["variant"]
            or row["step"] != header["start_step"] + offset + 1
            or row["measured"] != (offset >= header["warmup_steps"])):
            raise ValueError(f"{path}: invalid update sequence")
    return header, rows


def run_identity(header):
    fields = ("common_weights_sha256", "train_manifest", "pair_contract", "seed", "global_batch",
              "world", "microbatch", "accumulation", "start_step", "balance_ranks", "workers",
              "warmup_steps", "measured_steps", "optimizer", "gpu", "precision")
    identity = {field: header[field] for field in fields}
    identity["common_config"] = {key: value for key, value in header["config"].items()
                                 if key not in {"decomposition_layers", "solver_kind"}}
    return identity


def active_layers(header):
    return len(header["config"].get("decomposition_layers") or range(header["config"]["blocks"]))


def physical_samples(row):
    return [(rank["rank"],rank["windows"]) for rank in row["ranks"]]


def summarize(files):
    base_header, base_rows = load_run(files[0])
    results = {}
    for path in files:
        header, rows = load_run(path)
        if run_identity(header) != run_identity(base_header):
            raise ValueError(f"{path}: run conditions, corpus or shared weights differ")
        variant = header["variant"]
        if variant in results:
            raise ValueError(f"Duplicated variant: {variant}")
        for previous, current in zip(base_rows, rows):
            if physical_samples(previous) != physical_samples(current):
                raise ValueError(f"{path}: rank-to-window mapping differs at update {current['step']}")
            if previous["loss_counts"][:2] != current["loss_counts"][:2]:
                raise ValueError(f"{path}: supervised denominators differ at update {current['step']}")
            for task in (2, 3):
                if (previous["loss_counts"][task] * active_layers(header) !=
                        current["loss_counts"][task] * active_layers(base_header)):
                    raise ValueError(f"{path}: structural denominator per layer differs at update {current['step']}")
        measured = [r for r in rows if r["measured"]]
        ref = [r for r in base_rows if r["measured"]]
        wall = [r["wall_s"] for r in measured]
        ratios = [before["wall_s"]/after["wall_s"] for before,after in zip(ref,measured)]
        critical = [max(r["ranks"], key=lambda k: k["wall_s"]) for r in measured]
        peak_bytes = max(k["peak_reserved_bytes"] for r in measured for k in r["ranks"])
        task_means = []
        for i in range(4):
            count = sum(r["loss_counts"][i] for r in measured)
            task_means.append(sum(r["loss_means"][i]*r["loss_counts"][i] for r in measured)/count
                              if count else None)
        results[variant] = dict(parameters=header["parameters"], measured_steps=len(measured),
                                windows=len(measured)*header["global_batch"], mean_step_s=mean(wall),
                                median_step_s=median(wall), mean_max_data_wait_s=mean(r["data_wait_s"] for r in measured),
                                mean_max_update_s=mean(r["update_s"] for r in measured),
                                critical_rank_data_wait_fraction=sum(k["data_wait_s"] for k in critical) / sum(wall),
                                aggregate_speedup=sum(r["wall_s"] for r in ref)/sum(wall),
                                pairwise_speedups=ratios, pairwise_speedup_min=min(ratios),
                                pairwise_speedup_max=max(ratios), measured_per_step_s=wall,
                                optimizer_steps_per_hour=3600/mean(wall),
                                projected_30000_optimizer_hours=30_000*mean(wall)/3600,
                                peak_reserved_gib=peak_bytes/2**30,
                                forward_factors_per_update=mean(r["factors"] for r in measured),
                                total_fp64_retries=sum(r["fp64_retries"] for r in measured),
                                pooled_training_task_means=task_means)
    return dict(baseline=base_header["variant"], common=run_identity(base_header), results=results,
                projection="Linear extrapolation from measured optimizer updates; excludes checkpoints and external contention changes.",
                objective_order=["root_BCE","point_BCE","healthy_innovation_MSE","paired_coefficient_MSE"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",type=Path,nargs="+",help="Complete JSONL runs; list reference variant first")
    args = parser.parse_args()
    print(json.dumps(summarize(args.files), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
