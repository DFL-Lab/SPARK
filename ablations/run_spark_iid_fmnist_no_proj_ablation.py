#!/usr/bin/env python3
"""
Run the SPARK IID Fashion-MNIST ablation without projection.

This script fixes use_projection=False and evaluates only the 2x2 combinations
of distillation and momentum:
  Dist x, Mom x
  Dist yes, Mom x
  Dist x, Mom yes
  Dist yes, Mom yes
"""

import argparse
import csv
import glob
import os
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = ROOT / "utils"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# Tuple format: (distillation, momentum). Projection is always disabled.
ABLATIONS = [
    (False, False),
    (True, False),
    (False, True),
    (True, True),
]


def parse_seeds(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def tag_for(dist, mom):
    return f"no_proj_dist{int(dist)}_mom{int(mom)}"


def mark(value):
    return "yes" if value else "no"


def build_config(args, seed, dist, mom):
    tag = tag_for(dist, mom)
    record_dir = (
        f"./records/SPARK/ablations/iid/{args.run_id}/seed{seed}/{tag}/"
        f"train_SPARK_fmnist_iid_seed{seed}_{tag}_{{}}.dat"
    )
    log_file = (
        f"./records/SPARK/ablations/iid/{args.run_id}/seed{seed}/{tag}/"
        f"train_SPARK_fmnist_iid_seed{seed}_{tag}.log"
    )

    return {
        "device": args.device,
        "debug": False,
        "random_seed": seed,
        "rounds": args.rounds,
        "users": 300,
        "part_rate": 1.0,
        "p": None,
        "d": args.degree,
        "topology": "regular",
        "graph_name": None,
        "verbose": False,
        "record_path": None,
        "lr": args.lr,
        "lr_decay": args.lr_decay,
        "global_momentum": args.momentum if mom else 0.0,
        "use_nesterov": bool(mom),
        "use_cyclic_boost": bool(mom),
        "local_batch_size": args.local_batch_size,
        "gpu_intensive": args.device == "cuda",
        "jac_calc_intensive": False,
        "deq_intensive": False,
        "ntk_intensive": args.device == "cuda",
        "jac_batch_size": args.jac_batch_size,
        "same_init": True,
        "loss": "ce",
        "taus": [100, 200, 300, 400, 500, 600, 700, 800],
        "use_projection": False,
        "use_distillation": bool(dist),
        "projection_dim": args.projection_dim,
        "warmup_rounds": args.warmup_rounds,
        "initial_alpha": 1.0,
        "final_alpha": args.final_alpha,
        "initial_temp": 1.0,
        "final_temp": args.final_temp,
        "train_data_dir": "data/fmnist/train.dat",
        "test_data_dir": "data/fmnist/test.dat",
        "user_with_data": "",
        "iid": True,
        "datapoint_size": [28, 28],
        "channels": 1,
        "label_size": 10,
        "record_dir": record_dir,
        "log_level": "INFO",
        "log_file": log_file,
        "model": "mlp",
        "full_weight_dir": "",
    }


def write_config(config, args, seed, dist, mom):
    tag = tag_for(dist, mom)
    rel_path = (
        Path("spark_configs")
        / "ablations"
        / "iid_fmnist"
        / args.run_id
        / f"config_spark_fmnist_iid_seed{seed}_{tag}.yaml"
    )
    abs_path = UTILS_DIR / rel_path
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    Path(ROOT / config["log_file"]).parent.mkdir(parents=True, exist_ok=True)
    Path(ROOT / config["record_dir"].format("placeholder")).parent.mkdir(parents=True, exist_ok=True)

    with abs_path.open("w", encoding="utf-8") as fp:
        yaml.safe_dump(config, fp, sort_keys=False)
    return rel_path.as_posix(), abs_path


def run_one(args, rel_config):
    cmd = [args.python, "main.py", rel_config]
    print(" ".join(cmd), flush=True)
    if args.dry_run or args.only_summary:
        return 0
    return subprocess.run(cmd, cwd=ROOT).returncode


def latest_record(config):
    pattern = str(ROOT / config["record_dir"].format("*"))
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=os.path.getmtime)


def elapsed_minutes(log_path):
    if not log_path.exists():
        return ""
    elapsed_re = re.compile(r"([0-9.]+)\s+mins has elapsed")
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = elapsed_re.search(line)
        if match:
            return float(match.group(1))
    return ""


def parse_log_summary(log_path, target):
    if not log_path.exists():
        return None

    current_round = None
    rounds = []
    client_accs = []
    agg_accs = []
    round_re = re.compile(r"Comm Round:\s+(\d+)")
    client_re = re.compile(r"Avg client acc:\s+([0-9.]+)")
    agg_re = re.compile(r"Aggregated model acc:\s+([0-9.]+)|Agg model acc:\s+([0-9.]+)")

    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = round_re.search(line)
        if match:
            current_round = int(match.group(1))
            continue
        match = client_re.search(line)
        if match and current_round is not None:
            client_accs.append(float(match.group(1)))
            continue
        match = agg_re.search(line)
        if match and current_round is not None:
            value = match.group(1) or match.group(2)
            agg_accs.append(float(value))
            rounds.append(current_round)
            current_round = None

    if not agg_accs:
        return None
    best_idx = int(np.argmax(agg_accs))
    rounds_to_target = next((r for r, acc in zip(rounds, agg_accs) if acc >= target), "")
    return rounds_to_target, 100.0 * agg_accs[best_idx], 100.0 * client_accs[best_idx]


def summarize(config, target):
    log_path = ROOT / config["log_file"]
    time_min = elapsed_minutes(log_path)
    record_path = latest_record(config)
    if record_path is not None:
        with open(record_path, "rb") as fp:
            record = pickle.load(fp)

        agg_accs = [float(x) for x in record.get("aggregated_accs", [])]
        client_rounds = record.get("testing_accuracy", [])
        if agg_accs:
            client_accs = []
            for idx in range(len(agg_accs)):
                source_idx = idx + 1 if len(client_rounds) > idx + 1 else idx
                client_accs.append(float(np.mean(client_rounds[source_idx])))

            best_idx = int(np.argmax(agg_accs))
            rounds_to_target = next((i for i, acc in enumerate(agg_accs) if acc >= target), "")
            return rounds_to_target, 100.0 * agg_accs[best_idx], 100.0 * client_accs[best_idx], time_min

    summary = parse_log_summary(log_path, target)
    if summary is None:
        return None
    return (*summary, time_min)


def write_summaries(rows, args):
    out_dir = ROOT / "records" / "SPARK" / "ablations" / "iid" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    per_seed_path = out_dir / "summary_per_seed.csv"
    fields = ["seed", "Dist", "Mom", "Rounds to 85%", "Agg.Acc.", "Client Acc.", "Time", "config"]
    with per_seed_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    mean_rows = []
    for dist, mom in ABLATIONS:
        group = [r for r in rows if r["Dist"] == mark(dist) and r["Mom"] == mark(mom)]
        agg_values = [float(r["Agg.Acc."]) for r in group if r["Agg.Acc."] != ""]
        client_values = [float(r["Client Acc."]) for r in group if r["Client Acc."] != ""]
        round_values = [float(r["Rounds to 85%"]) for r in group if r["Rounds to 85%"] != ""]
        time_values = [float(r["Time"]) for r in group if r["Time"] != ""]
        mean_rows.append(
            {
                "Dist": mark(dist),
                "Mom": mark(mom),
                "Rounds to 85%": f"{np.mean(round_values):.2f}" if round_values else "",
                "Agg.Acc.": f"{np.mean(agg_values):.2f}" if agg_values else "",
                "Client Acc.": f"{np.mean(client_values):.2f}" if client_values else "",
                "Time": f"{np.mean(time_values):.1f}" if time_values else "",
            }
        )

    mean_path = out_dir / "summary_mean.csv"
    with mean_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["Dist", "Mom", "Rounds to 85%", "Agg.Acc.", "Client Acc.", "Time"])
        writer.writeheader()
        writer.writerows(mean_rows)

    print(f"Per-seed summary: {per_seed_path}")
    print(f"Mean summary: {mean_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42", help="Comma-separated seeds, e.g. 42,2022,2024")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--run-id", default="spark_iid_no_proj_ablation_" + time.strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--target", type=float, default=0.85)
    parser.add_argument("--degree", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--lr-decay", type=float, default=0.07)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--local-batch-size", type=int, default=200)
    parser.add_argument("--jac-batch-size", type=int, default=50)
    parser.add_argument("--projection-dim", type=int, default=1000)
    parser.add_argument("--warmup-rounds", type=int, default=15)
    parser.add_argument("--final-alpha", type=float, default=0.75)
    parser.add_argument("--final-temp", type=float, default=1.5)
    parser.add_argument("--dry-run", action="store_true", help="Generate configs and summaries without running training")
    parser.add_argument("--only-summary", action="store_true", help="Do not run; summarize existing records/logs")
    parser.add_argument("--skip-completed", action="store_true", help="Skip a cell when an existing record/log can be summarized")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    rows = []
    for seed in parse_seeds(args.seeds):
        for dist, mom in ABLATIONS:
            config = build_config(args, seed, dist, mom)
            rel_config, _ = write_config(config, args, seed, dist, mom)

            summary = summarize(config, args.target)
            if not args.skip_completed or summary is None:
                rc = run_one(args, rel_config)
                if rc != 0 and not args.continue_on_error:
                    raise SystemExit(rc)
                summary = summarize(config, args.target)
            else:
                print(f"skip completed: {rel_config}", flush=True)

            rounds_to_target, agg_acc, client_acc, time_min = summary if summary is not None else ("", "", "", "")
            rows.append(
                {
                    "seed": seed,
                    "Dist": mark(dist),
                    "Mom": mark(mom),
                    "Rounds to 85%": rounds_to_target,
                    "Agg.Acc.": f"{agg_acc:.2f}" if agg_acc != "" else "",
                    "Client Acc.": f"{client_acc:.2f}" if client_acc != "" else "",
                    "Time": f"{time_min:.1f}" if time_min != "" else "",
                    "config": rel_config,
                }
            )

    write_summaries(rows, args)


if __name__ == "__main__":
    main()
