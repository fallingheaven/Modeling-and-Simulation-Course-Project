"""Five paired GPU seeds, one independent long run per method and seed."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_step4_gpu import (BLOCKS, RESULTS, ROOT, RUNS, SEED, check,
                               inspect_run, sha)
from experiment_state import atomic_csv, atomic_json
from run_step4_extension import directory
from stage_step4_online import COUNTS, OLD

OUTPUT = RESULTS / "comparisons/step4_gpu251_5seed"
SEEDS = range(SEED, SEED + 5)
PAIRS = [("LLM", "LORO-mix"), ("LLM", "Online"), ("LLM", "Random"),
         ("LLM", "On-policy pretrain"), ("LORO-mix", "Online"),
         ("On-policy pretrain", "Online"), ("Random", "Online")]
TIME = "first_10avg_ge_-170"


def locate(label, seed):
    base, method, prefix = RUNS[label]
    if seed == SEED:
        return base, method, prefix
    if label in ("LLM", "Random"):
        base = (RESULTS / "gpu_transition_ablation_controlled_5seed" /
                f"{method.replace('-', '_')}__seed{seed}")
    elif label == "Online" and seed == 42071:
        base = OLD / "onpolicy__seed42071"
    else:
        base = directory(method, seed)
    return base, method, prefix


def verify_migration(base, seed, raw, fp):
    record = json.loads((base / "migration.json").read_text(encoding="utf-8"))
    old = OLD / f"onpolicy__seed{seed}"
    check(record["blocks"] == COUNTS[seed] and record["new_fingerprint"] == fp
          and record["source_sha256"] == sha(old / "checkpoint.pkl")
          and record["source_csv_sha256"] == sha(old / "online_scores.csv"), "migration")
    pd.testing.assert_frame_equal(raw.head(COUNTS[seed]), pd.read_csv(old / "online_scores.csv"))
    return record


def paired(stats):
    rows = []
    for a, b in PAIRS:
        left, right = [stats[stats.condition == label].set_index("seed") for label in (a, b)]
        for seed in SEEDS:
            x, y = left.loc[seed], right.loc[seed]
            rows.append(dict(candidate=a, control=b, seed=seed,
                             return_delta=x.online_cumulative_return - y.online_cumulative_return,
                             time_to_170_delta=x[TIME] - y[TIME],
                             both_reached=pd.notna(x[TIME]) and pd.notna(y[TIME]),
                             fixed_success_delta=x.fixed_start_successes - y.fixed_start_successes,
                             same_target_interval=x.target_update_interval == y.target_update_interval))
    pairs = pd.DataFrame(rows)
    groups = pairs.groupby(["candidate", "control"], sort=False)
    summary = groups.agg(mean_delta=("return_delta", "mean"), sd_delta=("return_delta", "std"),
                         wins=("return_delta", lambda x: (x > 0).sum()),
                         ties=("return_delta", lambda x: (x == 0).sum()),
                         losses=("return_delta", lambda x: (x < 0).sum()),
                         both_reached=("both_reached", "sum"),
                         mean_delta_if_both_reached=("time_to_170_delta", "mean")).reset_index()
    return pairs, summary


def aggregate(stats):
    return stats.groupby("condition", sort=False).agg(
        seeds=("seed", "nunique"), return_mean=("online_cumulative_return", "mean"),
        return_sd=("online_cumulative_return", "std"), area_mean=("learning_curve_area", "mean"),
        reached_170=(TIME, "count"), median_if_reached=(TIME, "median"),
        last100=("last_100_mean", "mean"), last500=("last_500_mean", "mean"),
        successes=("fixed_start_successes", "sum"), trials=("fixed_start_trials", "sum"),
        all64=("fixed_start_successes", lambda x: (x == 64).sum())).reset_index()


def plot(curves, stats, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    names = ["LLM 预训练", "随机预训练", "在线策略数据预训练", "纯在线 DDQN", "LORO-mix"]
    colors = ["#195e9c", "#8d629f", "#ca5b22", "#007a70", "#505d70"]
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC",
                                              "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 10, "text.color": "#1c3344",
                         "axes.labelcolor": "#1c3344", "xtick.color": "#33465a",
                         "ytick.color": "#33465a"})
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(13, 5.5), width_ratios=[1.4, 1])
    fig.subplots_adjust(left=.075, right=.98, top=.75, bottom=.21, wspace=.41)
    fig.text(.075, .91, "MountainCar   |   五种方法，五个配对种子", fontsize=18, weight="bold")
    fig.text(.075, .84, "RTX 4090    /    每组前 5,990 个在线块    /    预训练数据按 author_shift 建库    /    每个种子独立训练一段")
    for label, name, color in zip(RUNS, names, colors):
        mean = curves[label].mean(axis=0)
        ax.plot(np.arange(1, BLOCKS + 1), (mean + 200).cumsum(), lw=2, label=name, color=color)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set(xlim=(0, BLOCKS), ylim=(0, None), xlabel="在线训练块", ylabel="平均累计曲线面积")
    ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000, BLOCKS])
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", color="#e1e7ee")
    table = stats.pivot(index="condition", columns="seed", values="fixed_start_successes")
    cells = table.loc[list(RUNS), list(SEEDS)].to_numpy()
    heat.imshow(cells, cmap="Blues", vmin=0, vmax=75, aspect="auto")
    heat.set_xticks(range(5), list(SEEDS))
    heat.set_yticks(range(5), names)
    heat.set_xlabel("训练种子")
    heat.set_title("末模型到顶次数（每格 64 个固定起点）", fontsize=11, pad=10)
    for (i, j), value in np.ndenumerate(cells):
        heat.text(j, i, str(value), ha="center", va="center",
                  color="white" if value >= 38 else "#193349", fontsize=12)
    for a in (ax, heat):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6)
    fig.text(.075, .055, "面积按回报相对 -200 的增量累加。纯在线与 mix 的 seed 42069 末模型来自第 6,000 块，其余来自第 5,990 块。", fontsize=10)
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--audit-available", action="store_true")
    args = parser.parse_args()
    out = args.output_dir
    if out.exists() and not args.audit_available:
        raise FileExistsError(out)
    rows, windows, fixed, sources, curves = [], [], [], {}, {}
    for label in RUNS:
        values = []
        for seed in SEEDS:
            base, method, prefix = locate(label, seed)
            if args.audit_available and not (base / "metadata.json").exists():
                continue
            stats, window, probes, source = inspect_run(label, base, method, prefix, seed)
            raw = pd.read_csv(base / "curve_points.csv")
            raw = raw[raw.phase == "online"].reset_index(drop=True)
            if label == "Online" and seed in COUNTS:
                source["migration"] = verify_migration(base, seed, raw, source["fingerprint"])
            sources[f"{label}/{seed}"] = source
            rows.append(dict(seed=seed, **stats))
            windows.append(dict(seed=seed, **window))
            fixed.append(probes.assign(training_seed=seed))
            values.append(raw.reward.iloc[:BLOCKS].to_numpy())
            print("verified", label, seed, stats["fixed_start_successes"], flush=True)
        curves[label] = np.asarray(values)
    if args.audit_available:
        print("Available:", len(rows))
        return
    stats = pd.DataFrame(rows)
    check(len(rows) == 25 and len({s["directory"] for s in sources.values()}) == 25,
          "expected 25 distinct conditions")
    probes = pd.concat(fixed, ignore_index=True)
    check(len(probes) == 1600 and not probes.duplicated(["run", "training_seed", "seed"]).any(),
          "fixed start coverage")
    pairs, summary = paired(stats)
    out.mkdir(parents=True)
    atomic_csv(out / "per_seed.csv", stats)
    atomic_csv(out / "condition_summary.csv", aggregate(stats))
    atomic_csv(out / "paired_differences.csv", pairs)
    atomic_csv(out / "paired_summary.csv", summary)
    atomic_csv(out / "first_300.csv", pd.DataFrame(windows))
    atomic_csv(out / "fixed_starts.csv", probes)
    atomic_json(out / "sources.json", sources)
    plot(curves, stats, out)


if __name__ == "__main__":
    main()
