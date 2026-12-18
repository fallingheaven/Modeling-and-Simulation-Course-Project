"""Protocol v2.1 single-seed screen. Read existing runs without training."""
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

from compare_gpu_ablation_6000 import read_run
from compare_pretrain_repeats import fixed_start_results
from dataset_utils import TransitionCorpus, transition_corpus_sha256
from experiment_state import atomic_csv, atomic_json
from train import ExperimentConfig, OFFICIAL_DATA, load_pretrained_ddqn

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CONTROL = RESULTS / "gpu_transition_ablation_6000_controlled_seed"
OLD = RESULTS / "gpu_ablation_6000"
OUTPUT = RESULTS / "comparisons/step4_gpu251_seed42069"
SEED = 42069
BLOCKS = 5990
POLICY = CONTROL / "on_policy_author_shift__seed42069"
RUNS = {
    "LLM": (CONTROL / "llm_author_shift__seed42069", "llm-author-shift", "llm"),
    "Random": (CONTROL / "random_author_shift__seed42069", "random-author-shift", "random-pretrain"),
    "On-policy pretrain": (POLICY, "on-policy-author-shift", "on-policy-pretrain"),
    "Online": (OLD / "onpolicy__seed42069", "on-policy", None),
    "LORO-mix": (OLD / "loro_mix__seed42069", "loro-mix", None),
}
VERSIONS = {"torch": "2.5.1+cu121", "d3rlpy": "2.6.1",
            "gymnasium": "0.29.1", "numpy": "2.2.6"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_policy(directory=POLICY, seed=SEED):
    fp = json.loads((directory / "collection.json").read_text(encoding="utf-8"))
    with np.load(directory / "policy_corpus.npz", allow_pickle=False) as data:
        corpus = TransitionCorpus(**data)
    check(transition_corpus_sha256(corpus) == fp["transition_corpus_sha256"], "corpus hash")
    check(corpus.episode_lengths == fp["transition_episode_lengths"] == [200] * 10,
          "collection boundaries")
    env = gym.make("MountainCar-v0")
    try:
        env.reset(seed=seed)
        i = 0
        for length in corpus.episode_lengths:
            obs, _ = env.reset()
            for step in range(length):
                np.testing.assert_array_equal(obs, corpus.observations[i])
                obs, r, term, trunc, _ = env.step(int(corpus.actions[i]))
                np.testing.assert_array_equal(obs, corpus.next_observations[i])
                check(r == corpus.rewards[i] and (term or trunc) == (step == length - 1),
                      f"collection reward or boundary at {i}")
                i += 1
            env.reset()  # fit_online also resets immediately after truncation
    finally:
        env.close()
    return fp


def curve_metrics(rewards):
    def first(mask):
        indices = np.flatnonzero(mask)
        return int(indices[0]) + 1 if indices.size else None

    r = pd.Series(np.asarray(rewards))
    stats = dict(online_blocks=len(r), online_cumulative_return=float(r.sum()),
                 first_improved_online_block=first(r > -200),
                 improved_online_blocks=int((r > -200).sum()),
                 learning_curve_area=float((r + 200).sum()),
                 last_100_mean=float(r.tail(100).mean()),
                 last_500_mean=float(r.tail(500).mean()))
    for window, threshold in [(10, -190), (10, -170), (50, -150)]:
        stats[f"first_{window}avg_ge_{threshold}"] = first(
            r.rolling(window).mean() >= threshold
        )
    return stats


def inspect_run(label, directory, method, prefix, seed=SEED):
    meta, curve, online, path = read_run(label, directory, method, prefix, seed)
    cfg, fp = meta["config"], meta["fingerprint"]
    reference = asdict(ExperimentConfig(method=method, seed=seed, episodes=6000,
                                        device="cuda", pretrain_steps=3000))
    for key, value in reference.items():
        if key not in {"output_dir", "data_path", "runs"}:
            check(cfg[key] == value, f"{label} config {key}")
    check(fp["versions"] == VERSIONS and fp["torch_threads"] == 16, label + " environment")
    legacy = not prefix and directory.parent == OLD
    check(len(curve) == (6000 if prefix or legacy else BLOCKS)
          and curve.run.eq(0).all() and curve.seed.eq(seed).all()
          and curve.method.eq(method).all(), label + " curve labels")
    raw = curve[curve.phase == "online"].reset_index(drop=True)
    np.testing.assert_array_equal(raw.episode, np.arange(1, len(raw) + 1))
    digest = sha(path)
    if not legacy:
        check(meta["model_sha256"] == digest and meta["online_blocks"] == BLOCKS
              and meta["online_cumulative_return"] == raw.reward.sum(), label + " metadata")
        pd.testing.assert_frame_equal(raw, pd.read_csv(directory / "online_scores.csv"))
    if prefix:
        check(fp["transition_format"] == "author_shift" and
              fp["pretrain_seed_reset_after_data_construction"] is True and
              fp["transition_episode_lengths"] == [200] * 10, label + " pretraining")
        np.testing.assert_array_equal(curve.reward.iloc[:10], [-200] * 10)
        if method == "on-policy-author-shift":
            check(fp == verify_policy(directory, seed), "collector fingerprint")
        if label == "LLM" and seed == SEED:
            old_llm = pd.read_csv(OLD / "llm_pretrain__seed42069/curve_points.csv")
            np.testing.assert_array_equal(curve.reward, old_llm.reward)
    elif legacy:
        check(meta["evaluation_protocol"] == "author" and
              meta["summary"][0]["cumulative_reward_mean"] == raw.reward.sum(),
              label + " historical summary")
        pd.testing.assert_frame_equal(curve, pd.read_csv(directory / "round_01.csv"))
    if method == "loro-mix":
        check(fp["files"]["dataset"] == sha(ROOT / OFFICIAL_DATA), "mix data")
    model = load_pretrained_ddqn(path, "cuda:0")
    interval = model.config.target_update_interval
    check(interval == (200 if prefix else 1000), label + " target update")
    fixed = fixed_start_results(model, label)
    check(len(fixed) == 64, label + " fixed starts")
    stats = dict(condition=label, **curve_metrics(online.reward),
                 model_online_blocks=len(raw), target_update_interval=interval,
                 fixed_start_successes=int(fixed.success.sum()), fixed_start_trials=len(fixed))
    short = dict(condition=label, prefix_points=10 if prefix else 0,
                 online_points=290 if prefix else 300,
                 first_300_return=float(curve.reward.iloc[:300].sum()))
    source = dict(directory=directory.relative_to(ROOT).as_posix(), fingerprint=fp,
                  model_sha256=digest, curve_sha256=sha(directory / "curve_points.csv"),
                  metadata_sha256=sha(directory / "metadata.json"))
    return stats, short, fixed, source


def other_windows():
    """Short windows already available beyond the five primary runs."""
    rows = []
    for seed in range(SEED, SEED + 5):
        base = CONTROL if seed == SEED else RESULTS / "gpu_transition_ablation_controlled_5seed"
        for family in ("llm", "random"):
            for fmt in ("standard", "author_shift"):
                if seed == SEED and fmt == "author_shift":
                    continue
                path = base / f"{family}_{fmt}__seed{seed}"
                meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
                fp = meta["fingerprint"]
                check(meta["status"] == "complete" and meta["completed_runs"] == 1
                      and fp["transition_format"] == fmt and fp["versions"] == VERSIONS
                      and fp["resolved_device"] == "cuda:0"
                      and fp["pretrain_seed_reset_after_data_construction"] is True
                      and meta["config"]["seed"] == seed, str(path))
                curve = pd.read_csv(path / "curve_points.csv")
                online = pd.read_csv(path / "online_scores.csv")
                check(len(curve) == 6000 and curve.seed.eq(seed).all()
                      and curve.phase.iloc[:10].eq("llm" if family == "llm"
                                                   else "random-pretrain").all()
                      and online.phase.eq("online").all(), str(path))
                pd.testing.assert_frame_equal(curve.iloc[10:].reset_index(drop=True), online)
                rows.append(dict(seed=seed, condition=f"{family}_{fmt}", status="complete",
                                 online_available=len(online), prefix_points=10, online_points=290,
                                 first_300_return=float(curve.reward.iloc[:300].sum()),
                                 source=path.relative_to(ROOT).as_posix()))
        if seed == SEED:
            continue
        path = RESULTS / f"gpu_ablation_6000_resumable/onpolicy__seed{seed}"
        progress = json.loads((path / "progress.json").read_text(encoding="utf-8"))
        online = pd.read_csv(path / "online_scores.csv")
        check(progress["resolved_device"] == "cuda:0" and progress["seed"] == seed
              and len(online) == progress["completed_blocks"] >= 300
              and online.seed.eq(seed).all() and online.method.eq("on-policy").all()
              and online.phase.eq("online").all(), str(path))
        np.testing.assert_array_equal(online.episode, np.arange(1, len(online) + 1))
        complete = progress["status"] == "complete" and len(online) == BLOCKS
        rows.append(dict(seed=seed, condition="Online",
                         status="complete" if complete else "partial",
                         online_available=len(online), prefix_points=0, online_points=300,
                         first_300_return=float(online.reward.iloc[:300].sum()),
                         source=path.relative_to(ROOT).as_posix()))
    return pd.DataFrame(rows)


def plot_learning(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC",
                                              "DejaVu Sans"], "axes.unicode_minus": False,
                         "font.size": 11, "text.color": "#1b3046",
                         "axes.labelcolor": "#1b3046", "xtick.color": "#445366",
                         "ytick.color": "#445366"})
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True)
    fig.subplots_adjust(left=.11, right=.97, top=.80, bottom=.12, hspace=.3)
    fig.text(.11, .936, "MountainCar   |   五种方法的在线学习表现", size=19, weight="bold")
    fig.text(.11, .89, "RTX 4090    /    seed 42069    /    预训练组采用 author_shift    /    统一截取前 5,990 个在线块", color="#445366")
    palette = {"LLM": ("LLM 预训练", "#145fa8"),
               "On-policy pretrain": ("在线策略数据预训练", "#d05428"),
               "Online": ("纯在线", "#088375"),
               "Random": ("随机预训练", "#776994"),
               "LORO-mix": ("LORO-mix", "#4a5564")}
    for label, (name, color) in palette.items():
        raw = pd.read_csv(RUNS[label][0] / "curve_points.csv")
        r = raw[raw.phase == "online"].reward.iloc[:BLOCKS].reset_index(drop=True)
        for ax, y in zip(axes, [r.rolling(100).mean(), (r + 200).cumsum()]):
            ax.plot(np.arange(1, BLOCKS + 1), y, label=name, color=color,
                    lw=1.9, ls="--" if label == "LORO-mix" else "-")
    axes[0].set_ylabel("最近 100 块平均回报")
    axes[1].set_ylabel("累计曲线面积")
    axes[1].set_xlabel("在线训练块")
    axes[1].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for ax in axes:
        ax.grid(axis="y", color="#dce3eb")
        ax.spines[:].set_visible(False)
        ax.set_xlim(0, BLOCKS)
        ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000, BLOCKS])
        ax.tick_params(length=0, pad=7)
    axes[0].legend(ncol=5, frameon=False, loc="lower left", bbox_to_anchor=(-.01, 1.02))
    fig.text(.11, .025, "曲线面积为各块回报相对 -200 的累计增量。随机预训练和 LORO-mix 两条曲线完全重合。", color="#445366", size=10)
    fig.savefig(out / "learning.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-reuse", action="store_true",
                        help="Check four existing runs and new corpus without writing a report")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output_dir
    if not args.audit_reuse and out.exists():
        raise FileExistsError(out)
    summaries, windows, probes, sources = [], [], [], {}
    for label, (directory, method, prefix) in RUNS.items():
        if args.audit_reuse and directory == POLICY:
            verify_policy()
            continue
        row, window, fixed, source = inspect_run(label, directory, method, prefix)
        summaries.append(row)
        windows.append(window)
        probes.append(fixed)
        sources[label] = source
    summary = pd.DataFrame(summaries)
    print(summary.to_string(index=False))
    if args.audit_reuse:
        return
    indexed = summary.set_index("condition")
    pairs = []
    for a, b in [("LLM", "Random"), ("LLM", "On-policy pretrain"),
                 ("LLM", "Online"), ("LLM", "LORO-mix"), ("Random", "Online"),
                 ("On-policy pretrain", "Online")]:
        diff = indexed.loc[a] - indexed.loc[b]
        pairs.append(dict(candidate=a, control=b,
                          return_delta=diff.online_cumulative_return,
                          area_delta=diff.learning_curve_area,
                          time_to_170_delta=diff["first_10avg_ge_-170"],
                          same_target_interval=bool(diff.target_update_interval == 0)))
    additional = other_windows()
    out.mkdir(parents=True)
    atomic_csv(out / "condition_summary.csv", summary)
    atomic_csv(out / "paired_comparisons.csv", pd.DataFrame(pairs))
    atomic_csv(out / "first_300.csv", pd.DataFrame(windows))
    atomic_csv(out / "other_first_300.csv", additional)
    atomic_csv(out / "fixed_starts.csv", pd.concat(probes, ignore_index=True))
    atomic_json(out / "sources.json", sources)
    plot_learning(out)


if __name__ == "__main__":
    main()
