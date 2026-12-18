"""Compare a local sequential LORO run with the released author cache."""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path)
    parser.add_argument("--reference", type=Path,
                        default=Path("results/official_cache_reference_3000"))
    parser.add_argument("--cache", type=Path,
                        default=Path("data/cache_MountainCar_Neps_10.pkl"))
    args = parser.parse_args()
    frames = []
    for label, directory in [("local-sequential", args.local),
                             ("author-cache-prefix", args.reference)]:
        frame = pd.read_csv(directory / "curve_points.csv")
        frame = frame.loc[frame.method == "loro"].copy()
        assert len(frame) == 1500, (label, len(frame))
        assert not frame.duplicated(["run", "episode"]).any()
        for _, run in frame.groupby("run"):
            assert sorted(run.episode.tolist()) == list(range(1, 301))
        frame["source"] = label
        frames.append(frame)
    curves = pd.concat(frames, ignore_index=True)
    rows = []
    for (source, run), frame in curves.groupby(["source", "run"]):
        frame = frame.sort_values("episode")
        improved = frame.loc[frame.reward > -200, "episode"]
        rows.append(dict(source=source, round=int(run) + 1,
                         cumulative_reward=frame.reward.sum(),
                         final_10_mean=frame.tail(10).reward.mean(),
                         episodes_above_minus200=len(improved),
                         first_episode_above_minus200=(int(improved.iloc[0])
                                                       if len(improved) else None)))
    detail = pd.DataFrame(rows)
    detail.to_csv(args.local / "comparison_per_round.csv", index=False)
    summary = detail.groupby("source", as_index=False).agg(
        rounds=("round", "count"),
        cumulative_reward_mean=("cumulative_reward", "mean"),
        final_10_mean=("final_10_mean", "mean"),
        episodes_above_minus200=("episodes_above_minus200", "sum"))
    summary.to_csv(args.local / "comparison_summary.csv", index=False)
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    colors = {"local-sequential": "#1769aa", "author-cache-prefix": "#d2691e"}
    for source, frame in curves.groupby("source"):
        mean = frame.groupby("episode").reward.mean().rolling(5, min_periods=1).mean()
        axes[0].plot(mean.index, mean, label=source, color=colors[source])
        ordered = frame.sort_values(["run", "episode"])
        reward = ordered.reward.rolling(20, min_periods=1).mean()
        axes[1].plot(range(1, 1501), reward, label=source, color=colors[source])
    axes[0].set(xlabel="Episode within round", ylabel="Reward (5-point moving mean)",
                title="Mean of five sequential rounds (not independent seeds)")
    axes[1].set(xlabel="Concatenated curve point (includes 10 LLM points per round)",
                ylabel="Reward (20-point moving mean)",
                title="Sequential round progression")
    for boundary in (300, 600, 900, 1200):
        axes[1].axvline(boundary + .5, color="gray", linestyle="--", alpha=.4)
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend()
    fig.text(.5, .01,
             "Reference: first 290 online points of each 5990-point cached round; training budgets may differ.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(args.local / "comparison.png", dpi=160)
    plt.close(fig)

    with args.cache.open("rb") as stream:
        cache = pickle.load(stream)
    audit = []
    for run in range(5):
        key = f"pretrain_7b_3000_{run}"
        values = cache[key]
        expected = [-200.0] * 10 + list(values[:290])
        reference_run = frames[1].loc[frames[1].run == run].sort_values("episode")
        assert reference_run.reward.tolist() == expected, ("Reference/cache mismatch", run)
        first = next((i + 1 for i, v in enumerate(values) if v > -200), None)
        audit.append(dict(key=key, online_points=len(values),
                          first_online_point_above_minus200=first))
    (args.local / "reference_cache_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(10, 4))
    values = pd.Series(cache["pretrain_7b_3000_0"])
    ax.plot(range(1, len(values) + 1), values.rolling(20, min_periods=1).mean(),
            color="#d2691e", label="Author cache: first round (20-point mean)")
    ax.axvspan(1, 290, alpha=.2, color="#1769aa", label="Prefix used in reference plot")
    first = audit[0]["first_online_point_above_minus200"]
    if first is not None:
        ax.axvline(first, color="gray", linestyle="--", label=f"First reward > -200: {first}")
    ax.set(xlabel="Online evaluation point in the full first cached round",
           ylabel="Episode reward", title="Released cache extends far beyond the plotted prefix")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(args.local / "cache_horizon.png", dpi=160)
    plt.close(fig)
    print(detail.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
