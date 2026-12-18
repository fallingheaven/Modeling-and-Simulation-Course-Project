"""Validate and compare the three formal author-protocol experiments."""
import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent / "results"
GROUPS = {
    "LORO shared": "author_protocol_3000_cpu",
    "LORO independent": "author_independent_3000_cpu",
    "DDQN independent": "author_on_policy_cpu",
}


def main():
    frames, rows = [], []
    for label, directory in GROUPS.items():
        folder = ROOT / directory
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        cfg = meta["config"]
        completion = json.loads((folder / "completion.json").read_text(encoding="utf-8-sig"))
        assert completion["exit_code"] == 0
        assert meta["status"] == "complete" and meta["completed_runs"] == 5
        assert cfg["protocol"] == "author" and cfg["episodes"] == 300
        assert cfg["method"] == ("on-policy" if label == "DDQN independent" else "loro")
        for name, expected in meta["fingerprint"]["files"].items():
            path = (ROOT.parent / "data" / Path(cfg["data_path"]).name
                    if name == "dataset" else ROOT.parent / name)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
        assert (folder / "checkpoint.pkl").is_file()
        if label.startswith("LORO"):
            assert cfg["pretrain_steps"] == 3000
            assert cfg["independent_seeds"] == (label == "LORO independent")
        curve = pd.read_csv(folder / "curve_points.csv")
        assert len(curve) == 1500 and not curve.duplicated(["run", "episode"]).any()
        assert curve.reward.notna().all()
        expected_phases = {"online": 1500} if label == "DDQN independent" else {"online": 1450, "llm": 50}
        assert curve.phase.value_counts().to_dict() == expected_phases
        for run, group in curve.groupby("run"):
            assert (folder / "models" / f"round_{run + 1:02d}.d3").is_file()
            group = group.sort_values("episode")
            assert group.episode.tolist() == list(range(1, 301))
            assert group.seed.unique().tolist() == [42069 if label == "LORO shared" else 42069 + run]
            improved = group.loc[group.reward > -200, "episode"]
            rows.append(dict(group=label, round=int(run) + 1, seed=int(group.seed.iloc[0]),
                             cumulative_reward=float(group.reward.sum()),
                             final_10_mean=float(group.tail(10).reward.mean()),
                             points_above_minus200=len(improved),
                             first_point_above_minus200=int(improved.iloc[0]) if len(improved) else None))
        curve["group"] = label
        frames.append(curve)
    detail = pd.DataFrame(rows)
    summary = detail.groupby("group", sort=False).agg(
        cumulative_reward_mean=("cumulative_reward", "mean"),
        cumulative_reward_std=("cumulative_reward", "std"),
        final_10_mean=("final_10_mean", "mean"),
        points_above_minus200=("points_above_minus200", "sum"))
    output = ROOT / "author_protocol_comparison"
    output.mkdir(exist_ok=True)
    detail.to_csv(output / "per_run.csv", index=False)
    summary.to_csv(output / "summary.csv")
    curves = pd.concat(frames, ignore_index=True)
    curves.to_csv(output / "all_curves.csv", index=False)
    paired = detail[detail.group != "LORO shared"].pivot(index="seed", columns="group", values="cumulative_reward")
    paired["LORO_minus_DDQN"] = paired["LORO independent"] - paired["DDQN independent"]
    paired.to_csv(output / "paired_independent_seeds.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    for index, (label, frame) in enumerate(curves.groupby("group", sort=False)):
        mean = frame.groupby("episode").reward.mean().rolling(5, min_periods=1).mean()
        axes[0].plot(mean.index, mean, label=label,
                     linestyle="--" if label == "LORO shared" else "-")
        values = detail.loc[detail.group == label, "cumulative_reward"]
        axes[1].scatter(np.full(5, index) + np.linspace(-.12, .12, 5), values, s=40)
        axes[1].plot([index - .2, index + .2], [values.mean()] * 2, color="black")
    axes[0].set(xlabel="Curve point per round", ylabel="Reward (5-point moving mean)")
    axes[0].legend()
    axes[1].set(xticks=range(3), xticklabels=list(GROUPS), ylabel="Cumulative reward per round")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle("Author evaluation protocol: local training results")
    fig.text(.5, .015, "Shared rounds reuse one model and are not independent seeds. LORO includes 10 cached LLM points.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .97))
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    print(detail.to_string(index=False))
    print(summary.to_string())
    print(paired.to_string())


if __name__ == "__main__":
    main()
